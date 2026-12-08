"""One prompt and its completions, rendered and tokenized the same way wherever a trainer stores them as text."""

from collections.abc import Callable, Iterable, Sequence
from functools import partial
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
from datasets import Dataset, DatasetInfo, Features, List, Value
from datasets.table import InMemoryTable
from transformers import PreTrainedTokenizerBase

from halo.data.chat_render import (
    lacks_emitted_bos,
    probe_tokenizer_specials,
    render_chat_template,
    resolve_template_conversation,
    supports_wire_form_arguments,
    tokenize_rendered_batch,
)
from halo.data.conversation import as_conversation, fold_system_into_conversation, reject_image_content
from halo.data.jinja_render_worker import (
    extract_jinja_render_spec,
    extract_slim_arrow_table,
    has_fast_template_renderer,
    has_plain_arrow_backing,
    render_offline_grpo_table_in_process,
    render_offline_grpo_table_in_process_fast,
    render_rlvr_online_table_in_process,
    render_rlvr_online_table_in_process_fast,
    run_jinja_render_subprocesses,
)
from halo.data.pipeline.map_column_types import has_json_leaves
from halo.data.pipeline.rejected_rows import blank_conversation
from halo.data.preprocessed.text_tokenization import find_fast_backend_tokenizer, unpadded_untruncated
from halo.data.turn_markers import lacks_terminator
from halo.models.introspection.context_window import is_bounded_length

_MIN_OFFLINE_GRPO_SUBPROCESS_ROWS = 512
_MAX_OFFLINE_GRPO_SUBPROCESS_WORKERS = 16
_STRING_32BIT_SAFE_BYTES = 1_500_000_000
_ARROW_BUILD_CHUNK_ROWS = 4096
_DEFAULT_RUN_JINJA_RENDER_SUBPROCESSES = run_jinja_render_subprocesses


def _chunked_array_from_list(values: list[Any], pa_type: pa.DataType) -> pa.ChunkedArray:
    """Build a ``pa.ChunkedArray`` in bounded slices so 32-bit Arrow offsets never overflow on multi-GiB splits."""
    if not values:
        return pa.chunked_array([], type=pa_type)
    chunks = [
        pa.array(values[i : i + _ARROW_BUILD_CHUNK_ROWS], type=pa_type)
        for i in range(0, len(values), _ARROW_BUILD_CHUNK_ROWS)
    ]
    return pa.chunked_array(chunks, type=pa_type)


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
) -> tuple[pa.Table | None, str, dict[str, Any], int] | None:
    """Validate that an offline GRPO split has plain Arrow features (no ``Json`` columns) and matches
    ``tokenizer.apply_chat_template`` bit-for-bit on a prompt + completion probe; returns
    ``(None, template_str, special_tokens, sub_workers)`` (deferring Arrow table extraction to the load rank) or
    ``None`` to fall back to ``coordinated_map``."""
    if tools_field or reasoning_effort_field:
        return None
    n_rows = len(split_ds)
    if n_rows == 0 or "prompt" not in split_ds.column_names or "completions" not in split_ds.column_names:
        return None
    in_proc_fast = (
        run_jinja_render_subprocesses is _DEFAULT_RUN_JINJA_RENDER_SUBPROCESSES
        and has_fast_template_renderer(getattr(tokenizer, "chat_template", None))
    )
    if not in_proc_fast and (num_workers <= 1 or n_rows < _MIN_OFFLINE_GRPO_SUBPROCESS_ROWS):
        return None
    if not has_plain_arrow_backing(split_ds):
        return None
    sub_workers = min(max(1, num_workers), _MAX_OFFLINE_GRPO_SUBPROCESS_WORKERS, max(1, n_rows // 128))
    if not in_proc_fast and sub_workers <= 1:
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
    return None, template_str, special_tokens, sub_workers


def render_offline_grpo_split_from_spec(
    split_ds: Dataset,
    tokenizer: PreTrainedTokenizerBase,
    spec: tuple[pa.Table | None, str, dict[str, Any], int],
    *,
    scratch_dir: str | None = None,
) -> Dataset:
    """Execute zero-torch Jinja subprocess rendering for an offline GRPO split validated by
    :func:`resolve_offline_grpo_subprocess_spec`."""
    full_table, template_str, special_tokens, sub_workers = spec
    if full_table is None:
        full_table = extract_slim_arrow_table(split_ds)
        if full_table is None:
            raise RuntimeError("Offline GRPO split lost plain Arrow backing before load-rank rendering.")
    slim_table = full_table.select(["prompt", "completions"])
    wire_form_ok = supports_wire_form_arguments(tokenizer, with_tools=False)
    fast_table = (
        render_offline_grpo_table_in_process_fast(
            slim_table,
            template_str=template_str,
            special_tokens=special_tokens,
            wire_form_ok=wire_form_ok,
        )
        if run_jinja_render_subprocesses is _DEFAULT_RUN_JINJA_RENDER_SUBPROCESSES
        else None
    )
    if fast_table is not None:
        worker_tables = [fast_table]
    elif run_jinja_render_subprocesses is _DEFAULT_RUN_JINJA_RENDER_SUBPROCESSES and sub_workers <= 1:
        worker_tables = [
            render_offline_grpo_table_in_process(
                slim_table,
                template_str=template_str,
                special_tokens=special_tokens,
                wire_form_ok=wire_form_ok,
            )
        ]
    else:
        worker_tables = run_jinja_render_subprocesses(
            slim_table,
            {
                "mode": "offline_grpo",
                "template_str": template_str,
                "special_tokens": special_tokens,
                "wire_form_ok": wire_form_ok,
            },
            num_workers=max(1, sub_workers),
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


def resolve_rlvr_online_subprocess_spec(
    split_ds: Dataset,
    tokenizer: PreTrainedTokenizerBase,
    *,
    features: Features,
    prompt_field: str,
    system_prompt: str | None,
    reasoning_effort: str | None,
    num_workers: int,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
) -> tuple[str, dict[str, Any], int] | None:
    """Validate that an online RLVR split has plain Arrow features and matches ``tokenizer.apply_chat_template``
    bit-for-bit on a generation-prompt probe; returns ``(template_str, special_tokens, sub_workers)`` or ``None`` to
    fall back to ``coordinated_map_and_filter``."""
    if tools_field or reasoning_effort_field or reasoning_effort == "random":
        return None
    n_rows = len(split_ds)
    if n_rows == 0 or prompt_field not in split_ds.column_names:
        return None
    in_proc_fast = (
        run_jinja_render_subprocesses is _DEFAULT_RUN_JINJA_RENDER_SUBPROCESSES
        and has_fast_template_renderer(getattr(tokenizer, "chat_template", None))
    )
    if not in_proc_fast and (num_workers <= 1 or n_rows < _MIN_OFFLINE_GRPO_SUBPROCESS_ROWS):
        return None
    if has_json_leaves(features):
        return None
    if not has_plain_arrow_backing(split_ds):
        return None
    sub_workers = min(max(1, num_workers), _MAX_OFFLINE_GRPO_SUBPROCESS_WORKERS, max(1, n_rows // 128))
    if not in_proc_fast and sub_workers <= 1:
        return None

    raw_p0 = split_ds[0][prompt_field]
    p0_data = as_conversation(raw_p0)
    if not isinstance(p0_data, list):
        return None
    p0_msgs = fold_system_into_conversation(list(p0_data), system_prompt, model_supports_system_role=True)
    reject_image_content(p0_msgs, "generation prompt")
    static_kwargs: dict[str, Any] = {}
    if reasoning_effort is not None:
        static_kwargs["reasoning_effort"] = reasoning_effort
    try:
        probe_render = render_chat_template(tokenizer, p0_msgs, add_generation_prompt=True, **static_kwargs)
    except Exception:
        return None
    spec = extract_jinja_render_spec(
        tokenizer,
        sample_conversations=[resolve_template_conversation(tokenizer, p0_msgs, with_tools=False)],
        expected_renders=[probe_render],
        static_kwargs={"add_generation_prompt": True, **static_kwargs},
    )
    if spec is None:
        return None
    template_str, special_tokens = spec
    return template_str, special_tokens, sub_workers


def render_rlvr_online_split_from_spec(
    split_ds: Dataset,
    tokenizer: PreTrainedTokenizerBase,
    spec: tuple[str, dict[str, Any], int],
    *,
    features: Features,
    prompt_field: str,
    answer_field: str | None,
    system_prompt: str | None,
    max_prompt_length: int | None,
    reasoning_effort: str | None,
    scratch_dir: str | None = None,
) -> Dataset:
    """Render and length-filter an online RLVR split using zero-torch Jinja subprocesses and fast backend encoding."""
    template_str, special_tokens, sub_workers = spec
    full_table = extract_slim_arrow_table(split_ds)
    assert full_table is not None
    specials = probe_tokenizer_specials(tokenizer)
    strip_bos = tokenizer.bos_token if specials.adds_leading_bos else None
    static_kwargs: dict[str, Any] = {"reasoning_effort": reasoning_effort} if reasoning_effort is not None else {}

    slim_table = full_table.select([prompt_field])
    wire_form_ok = supports_wire_form_arguments(tokenizer, with_tools=False)
    fast_table = (
        render_rlvr_online_table_in_process_fast(
            slim_table,
            template_str=template_str,
            special_tokens=special_tokens,
            static_kwargs=static_kwargs,
            prompt_field=prompt_field,
            system_prompt=system_prompt,
            strip_bos_token=strip_bos,
            wire_form_ok=wire_form_ok,
        )
        if run_jinja_render_subprocesses is _DEFAULT_RUN_JINJA_RENDER_SUBPROCESSES
        else None
    )
    if fast_table is not None:
        worker_tables = [fast_table]
    elif run_jinja_render_subprocesses is _DEFAULT_RUN_JINJA_RENDER_SUBPROCESSES and sub_workers <= 1:
        worker_tables = [
            render_rlvr_online_table_in_process(
                slim_table,
                template_str=template_str,
                special_tokens=special_tokens,
                static_kwargs=static_kwargs,
                prompt_field=prompt_field,
                system_prompt=system_prompt,
                strip_bos_token=strip_bos,
                wire_form_ok=wire_form_ok,
            )
        ]
    else:
        worker_tables = run_jinja_render_subprocesses(
            slim_table,
            {
                "mode": "rlvr_online",
                "template_str": template_str,
                "special_tokens": special_tokens,
                "static_kwargs": static_kwargs,
                "prompt_field": prompt_field,
                "system_prompt": system_prompt,
                "strip_bos_token": strip_bos,
                "wire_form_ok": wire_form_ok,
            },
            num_workers=max(1, sub_workers),
            scratch_dir=scratch_dir,
        )
    all_prompts = [text for tbl in worker_tables for text in tbl.column("prompt").to_pylist()]

    keep_indices: list[int] = []
    over_budget_indices: list[int] = []
    if max_prompt_length is not None:
        backend = find_fast_backend_tokenizer(tokenizer) if not specials.trailing_special_ids else None
        if backend is not None:
            # Match tokenize_rendered_batch: strip a leading bos_token again when add_special_tokens=True re-adds BOS.
            if strip_bos:
                strip_len = len(strip_bos)
                to_encode = [t[strip_len:] if t.startswith(strip_bos) else t for t in all_prompts]
            else:
                to_encode = all_prompts
            encode_batch = getattr(backend, "encode_batch_fast", backend.encode_batch)
            with unpadded_untruncated(backend):
                encoded = encode_batch(to_encode, add_special_tokens=specials.adds_leading_bos)
            lengths = [len(enc.ids) for enc in encoded]
        else:
            encoded_list = tokenize_rendered_batch(
                tokenizer, all_prompts, for_generation=True, truncation=False, padding=False
            )
            lengths = [len(enc["input_ids"]) for enc in encoded_list]
        for idx, (text, tok_len) in enumerate(zip(all_prompts, lengths, strict=True)):
            if tok_len > max_prompt_length:
                over_budget_indices.append(idx)
            elif text.strip():
                keep_indices.append(idx)
    else:
        keep_indices = [idx for idx, text in enumerate(all_prompts) if text.strip()]

    prompt_col = full_table.column(prompt_field)
    is_str_prompt = pa.types.is_string(prompt_col.type) or pa.types.is_large_string(prompt_col.type)
    if over_budget_indices and not is_str_prompt:
        # Preserve blank_conversation's refusal of non-text content parts on over-budget rows.
        for idx in over_budget_indices:
            msgs = fold_system_into_conversation(
                list(as_conversation(prompt_col[idx].as_py())), system_prompt, model_supports_system_role=True
            )
            blank_conversation(msgs)

    all_kept = len(keep_indices) == full_table.num_rows
    take_idx = None if all_kept else pa.array(keep_indices, type=pa.int64())
    arrow_schema = features.arrow_schema
    prompt_pa_type = arrow_schema.field("prompt").type
    answer_pa_type = arrow_schema.field("answer").type
    conv_pa_type = arrow_schema.field("conversation").type

    kept_prompts = all_prompts if all_kept else [all_prompts[i] for i in keep_indices]
    prompt_arr = _chunked_array_from_list(kept_prompts, prompt_pa_type)

    if answer_field and answer_field in full_table.column_names:
        ans_col = full_table.column(answer_field)
        if take_idx is not None:
            ans_col = ans_col.take(take_idx)
        if pa.types.is_string(ans_col.type) or pa.types.is_large_string(ans_col.type):
            answer_arr = pc.fill_null(ans_col, "").cast(answer_pa_type)
        else:
            answer_arr = _chunked_array_from_list(
                [str(v) if v is not None else "" for v in ans_col.to_pylist()], answer_pa_type
            )
    else:
        answer_arr = _chunked_array_from_list([""] * len(keep_indices), answer_pa_type)

    kept_src = prompt_col if take_idx is None else prompt_col.take(take_idx)
    if is_str_prompt:
        raw_list = kept_src.to_pylist()
        if system_prompt:
            sys_msg = {"role": "system", "content": system_prompt}
            conv_list = [[sys_msg, {"role": "user", "content": text}] for text in raw_list]
        else:
            conv_list = [[{"role": "user", "content": text}] for text in raw_list]
        conv_arr = _chunked_array_from_list(conv_list, conv_pa_type)
    elif not system_prompt:
        conv_arr = (
            kept_src if kept_src.type == conv_pa_type else _chunked_array_from_list(kept_src.to_pylist(), conv_pa_type)
        )
    else:
        conv_list = [
            fold_system_into_conversation(list(as_conversation(raw)), system_prompt, model_supports_system_role=True)
            for raw in kept_src.to_pylist()
        ]
        conv_arr = _chunked_array_from_list(conv_list, conv_pa_type)

    out_table = pa.table(
        {"prompt": prompt_arr, "conversation": conv_arr, "answer": answer_arr},
        schema=arrow_schema,
    )
    return Dataset(InMemoryTable(out_table), info=DatasetInfo(features=features), split=split_ds.split)


def render_rlvr_online_split_fast(
    split_ds: Dataset,
    tokenizer: PreTrainedTokenizerBase,
    *,
    features: Features,
    prompt_field: str,
    answer_field: str | None = "answer",
    system_prompt: str | None = None,
    max_prompt_length: int | None = None,
    reasoning_effort: str | None = None,
    num_workers: int,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
    scratch_dir: str | None = None,
) -> Dataset | None:
    """Render and filter an online RLVR split in zero-torch Jinja subprocesses when eligible; else ``None``."""
    spec = resolve_rlvr_online_subprocess_spec(
        split_ds,
        tokenizer,
        features=features,
        prompt_field=prompt_field,
        system_prompt=system_prompt,
        reasoning_effort=reasoning_effort,
        num_workers=num_workers,
        tools_field=tools_field,
        reasoning_effort_field=reasoning_effort_field,
    )
    if spec is None:
        return None
    return render_rlvr_online_split_from_spec(
        split_ds,
        tokenizer,
        spec,
        features=features,
        prompt_field=prompt_field,
        answer_field=answer_field,
        system_prompt=system_prompt,
        max_prompt_length=max_prompt_length,
        reasoning_effort=reasoning_effort,
        scratch_dir=scratch_dir,
    )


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
        completion_ids = _close_completions(completion_ids, tokenizer, eos_token_ids, max_completion_length)
    else:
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
            completion_ids = _close_completions(completion_ids, tokenizer, eos_token_ids, max_completion_length)
        elif completion_cap is None and completions and getattr(tokenizer, "is_fast", False):
            encoded = tokenizer([prompt, *completions], add_special_tokens=False)["input_ids"]
            prompt_ids = encoded[0]
            completion_ids = _close_completions(encoded[1:], tokenizer, eos_token_ids, max_completion_length)
        else:
            prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
            completion_ids = tokenize_completions_alone(
                completions, tokenizer, max_completion_length=max_completion_length, eos_token_ids=eos_token_ids
            )

    if lacks_emitted_bos(prompt_ids, tokenizer):
        prompt_ids = [tokenizer.bos_token_id] + prompt_ids
    if is_bounded_length(max_prompt_length):
        keep_start = truncation_mode == "keep_start"
        prompt_ids = prompt_ids[:max_prompt_length] if keep_start else prompt_ids[-max_prompt_length:]
    return prompt_ids, completion_ids


def tokenize_completions_alone(
    completions: Sequence[str],
    tokenizer: PreTrainedTokenizerBase,
    *,
    max_completion_length: int | None,
    eos_token_ids: frozenset[int],
) -> list[list[int]]:
    """Each completion tokenized on its own, as a stored rollout was sampled, then closed and cut to the budget."""
    # Tokenizer-side, so truncation_side holds, and only under a real cap: HF cuts `max_length=None` at its max.
    completion_cap = max_completion_length if is_bounded_length(max_completion_length) else None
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
                text, truncation=completion_cap is not None, max_length=completion_cap, add_special_tokens=False
            )["input_ids"]
            for text in completions
        ]
    return _close_completions(completion_ids, tokenizer, eos_token_ids, max_completion_length)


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
