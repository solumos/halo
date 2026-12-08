"""One prompt and its completions, rendered and tokenized the same way wherever a trainer stores them as text."""

from collections.abc import Callable, Iterable, Sequence
from functools import partial
from typing import Any

from transformers import PreTrainedTokenizerBase

from halo.data.chat_render import lacks_emitted_bos, render_chat_template, resolve_template_conversation
from halo.data.turn_markers import lacks_terminator
from halo.models.introspection.context_window import is_bounded_length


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
