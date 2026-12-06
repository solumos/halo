"""The SDPG self-distillation collators, text and VLM: the student batch plus a ``teacher_*`` branch whose last user
turn carries the privileged hint."""

import math
import string
from collections.abc import Mapping, Sequence
from typing import Any

import torch

from halo.data.chat_render import (
    close_final_assistant_turn,
    render_conversation,
    resolve_template_conversation,
    tokenize_rendered_batch,
    tokenize_training_conversation,
)
from halo.data.collators.tensor_padding import copy_flat_into_2d, try_flatten_int_sequences
from halo.data.collators.vlm import VLMDataCollator
from halo.data.completion_spans import (
    SELF_DISTILL_SPAN_POLICY,
    build_span_labels,
    build_training_labels,
    reject_untrainable_text_completions,
    resolve_span_bounds,
    resolve_spans_or_warn,
)
from halo.data.conversation import (
    chat_template_kwargs,
    fold_system_into_conversation,
    reject_image_content,
    resolve_row_tools,
)
from halo.data.turn_markers import reject_missing_response_marker, resolve_eos_token_ids, tokenize_response_template
from halo.data.vlm_render import SEQUENCE_ALIGNED_VISION_KEYS, batch_encode_no_specials, reuse_vlm_image_features
from halo.kernels.logprobs import LABEL_IGNORE_INDEX


def format_field_names(template: str) -> set[str]:
    """Names ``str.format`` looks up, nested specs included; a lone brace raises ``ValueError``, as it would there."""
    names: set[str] = set()
    for _, name, spec, _ in string.Formatter().parse(template):
        if name is not None:
            names |= {name, *format_field_names(spec or "")}
    return names


def hint_literal_bytes(template: str) -> int:
    """UTF-8 bytes of ``template`` outside its fields. A token spans at least one byte, so this bounds the tokens the
    literal text encodes to; a field's value is the dataset's and has no bound here."""
    return sum(len(literal.encode()) for literal, _, _, _ in string.Formatter().parse(template))


def privileged_hint(template: str, **slots: Any) -> str | None:
    """``None`` when a slot the template names is blank (it states its slots as fact); a slot the caller does not
    supply raises ``KeyError``."""
    named = {name: slots[name] for name in format_field_names(template)}
    if any(value is None or not str(value).strip() for value in named.values()):
        return None
    return template.format(**named)


def inject_privileged_hint(history: list[dict[str, Any]], hint: str | None) -> list[dict[str, Any]]:
    new_history = [dict(msg) for msg in history]
    if hint is None:
        return new_history
    for i in range(len(new_history) - 1, -1, -1):
        if new_history[i].get("role") != "user":
            continue
        content = new_history[i].get("content")
        if isinstance(content, str):
            new_history[i]["content"] = content + hint
        elif isinstance(content, list):
            new_history[i]["content"] = list(content) + [{"type": "text", "text": hint}]
        else:
            new_history[i]["content"] = hint
        break
    return new_history


def teacher_history(
    history: list[dict[str, Any]],
    row: Mapping[str, Any],
    *,
    hint_template: str,
    answer_field: str | None,
    solution_field: str | None,
) -> list[dict[str, Any]]:
    """The teacher branch's conversation, for both collators and the VLM over-length filter."""
    hint = privileged_hint(
        hint_template,
        answer=row.get(answer_field) if answer_field else None,
        solution=row.get(solution_field) if solution_field else None,
    )
    return inject_privileged_hint(history, hint)


def require_aligned_responses(batch: Mapping[str, torch.Tensor]) -> None:
    """Raise unless each row's branches supervise the same tokens in order: OPD pairs the k-th supervised position."""
    student, teacher = batch["labels"][:, 1:], batch["teacher_labels"][:, 1:]
    for row in range(student.size(0)):
        student_tokens = student[row][student[row] != LABEL_IGNORE_INDEX]
        teacher_tokens = teacher[row][teacher[row] != LABEL_IGNORE_INDEX]
        if not torch.equal(student_tokens, teacher_tokens):
            raise ValueError(
                f"Self-distillation row {row}: the student branch supervises {student_tokens.numel()} tokens "
                f"and the hinted teacher branch {teacher_tokens.numel()}, not the same sequence. OPD pairs "
                f"them position by position, so every pair would compare different tokens. Supervise the "
                f"completions only (train_on_completions_only with assistant_message_template), and use a "
                f"chat template whose assistant turns render the same with the hint in the user turn."
            )


def _checked_confidences(split, field: str) -> torch.Tensor:
    """A split's confidences as float64, refused unless every value lies in ``[0, 1]``."""
    values = list(split[field])
    confidences = torch.tensor([math.nan if value is None else float(value) for value in values], dtype=torch.float64)
    outside = ~((confidences >= 0) & (confidences <= 1))
    if outside.any():
        first = int(outside.nonzero()[0])
        raise ValueError(
            f"confidence_field={field!r} holds {int(outside.sum())} value(s) outside [0, 1] (row {first}: "
            f"{values[first]!r}); each one weights its row's loss by conf ** confidence_power."
        )
    return confidences


def confidence_normalizer(train, test, field: str, power: float) -> float:
    """The train split's mean of ``conf ** power``, the one divisor every batch shares (a per-batch mean is 1.0 at
    batch size 1); ``test`` is range-checked too."""
    if test is not None:
        _checked_confidences(test, field)
    normalizer = float(_checked_confidences(train, field).pow(power).mean())
    if normalizer <= 0:
        raise ValueError(f"Every train confidence in {field!r} is 0, so every row would carry zero weight.")
    return normalizer


def confidence_weights(
    examples: Sequence[Mapping[str, Any]], field: str, power: float, normalizer: float
) -> torch.Tensor:
    confidences = torch.tensor([float(example[field]) for example in examples], dtype=torch.float32)
    return confidences**power / normalizer


class SelfDistillBranchMixin:
    """What both collators add to a student batch: privileged fields, hinted teacher history, confidence weights."""

    def _init_self_distill_fields(
        self,
        hint_template: str | None,
        answer_field: str | None,
        solution_field: str | None,
        confidence_field: str | None,
        confidence_power: float,
        confidence_normalizer: float | None,
    ) -> None:
        if confidence_field is not None and confidence_normalizer is None:
            raise ValueError(
                f"confidence_field={confidence_field!r} needs confidence_normalizer, the train split's mean of "
                f"conf ** confidence_power (confidence_normalizer()); a per-batch mean is 1.0 at batch size 1."
            )
        self.hint_template = hint_template
        self.answer_field = answer_field
        self.solution_field = solution_field
        self.confidence_field = confidence_field
        self.confidence_power = confidence_power
        self.confidence_normalizer = confidence_normalizer

    @property
    def builds_teacher_branch(self) -> bool:
        return self.hint_template is not None

    def cache_signature(self) -> dict[str, Any]:
        """Every knob this collator renders with, for the prep map's cache key: a map fingerprint reads a collator in
        ``fn_kwargs`` by class name alone, so a changed knob would serve stale rows."""
        return dict(vars(self))

    def _teacher_history(self, history: list[dict[str, Any]], example: dict[str, Any]) -> list[dict[str, Any]]:
        return teacher_history(
            history,
            example,
            hint_template=self.hint_template,
            answer_field=self.answer_field,
            solution_field=self.solution_field,
        )

    def _add_confidence_weights(self, batch: dict[str, torch.Tensor], examples: list[dict[str, Any]]) -> None:
        if self.confidence_field is not None:
            batch["confidence_weights"] = confidence_weights(
                examples, self.confidence_field, self.confidence_power, self.confidence_normalizer
            )


class SelfDistillTextCollator(SelfDistillBranchMixin):
    """Text collator (arXiv:2606.04036); ``hint_template=None`` builds no teacher branch. A row is rendered, tokenized
    and labelled once (:func:`encode_self_distill_row`, at prep), so collation pads; a raw row is encoded live."""

    def __init__(
        self,
        tokenizer,
        *,
        max_length: int,
        conversation_field: str,
        hint_template: str | None,
        train_on_completions_only: bool,
        answer_field: str | None,
        solution_field: str | None,
        confidence_power: float,
        confidence_field: str | None = None,
        confidence_normalizer: float | None = None,
        response_prompt_template: str | None = None,
        system_prompt: str | None = None,
        model_supports_system_role: bool = True,
        tools_field: str | None = None,
        reasoning_effort_field: str | None = None,
        interleaved_thinking: bool = False,
        model_config=None,
        generation_config=None,
    ):
        reject_missing_response_marker(response_prompt_template, train_on_completions_only, "Self-distillation")
        eos_token_ids = resolve_eos_token_ids(tokenizer, model_config, generation_config)
        if train_on_completions_only:
            reject_untrainable_text_completions(
                tokenizer, response_prompt_template, eos_token_ids, SELF_DISTILL_SPAN_POLICY, "Self-distillation"
            )
        self._init_self_distill_fields(
            hint_template, answer_field, solution_field, confidence_field, confidence_power, confidence_normalizer
        )
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.conversation_field = conversation_field
        self.system_prompt = system_prompt
        self.model_supports_system_role = model_supports_system_role
        self.tools_field = tools_field
        self.reasoning_effort_field = reasoning_effort_field
        self.interleaved_thinking = interleaved_thinking
        self.response_prompt_template = response_prompt_template
        self.train_on_completions_only = train_on_completions_only
        self.eos_token_ids = eos_token_ids
        self.span_bounds = (
            resolve_span_bounds(tokenizer, response_prompt_template, self.eos_token_ids)
            if train_on_completions_only
            else None
        )

    def encode_row(self, example: dict[str, Any]) -> dict[str, list[int]]:
        return encode_self_distill_row(example, self)

    def __call__(self, examples: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        rows = [example if "input_ids" in example else self.encode_row(example) for example in examples]
        batch = self._pad(rows, "")
        if self.builds_teacher_branch:
            batch.update(self._pad(rows, "teacher_"))
            require_aligned_responses(batch)
        self._add_confidence_weights(batch, examples)
        return batch

    def _pad(self, rows: list[dict[str, list[int]]], prefix: str) -> dict[str, torch.Tensor]:
        side = self.tokenizer.padding_side
        if side not in ("left", "right"):
            raise ValueError(f"padding_side must be 'left' or 'right', got {side!r}")
        left = side == "left"
        id_key = f"{prefix}input_ids"
        label_key = f"{prefix}labels"
        batch_size = len(rows)
        id_seqs = [row[id_key] for row in rows]
        label_seqs = [row[label_key] for row in rows]
        max_len = max((len(seq) for seq in id_seqs), default=0)
        max_label_len = max((len(seq) for seq in label_seqs), default=0)

        input_ids = torch.full((batch_size, max_len), self.tokenizer.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((batch_size, max_len), dtype=torch.long)
        labels = torch.full((batch_size, max_label_len), LABEL_IGNORE_INDEX, dtype=torch.long)
        flat_ids = try_flatten_int_sequences(id_seqs) if max_len > 0 else None
        if flat_ids is not None:
            copy_flat_into_2d(flat_ids, id_seqs, input_ids, attention_mask, left=left)
        else:
            for i, ids in enumerate(id_seqs):
                length = len(ids)
                if length:
                    start = max_len - length if left else 0
                    input_ids[i, start : start + length] = torch.as_tensor(ids, dtype=torch.long)
                    attention_mask[i, start : start + length] = 1
        flat_labels = try_flatten_int_sequences(label_seqs) if max_label_len > 0 else None
        if flat_labels is not None:
            copy_flat_into_2d(flat_labels, label_seqs, labels, left=left)
        else:
            for i, lbl in enumerate(label_seqs):
                lbl_len = len(lbl)
                if lbl_len:
                    lbl_start = max_label_len - lbl_len if left else 0
                    labels[i, lbl_start : lbl_start + lbl_len] = torch.as_tensor(lbl, dtype=torch.long)
        return {
            id_key: input_ids,
            f"{prefix}attention_mask": attention_mask,
            label_key: labels,
        }


class SelfDistillVLMDataCollator(SelfDistillBranchMixin, VLMDataCollator):
    """VLM collator (arXiv:2606.04036). The text-only hint leaves the image grid unchanged, so the trainer reuses the
    student's image tensors; ``hint_template=None`` builds no teacher branch."""

    _COMPLETION_SPAN_POLICY = SELF_DISTILL_SPAN_POLICY

    def __init__(
        self,
        *args,
        hint_template: str | None,
        answer_field: str | None,
        solution_field: str | None,
        confidence_power: float,
        confidence_field: str | None = None,
        confidence_normalizer: float | None = None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self._init_self_distill_fields(
            hint_template, answer_field, solution_field, confidence_field, confidence_power, confidence_normalizer
        )

    def audit_row(self, example: dict[str, Any]) -> dict[str, Any]:
        """Refuse a row whose branches would supervise different tokens; returns no columns. Reads the text before
        image placeholders (all in the user turn) expand; mapped at prep, where the raise is world-uniform."""
        if not self.builds_teacher_branch:
            return {}
        history = example.get("history", [])
        labels = []
        for branch in (history, self._teacher_history(history, example)):
            text = self._render(branch, example)
            input_ids = torch.tensor([self.tokenizer(text, add_special_tokens=False)["input_ids"]])
            labels.append(self._build_labels(input_ids, torch.ones_like(input_ids)))
        require_aligned_responses({"labels": labels[0], "teacher_labels": labels[1]})
        return {}

    def audit_batch(self, batch: dict[str, list[Any]]) -> dict[str, list[Any]]:
        """Batched equivalent of :meth:`audit_row`: renders and tokenizes student+teacher texts together."""
        if not self.builds_teacher_branch or not batch:
            return {}
        n_rows = len(next(iter(batch.values())))
        if n_rows == 0:
            return {}
        histories = batch.get("history")
        if histories is None:
            histories = [[] for _ in range(n_rows)]
        batch_keys = tuple(batch.keys())
        rows = [{k: batch[k][idx] for k in batch_keys} for idx in range(n_rows)]
        student_texts = [self._render(histories[idx], rows[idx]) for idx in range(n_rows)]
        teacher_texts = [
            self._render(self._teacher_history(histories[idx], rows[idx]), rows[idx]) for idx in range(n_rows)
        ]
        encoded_ids = batch_encode_no_specials(self.tokenizer, student_texts + teacher_texts)
        response_token_ids = self.response_token_ids if self.train_on_completions_only else None
        ignore_set = frozenset(self.image_token_ids) if self.image_token_ids else frozenset()
        for idx in range(n_rows):
            s_ids = encoded_ids[idx]
            t_ids = encoded_ids[n_rows + idx]
            if self.train_on_completions_only:
                if s_ids:
                    s_spans = resolve_spans_or_warn(
                        s_ids,
                        response_token_ids,
                        self.eos_token_ids,
                        train_on_last_assistant_only=False,
                        span_policy=self._COMPLETION_SPAN_POLICY,
                        response_prompt_template=self.response_prompt_template,
                        tokenizer=self.tokenizer,
                        row_label="example 0",
                        span_bounds=self.span_bounds,
                    )
                    s_lbl = build_span_labels(s_ids, s_ids, s_spans)
                else:
                    s_lbl = []
                if t_ids:
                    t_spans = resolve_spans_or_warn(
                        t_ids,
                        response_token_ids,
                        self.eos_token_ids,
                        train_on_last_assistant_only=False,
                        span_policy=self._COMPLETION_SPAN_POLICY,
                        response_prompt_template=self.response_prompt_template,
                        tokenizer=self.tokenizer,
                        row_label="example 0",
                        span_bounds=self.span_bounds,
                    )
                    t_lbl = build_span_labels(t_ids, t_ids, t_spans)
                else:
                    t_lbl = []
            else:
                s_lbl = list(s_ids)
                t_lbl = list(t_ids)
            if ignore_set:
                s_lbl = [LABEL_IGNORE_INDEX if v in ignore_set else v for v in s_lbl]
                t_lbl = [LABEL_IGNORE_INDEX if v in ignore_set else v for v in t_lbl]
            s_sup = [v for v in s_lbl[1:] if v != LABEL_IGNORE_INDEX]
            t_sup = [v for v in t_lbl[1:] if v != LABEL_IGNORE_INDEX]
            if s_sup != t_sup:
                require_aligned_responses(
                    {
                        "labels": torch.tensor([s_lbl], dtype=torch.long),
                        "teacher_labels": torch.tensor([t_lbl], dtype=torch.long),
                    }
                )
        return {}

    def __call__(self, examples):
        if self.builds_teacher_branch:
            with reuse_vlm_image_features(self.processor):
                batch = super().__call__(examples)
                # Never truncated: the hinted teacher is longer, and a cut would take response tokens the student keeps.
                teacher_batch = self._collate(
                    examples,
                    lambda example: self._teacher_history(example.get("history", []), example),
                    "teacher branch (student history + privileged hint)",
                )
            batch["teacher_input_ids"] = teacher_batch["input_ids"]
            batch["teacher_attention_mask"] = teacher_batch["attention_mask"]
            batch["teacher_labels"] = teacher_batch["labels"]
            # Per-token tensors (GLM-4.6V mm_token_type_ids, a prefix LM's token_type_ids) must be the teacher's own.
            for key in SEQUENCE_ALIGNED_VISION_KEYS:
                if key in teacher_batch:
                    batch[f"teacher_{key}"] = teacher_batch[key]
            require_aligned_responses(batch)
        else:
            batch = super().__call__(examples)

        self._add_confidence_weights(batch, examples)
        return batch


def _reject_over_length(seq_len: int, max_length: int, branch: str) -> None:
    if seq_len > max_length:
        raise ValueError(
            f"Self-distillation {branch} branch contains a {seq_len}-token sequence, "
            f"{seq_len - max_length} tokens over max_length={max_length}. Truncating "
            f"would cut response tokens that must stay byte-identical between student and teacher (OPD row "
            f"alignment). Raise max_length (the teacher needs headroom for the privileged hint) or "
            f"drop over-length rows before training."
        )


def _encode_branch(
    collator: SelfDistillTextCollator, conversation: list[dict[str, Any]], row: dict[str, Any], branch: str
) -> tuple[list[int], list[int]]:
    """Token ids, the last assistant turn closed where the template leaves it open and the row refused rather than
    truncated past ``max_length``, and labels masked outside completions with ``train_on_completions_only``. Both
    branches end on the same turn, so both take the same closing token and stay response-aligned."""
    encoded = tokenize_training_conversation(
        collator.tokenizer,
        conversation,
        row,
        collator.eos_token_ids,
        conversation_field=collator.conversation_field,
        system_prompt=collator.system_prompt,
        model_supports_system_role=collator.model_supports_system_role,
        interleaved_thinking=collator.interleaved_thinking,
        tools_field=collator.tools_field,
        reasoning_effort_field=collator.reasoning_effort_field,
    )
    input_ids = torch.tensor([encoded["input_ids"]])
    _reject_over_length(input_ids.size(1), collator.max_length, branch)
    labels = build_training_labels(
        input_ids,
        collator.tokenizer,
        collator.response_prompt_template,
        collator.train_on_completions_only,
        attention_mask=torch.ones_like(input_ids),
        eos_token_ids=collator.eos_token_ids,
        span_bounds=collator.span_bounds,
    )
    return input_ids[0].tolist(), labels[0].tolist()


def encode_self_distill_row(example: dict[str, Any], collator: SelfDistillTextCollator) -> dict[str, list[int]]:
    """``input_ids`` and ``labels`` per branch; an over-length branch or misaligned responses raise. Used for live
    collation of unencoded rows; prep maps :func:`encode_self_distill_batch`."""
    history = example[collator.conversation_field]
    branches = [("student", "", history)]
    if collator.builds_teacher_branch:
        hinted = teacher_history(
            history,
            example,
            hint_template=collator.hint_template,
            answer_field=collator.answer_field,
            solution_field=collator.solution_field,
        )
        branches.append(("teacher", "teacher_", hinted))
    encoded = {}
    for branch, prefix, conversation in branches:
        encoded[f"{prefix}input_ids"], encoded[f"{prefix}labels"] = _encode_branch(
            collator, conversation, example, branch
        )
    if collator.builds_teacher_branch:
        require_aligned_responses({key: torch.tensor([value]) for key, value in encoded.items()})
    return encoded


def _render_self_distill_conversations(
    collator: SelfDistillTextCollator,
    conversations: list[list[dict[str, Any]]],
    rows: list[dict[str, Any]],
) -> list[str]:
    """Render all conversations in one batched ``apply_chat_template`` call when no per-row template kwargs apply."""
    n_convs = len(conversations)
    if n_convs == 0:
        return []
    conv_label = f"conversation_field '{collator.conversation_field}'"
    static_kwargs = {"clear_thinking": False} if collator.interleaved_thinking else {}
    template_kwargs_list: list[dict[str, Any]] | None = None
    if collator.tools_field or collator.reasoning_effort_field:
        template_kwargs_list = [
            chat_template_kwargs(
                row,
                interleaved_thinking=collator.interleaved_thinking,
                tools_field=collator.tools_field,
                reasoning_effort_field=collator.reasoning_effort_field,
            )
            for row in rows
        ]
    if template_kwargs_list is None or all(kw == static_kwargs for kw in template_kwargs_list):
        prepared: list[Any] = []
        for conv in conversations:
            reject_image_content(conv, conv_label)
            folded = fold_system_into_conversation(conv, collator.system_prompt, collator.model_supports_system_role)
            prepared.append(resolve_template_conversation(collator.tokenizer, folded, with_tools=False))
        rendered: list[str] | None = None
        try:
            out = collator.tokenizer.apply_chat_template(
                prepared, tokenize=False, add_generation_prompt=False, **static_kwargs
            )
            if isinstance(out, list) and len(out) == n_convs and all(isinstance(t, str) for t in out):
                rendered = out
        except Exception:
            rendered = None
        if rendered is not None:
            return rendered
        # Folded already (in place when model_supports_system_role=False): render prepared directly without re-folding.
        return [
            collator.tokenizer.apply_chat_template(conv, tokenize=False, add_generation_prompt=False, **static_kwargs)
            for conv in prepared
        ]
    return [
        render_conversation(
            collator.tokenizer,
            conv,
            row,
            conversation_field=collator.conversation_field,
            system_prompt=collator.system_prompt,
            model_supports_system_role=collator.model_supports_system_role,
            interleaved_thinking=collator.interleaved_thinking,
            tools_field=collator.tools_field,
            reasoning_effort_field=collator.reasoning_effort_field,
        )
        for conv, row in zip(conversations, rows, strict=True)
    ]


def _build_self_distill_labels_one(
    ids: list[int],
    collator: SelfDistillTextCollator,
    response_token_ids: list[int] | None,
    eos_token_ids: frozenset[int] | None,
) -> list[int]:
    if not collator.train_on_completions_only:
        return list(ids)
    if not ids:
        return []
    spans = resolve_spans_or_warn(
        ids,
        response_token_ids,
        eos_token_ids,
        train_on_last_assistant_only=False,
        span_policy=SELF_DISTILL_SPAN_POLICY,
        response_prompt_template=collator.response_prompt_template,
        tokenizer=collator.tokenizer,
        row_label="example 0",
        span_bounds=collator.span_bounds,
    )
    return build_span_labels(ids, ids, spans)


def encode_self_distill_batch(
    batch: dict[str, list[Any]], collator: SelfDistillTextCollator
) -> dict[str, list[list[int]]]:
    """Batched equivalent of :func:`encode_self_distill_row`, rendering and tokenizing all student and teacher
    branches in one pass without per-row PyTorch tensor round-trips."""
    histories = batch[collator.conversation_field]
    n_rows = len(histories)
    if n_rows == 0:
        cols = (
            ("input_ids", "labels", "teacher_input_ids", "teacher_labels")
            if collator.builds_teacher_branch
            else ("input_ids", "labels")
        )
        return {col: [] for col in cols}

    needed_cols = tuple(
        col
        for col in (
            collator.answer_field,
            collator.solution_field,
            collator.tools_field,
            collator.reasoning_effort_field,
        )
        if col and col in batch
    )
    rows = [{col: batch[col][idx] for col in needed_cols} for idx in range(n_rows)]
    with_tools_per_row = [resolve_row_tools(row, collator.tools_field) is not None for row in rows]
    if collator.builds_teacher_branch:
        teacher_convs = [
            teacher_history(
                history,
                row,
                hint_template=collator.hint_template,
                answer_field=collator.answer_field,
                solution_field=collator.solution_field,
            )
            for history, row in zip(histories, rows, strict=True)
        ]
        all_convs = [*histories, *teacher_convs]
        all_rows = [*rows, *rows]
        all_with_tools = [*with_tools_per_row, *with_tools_per_row]
    else:
        all_convs = list(histories)
        all_rows = rows
        all_with_tools = with_tools_per_row

    rendered = _render_self_distill_conversations(collator, all_convs, all_rows)
    encoded_all = tokenize_rendered_batch(collator.tokenizer, rendered, truncation=False, padding=False)
    for encoded, conv, with_tools in zip(encoded_all, all_convs, all_with_tools, strict=True):
        close_final_assistant_turn(encoded, conv, collator.tokenizer, collator.eos_token_ids, with_tools=with_tools)

    reject_missing_response_marker(
        collator.response_prompt_template, collator.train_on_completions_only, "completion-only labels"
    )
    response_token_ids = (
        tokenize_response_template(collator.response_prompt_template, collator.tokenizer)
        if collator.train_on_completions_only
        else None
    )
    eos_token_ids = (
        (collator.eos_token_ids if collator.eos_token_ids is not None else resolve_eos_token_ids(collator.tokenizer))
        if collator.train_on_completions_only
        else None
    )

    student_ids: list[list[int]] = []
    student_labels: list[list[int]] = []
    teacher_ids: list[list[int]] = []
    teacher_labels: list[list[int]] = []
    # Validate length, build labels, and check alignment in exact row order to match encode_self_distill_row.
    for idx in range(n_rows):
        s_ids = encoded_all[idx]["input_ids"]
        _reject_over_length(len(s_ids), collator.max_length, "student")
        s_lbl = _build_self_distill_labels_one(s_ids, collator, response_token_ids, eos_token_ids)
        student_ids.append(s_ids)
        student_labels.append(s_lbl)
        if collator.builds_teacher_branch:
            t_ids = encoded_all[n_rows + idx]["input_ids"]
            _reject_over_length(len(t_ids), collator.max_length, "teacher")
            t_lbl = _build_self_distill_labels_one(t_ids, collator, response_token_ids, eos_token_ids)
            s_sup = [v for v in s_lbl[1:] if v != LABEL_IGNORE_INDEX]
            t_sup = [v for v in t_lbl[1:] if v != LABEL_IGNORE_INDEX]
            if s_sup != t_sup:
                require_aligned_responses({"labels": torch.tensor([s_lbl]), "teacher_labels": torch.tensor([t_lbl])})
            teacher_ids.append(t_ids)
            teacher_labels.append(t_lbl)

    out: dict[str, list[list[int]]] = {"input_ids": student_ids, "labels": student_labels}
    if collator.builds_teacher_branch:
        out["teacher_input_ids"] = teacher_ids
        out["teacher_labels"] = teacher_labels
    return out


def audit_self_distill_row(example: dict[str, Any], collator) -> dict[str, Any]:
    """Module-level seam for mapping ``audit_row`` with ``num_proc`` workers."""
    return collator.audit_row(example)


def audit_self_distill_batch(batch: dict[str, list[Any]], collator) -> dict[str, list[Any]]:
    """Module-level batched seam for mapping ``audit_batch`` with ``num_proc`` workers."""
    return collator.audit_batch(batch)
