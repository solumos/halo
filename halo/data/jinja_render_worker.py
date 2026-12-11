"""Zero-torch standalone Jinja rendering worker for deadlock-free multi-core chat and preference templates."""

from __future__ import annotations

import contextlib
import datetime
import hashlib
import importlib.util
import json
import os
import pickle
import subprocess
import sys
import tempfile
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

import jinja2
import jinja2.ext
import numpy as np
import pyarrow as pa
from jinja2.sandbox import ImmutableSandboxedEnvironment

if __package__:
    from halo.data import conversation as _conv
else:
    _conv_spec = importlib.util.spec_from_file_location(
        "_halo_conversation", Path(__file__).with_name("conversation.py")
    )
    assert _conv_spec is not None and _conv_spec.loader is not None
    _conv = importlib.util.module_from_spec(_conv_spec)
    _conv_spec.loader.exec_module(_conv)

_FLAG_LAST_ASSISTANT = 1
_FLAG_LAST_TOOL_CALL = 2
_WORKER_SCRIPT = str(Path(__file__).resolve())
_worker_source_digest: str | None = None
_SPECIAL_TOKEN_ATTRS = ("bos_token", "eos_token", "pad_token", "unk_token", "sep_token", "cls_token", "mask_token")
_BASE_RENDER_KWARGS: dict[str, Any] = {
    "tools": None,
    "documents": None,
    "continue_final_message": False,
    "add_generation_prompt": False,
}
_MUSE_SPARK_TEMPLATE_SHA256 = "662581e059c0ef8566f6d3e880462de5b6482932a5b56e5c9bca2da190880891"
_MUSE_GLIMMER_TEMPLATE_SHA256 = "d3b1ddb2ded615b720b6d853099747af76e6a141a5f5797856b905bb0e51bc56"
_MUSE_SPARK_EFFORT_MAP: dict[str, int] = {"low": 8, "medium": 32, "high": 256, "xhigh": 512}
_MUSE_SPARK_VALID_RECIPIENTS = (
    "Use the appropriate recipient for each message:\n\n"
    '- "self": private reasoning and tool planning.\n'
    '- "commentary": user-visible intermediate updates while the assistant will continue working, including '
    "messages sent to the user before or between tool calls.\n"
    '- "user": messages that end the assistant turn, such as a completed response or clarification question '
    "that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n"
    '# Valid recipients: "self", "commentary", "user".'
)
_MUSE_GLIMMER_SYS_META = '# Valid recipients: "self", "user".'


def _muse_spark_esc(text: str) -> str:
    if "<" not in text:
        return text
    return (
        text.replace("<|", "< |")
        .replace("<image>", "< image>")
        .replace("<video>", "< video>")
        .replace("<audio>", "< audio>")
    )


def _normalize_reasoning_effort_words(text: str) -> str:
    if "effort" not in text and "Effort" not in text and "EFFORT" not in text:
        return text
    return (
        text.replace("Reasoning effort", "Reasoning strength")
        .replace("Reasoning Effort", "Reasoning Strength")
        .replace("reasoning effort", "reasoning strength")
        .replace("REASONING EFFORT", "REASONING STRENGTH")
    )


def has_fast_template_renderer(template_str: str | None) -> bool:
    """Cheap SHA-256 check for whether ``template_str`` has a verified pure-Python fast-path renderer."""
    if not isinstance(template_str, str) or not template_str:
        return False
    digest = hashlib.sha256(template_str.encode("utf-8")).hexdigest()
    return digest in (_MUSE_SPARK_TEMPLATE_SHA256, _MUSE_GLIMMER_TEMPLATE_SHA256)


def resolve_muse_fast_template_params(
    template_str: str,
    special_tokens: dict[str, Any],
    static_kwargs: dict[str, Any],
    *,
    system_prompt: str | None = None,
    supports_system: bool = True,
    strip_bos_token: str | None = None,
    add_generation_prompt: bool = False,
) -> dict[str, Any] | None:
    """Return precomputed UTF-8 byte parameters for the C99 Arrow Meta Muse chat renderer, or ``None``."""
    if not supports_system:
        return None
    if system_prompt is not None and (not isinstance(system_prompt, str) or not system_prompt.isascii()):
        return None
    render_ctx = {
        **_BASE_RENDER_KWARGS,
        **special_tokens,
        **static_kwargs,
        "add_generation_prompt": bool(add_generation_prompt),
    }
    if render_ctx.get("tools"):
        return None
    bos = render_ctx.get("bos_token")
    if not isinstance(bos, str):
        return None
    digest = hashlib.sha256(template_str.encode("utf-8")).hexdigest()
    bos_b = bos.encode("utf-8")
    strip_b = strip_bos_token.encode("utf-8") if isinstance(strip_bos_token, str) and strip_bos_token else b""
    sys_prompt_b = system_prompt.encode("utf-8") if system_prompt else b""

    if digest == _MUSE_SPARK_TEMPLATE_SHA256:
        effort = render_ctx.get("reasoning_effort") or "xhigh"
        if not isinstance(effort, str) or effort not in _MUSE_SPARK_EFFORT_MAP:
            return None
        cutoff_date = render_ctx.get("cutoff_date", "2026-01-04")
        current_date = render_ctx.get("current_date")
        if not isinstance(cutoff_date, str) or (current_date is not None and not isinstance(current_date, str)):
            return None
        prefix_parts = ["You are a helpful AI assistant.", f"Knowledge cutoff: {cutoff_date}."]
        if current_date:
            prefix_parts.append(f"Current date: {current_date}.")
        rs_line = f"Reasoning strength: {_MUSE_SPARK_EFFORT_MAP[effort]}."
        default_sys_block = (
            f"{bos}<|start|>system<|message|>"
            + "\n\n".join([*prefix_parts, rs_line, _MUSE_SPARK_VALID_RECIPIENTS])
            + "<|eot|>"
        )
        prefix_joined = "\n\n".join(prefix_parts)
        default_sys_b = default_sys_block.encode("utf-8")
        # Both branches emit bos_b at byte 0; strip upfront when strip_b == bos_b to skip per-row memmove.
        if strip_b and strip_b == bos_b:
            bos_b = b""
            default_sys_b = default_sys_b[len(strip_b) :]
            strip_b = b""
        return {
            "mode": 1,
            "add_generation_prompt": bool(add_generation_prompt),
            "bos": bos_b,
            "strip_bos": strip_b,
            "default_sys_block": default_sys_b,
            "prefix_joined": prefix_joined.encode("utf-8"),
            "rs_line": rs_line.encode("utf-8"),
            "sys_meta": _MUSE_SPARK_VALID_RECIPIENTS.encode("utf-8"),
            "system_prompt": sys_prompt_b,
        }

    if digest == _MUSE_GLIMMER_TEMPLATE_SHA256:
        if render_ctx.get("response_format"):
            return None
        rs = render_ctx.get("reasoning_effort") or render_ctx.get("reasoning_strength") or "high"
        kc = render_ctx.get("knowledge_cutoff") or "2026-01-04"
        cd = render_ctx.get("current_date")
        if not isinstance(rs, str) or not isinstance(kc, str) or (cd is not None and not isinstance(cd, str)):
            return None
        rs_line = f"Reasoning strength: {rs}."
        date_line = f"\nCurrent date: {cd}." if cd else ""
        default_sys_block = (
            f"{bos}<|start|>system<|message|>You are a helpful AI assistant.\nKnowledge cutoff: {kc}.{date_line}"
            f"\n\n{rs_line}\n\n{_MUSE_GLIMMER_SYS_META}<|eot|>"
        )
        default_sys_b = default_sys_block.encode("utf-8")
        if strip_b and strip_b == bos_b:
            bos_b = b""
            default_sys_b = default_sys_b[len(strip_b) :]
            strip_b = b""
        return {
            "mode": 2,
            "add_generation_prompt": bool(add_generation_prompt),
            "bos": bos_b,
            "strip_bos": strip_b,
            "default_sys_block": default_sys_b,
            "prefix_joined": b"",
            "rs_line": rs_line.encode("utf-8"),
            "sys_meta": _MUSE_GLIMMER_SYS_META.encode("utf-8"),
            "system_prompt": sys_prompt_b,
        }

    return None


def build_fast_template_renderer(
    template_str: str, render_ctx: dict[str, Any]
) -> Callable[[list[dict[str, Any]]], str | None] | None:
    """Return a pure-Python fast renderer for verified Meta Muse templates (returning ``None`` per row to fall back
    to compiled Jinja2 on non-standard messages), or ``None`` when the template/kwargs are not fast-pathed."""
    if render_ctx.get("tools"):
        return None
    bos = render_ctx.get("bos_token")
    if not isinstance(bos, str):
        return None
    add_gen = bool(render_ctx.get("add_generation_prompt", False))
    digest = hashlib.sha256(template_str.encode("utf-8")).hexdigest()

    if digest == _MUSE_SPARK_TEMPLATE_SHA256:
        raw_effort = render_ctx.get("reasoning_effort")
        effort = raw_effort or "xhigh"
        if not isinstance(effort, str) or effort not in _MUSE_SPARK_EFFORT_MAP:
            return None
        cutoff_date = render_ctx.get("cutoff_date", "2026-01-04")
        current_date = render_ctx.get("current_date")
        if not isinstance(cutoff_date, str) or (current_date is not None and not isinstance(current_date, str)):
            return None
        prefix_parts = ["You are a helpful AI assistant.", f"Knowledge cutoff: {cutoff_date}."]
        if current_date:
            prefix_parts.append(f"Current date: {current_date}.")
        rs_line = f"Reasoning strength: {_MUSE_SPARK_EFFORT_MAP[effort]}."
        default_sys_block = (
            f"{bos}<|start|>system<|message|>"
            + "\n\n".join([*prefix_parts, rs_line, _MUSE_SPARK_VALID_RECIPIENTS])
            + "<|eot|>"
        )
        prefix_joined = "\n\n".join(prefix_parts)

        def _render_muse_spark(messages: list[dict[str, Any]]) -> str | None:
            if not isinstance(messages, list):
                return None
            if messages and isinstance(messages[0], dict) and messages[0].get("role") in ("system", "developer"):
                c0 = messages[0].get("content")
                if c0 is None:
                    inst = ""
                elif isinstance(c0, str):
                    inst = _normalize_reasoning_effort_words(_muse_spark_esc(c0))
                else:
                    return None
                sys_parts = [prefix_joined]
                if inst:
                    sys_parts.append(inst)
                if "reasoning strength:" not in inst.lower():
                    sys_parts.append(rs_line)
                sys_parts.append(_MUSE_SPARK_VALID_RECIPIENTS)
                out = [f"{bos}<|start|>system<|message|>{'\n\n'.join(sys_parts)}<|eot|>"]
                rest = messages[1:]
            else:
                out = [default_sys_block]
                rest = messages

            for msg in rest:
                if not isinstance(msg, dict):
                    return None
                role = msg.get("role")
                content = msg.get("content")
                if role == "user":
                    if msg.get("render_timestamp") and msg.get("timestamp"):
                        return None
                    if content is None:
                        body = ""
                    elif isinstance(content, str):
                        body = _muse_spark_esc(content)
                    else:
                        return None
                    out.append(f"<|start|>user<|message|>{body}<|eot|>")
                elif role == "assistant":
                    if (
                        msg.get("reasoning_content")
                        or msg.get("reasoning")
                        or msg.get("tool_calls")
                        or msg.get("recipient")
                        or msg.get("end_turn") is not None
                    ):
                        return None
                    if content is None:
                        body = ""
                    elif isinstance(content, str):
                        body = _muse_spark_esc(content)
                    else:
                        return None
                    out.append(f"<|start|>assistant to=user<|message|>{body}<|eot|>")
                elif role in ("system", "developer"):
                    if content is None:
                        body = ""
                    elif isinstance(content, str):
                        body = _muse_spark_esc(content)
                    else:
                        return None
                    out.append(f"<|start|>{role}<|message|>{body}<|eot|>")
                else:
                    return None
            if add_gen:
                out.append("<|start|>assistant")
            return "".join(out)

        return _render_muse_spark

    if digest == _MUSE_GLIMMER_TEMPLATE_SHA256:
        if render_ctx.get("response_format"):
            return None
        rs = render_ctx.get("reasoning_effort") or render_ctx.get("reasoning_strength") or "high"
        kc = render_ctx.get("knowledge_cutoff") or "2026-01-04"
        cd = render_ctx.get("current_date")
        if not isinstance(rs, str) or not isinstance(kc, str) or (cd is not None and not isinstance(cd, str)):
            return None
        rs_line = f"Reasoning strength: {rs}."
        date_line = f"\nCurrent date: {cd}." if cd else ""
        default_sys_block = (
            f"{bos}<|start|>system<|message|>You are a helpful AI assistant.\nKnowledge cutoff: {kc}.{date_line}"
            f"\n\n{rs_line}\n\n{_MUSE_GLIMMER_SYS_META}<|eot|>"
        )

        def _render_muse_glimmer(messages: list[dict[str, Any]]) -> str | None:
            if not isinstance(messages, list):
                return None
            has_system = False
            for msg in messages:
                if not isinstance(msg, dict):
                    return None
                if msg.get("role") == "system":
                    has_system = True
            out = [bos] if has_system else [default_sys_block]
            for msg in messages:
                role = msg.get("role")
                content = msg.get("content")
                if role == "user":
                    if content is None:
                        body = ""
                    elif isinstance(content, str):
                        body = content
                    else:
                        return None
                    out.append(f"<|start|>user<|message|>{body}<|eot|>")
                elif role == "assistant":
                    if (
                        msg.get("reasoning_content")
                        or msg.get("tool_calls")
                        or msg.get("recipient")
                        or msg.get("end_turn") is not None
                    ):
                        return None
                    if content is None:
                        body = ""
                    elif isinstance(content, str):
                        body = content
                    else:
                        return None
                    out.append(f"<|start|>assistant to=user<|message|>{body}<|eot|>")
                elif role == "system":
                    if content is None:
                        body = ""
                    elif isinstance(content, str):
                        body = _normalize_reasoning_effort_words(content)
                    else:
                        return None
                    if "reasoning strength" not in body.lower():
                        out.append(f"<|start|>system<|message|>{body}\n\n{rs_line}\n\n{_MUSE_GLIMMER_SYS_META}<|eot|>")
                    else:
                        out.append(f"<|start|>system<|message|>{body}\n\n{_MUSE_GLIMMER_SYS_META}<|eot|>")
                else:
                    return None
            if add_gen:
                out.append("<|start|>assistant")
            return "".join(out)

        return _render_muse_glimmer

    return None


def _tojson(
    value: Any,
    ensure_ascii: bool = False,
    indent: int | None = None,
    separators: tuple[str, str] | None = None,
    sort_keys: bool = False,
) -> str:
    return json.dumps(value, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)


def _raise_exception(message: str) -> None:
    raise jinja2.exceptions.TemplateError(message)


def _strftime_now(fmt: str) -> str:
    return datetime.datetime.now().strftime(fmt)


class _GenerationBlockExtension(jinja2.ext.Extension):
    """Scoped passthrough for HuggingFace's ``{% generation %}...{% endgeneration %}`` tag (used by Muse Spark and
    LFM2 templates) so standalone ``tokenize=False`` Jinja workers match ``tokenizer.apply_chat_template`` bit-for-bit."""

    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        return jinja2.nodes.Scope(body, lineno=lineno)


def _compile_jinja_template(template_str: str) -> jinja2.Template:
    """Compile a HF chat template with ``transformers``'s sandboxed Jinja2 environment."""
    env = ImmutableSandboxedEnvironment(
        trim_blocks=True,
        lstrip_blocks=True,
        extensions=["jinja2.ext.loopcontrols", _GenerationBlockExtension],
    )
    env.filters["tojson"] = _tojson
    env.globals["raise_exception"] = _raise_exception
    env.globals["strftime_now"] = _strftime_now
    return env.from_string(template_str)


def _collect_special_tokens(tokenizer: Any) -> dict[str, Any] | None:
    raw_map = getattr(tokenizer, "special_tokens_map", None)
    if not isinstance(raw_map, dict):
        return None
    specials: dict[str, Any] = {}
    for key, val in raw_map.items():
        if val is None or isinstance(val, str):
            specials[key] = val
        elif isinstance(val, list) and all(isinstance(item, str) for item in val):
            specials[key] = list(val)
        else:
            return None
    for attr in _SPECIAL_TOKEN_ATTRS:
        if attr not in specials:
            val = getattr(tokenizer, attr, None)
            if isinstance(val, str):
                specials[attr] = val
    return specials


def _is_plain_feature_dict(feat: Any) -> bool:
    """True only for plain Arrow-decoded features (no HF decoding hooks like Json, Image, Audio, or ClassLabel)."""
    if isinstance(feat, list):
        return len(feat) == 1 and _is_plain_feature_dict(feat[0])
    if not isinstance(feat, dict):
        return False
    ftype = feat.get("_type")
    if ftype == "Value":
        return True
    if ftype in ("Sequence", "List", "LargeList"):
        return _is_plain_feature_dict(feat.get("feature"))
    if ftype is None:
        return all(_is_plain_feature_dict(sub) for sub in feat.values())
    return False


def extract_jinja_render_spec(
    tokenizer: Any,
    *,
    sample_conversations: list[list[dict[str, Any]]],
    expected_renders: list[str],
    static_kwargs: dict[str, Any],
) -> tuple[str, dict[str, Any]] | None:
    """Return ``(template_str, special_tokens)`` when standalone Jinja2 matches ``tokenizer`` bit-for-bit on probes."""
    apply_fn = getattr(type(tokenizer), "apply_chat_template", None)
    if getattr(apply_fn, "__qualname__", None) != "PreTrainedTokenizerBase.apply_chat_template":
        return None
    template_str = getattr(tokenizer, "chat_template", None)
    if not isinstance(template_str, str) or not template_str:
        return None
    specials = _collect_special_tokens(tokenizer)
    if specials is None:
        return None
    try:
        render_ctx = {**_BASE_RENDER_KWARGS, **specials, **static_kwargs}
        fast_render = build_fast_template_renderer(template_str, render_ctx)
        if fast_render is not None and sample_conversations:
            fast_ok = True
            for conv, expected in zip(sample_conversations, expected_renders, strict=True):
                got = fast_render(conv)
                if got is None or got != expected:
                    fast_ok = False
                    break
            if fast_ok:
                return template_str, specials
        compiled = _compile_jinja_template(template_str)
        for conv, expected in zip(sample_conversations, expected_renders, strict=True):
            got = compiled.render(messages=conv, **render_ctx)
            if got != expected:
                return None
    except Exception:
        return None
    return template_str, specials


def worker_source_digest() -> str:
    """Stable SHA-256 digest of this worker script so dataset caches invalidate when worker logic changes."""
    global _worker_source_digest
    if _worker_source_digest is None:
        _worker_source_digest = hashlib.sha256(Path(_WORKER_SCRIPT).read_bytes()).hexdigest()[:16]
    return _worker_source_digest


def _resolve_backing_arrow_table(dataset: Any) -> pa.Table | None:
    if getattr(dataset, "_format_type", None) is not None or getattr(dataset, "_format_kwargs", None):
        return None
    if len(dataset) == 0:
        return None
    features = getattr(getattr(dataset, "info", None), "features", None)
    if features is None or not all(_is_plain_feature_dict(f) for f in features.to_dict().values()):
        return None
    table = getattr(dataset.data, "table", None)
    if isinstance(table, pa.Table):
        return table
    schema = getattr(dataset.data, "schema", None)
    num_cols = getattr(dataset.data, "num_columns", None)
    if isinstance(schema, pa.Schema) and isinstance(num_cols, int) and hasattr(dataset.data, "column"):
        return pa.Table.from_arrays([dataset.data.column(i) for i in range(num_cols)], schema=schema)
    return None


def has_plain_arrow_backing(dataset: Any) -> bool:
    """True when ``dataset`` has plain Arrow features and row-0 matches without materializing ``table.take(indices)``."""
    table = _resolve_backing_arrow_table(dataset)
    if table is None:
        return False
    n_rows = len(dataset)
    try:
        indices = getattr(dataset, "_indices", None)
        if indices is not None:
            idx_col = indices.column(0)
            if len(idx_col) != n_rows:
                return False
            row0_table = table.take(idx_col.slice(0, 1))
        else:
            if table.num_rows != n_rows:
                return False
            row0_table = table.slice(0, 1)
        return row0_table.to_pydict() == dataset[0:1]
    except Exception:
        return False


def extract_slim_arrow_table(dataset: Any) -> pa.Table | None:
    """Extract a plain ``pa.Table`` from ``dataset`` only when features are plain and row-0 decoding matches."""
    table = _resolve_backing_arrow_table(dataset)
    if table is None:
        return None
    n_rows = len(dataset)
    try:
        indices = getattr(dataset, "_indices", None)
        if indices is not None:
            idx_arr = indices.column(0).combine_chunks()
            idx_np = idx_arr.to_numpy(zero_copy_only=False) if idx_arr.null_count == 0 else None
            if (
                idx_np is not None
                and len(idx_np) > 0
                and int(idx_np[0]) >= 0
                and int(idx_np[-1]) < table.num_rows
                and int(idx_np[-1]) - int(idx_np[0]) == len(idx_np) - 1
                and (len(idx_np) == 1 or bool(np.all(np.diff(idx_np) == 1)))
            ):
                table = table.slice(int(idx_np[0]), len(idx_np))
            else:
                table = table.take(idx_arr)
        if table.num_rows != n_rows:
            return None
        if table.slice(0, 1).to_pydict() != dataset[0:1]:
            return None
    except Exception:
        return None
    return table


def _resolve_worker_conversation(conv: Any, *, wire_form_ok: bool) -> Any:
    if wire_form_ok or not _conv.has_wire_form_arguments(conv):
        return conv
    return _conv.parse_tool_call_arguments(conv)


def _render_chat_worker_slice(cfg: dict[str, Any], table: pa.Table, start: int, end: int) -> pa.Table:
    render_ctx = {**_BASE_RENDER_KWARGS, **cfg["special_tokens"], **cfg["static_kwargs"]}
    fast_render = build_fast_template_renderer(cfg["template_str"], render_ctx)
    compiled = None if fast_render is not None else _compile_jinja_template(cfg["template_str"])
    conv_field = cfg["conv_field"]
    system_prompt = cfg["system_prompt"]
    supports_system = cfg["supports_system"]
    strip_bos = cfg["strip_bos_token"]
    strip_bos_len = len(strip_bos) if strip_bos else 0
    wire_form_ok = cfg["wire_form_ok"]
    conv_err_label = f"conversation_field '{conv_field}'"

    n_rows = end - start
    raw_convs = table.slice(start, n_rows).column(conv_field).to_pylist()
    flags = np.zeros(n_rows, dtype=np.uint8)
    rendered: list[str] = []
    for idx, raw_conv in enumerate(raw_convs):
        conv = _conv.resolve_json_value(raw_conv)
        if isinstance(conv, list) and conv and isinstance(conv[-1], dict) and conv[-1].get("role") == "assistant":
            flags[idx] = _FLAG_LAST_ASSISTANT | (_FLAG_LAST_TOOL_CALL if conv[-1].get("tool_calls") else 0)
        _conv.reject_image_content(conv, conv_err_label)
        folded = _conv.fold_system_into_conversation(conv, system_prompt, supports_system)
        prepped = _resolve_worker_conversation(folded, wire_form_ok=wire_form_ok)
        text = fast_render(prepped) if fast_render is not None else None
        if text is None:
            if compiled is None:
                compiled = _compile_jinja_template(cfg["template_str"])
            text = compiled.render(messages=prepped, **render_ctx)
        if strip_bos and text.startswith(strip_bos):
            text = text[strip_bos_len:]
        rendered.append(text)
    return pa.Table.from_arrays(
        [pa.array(rendered, type=pa.large_string()), pa.array(flags, type=pa.uint8())],
        names=["text", "flags"],
    )


def _shared_message_prefix_len(a: list[dict[str, Any]], b: list[dict[str, Any]]) -> int:
    n = 0
    for x, y in zip(a, b, strict=False):
        if x.get("role") != y.get("role") or x.get("content") != y.get("content"):
            break
        n += 1
    return n


def _normalize_preference_row(row: dict[str, Any]) -> dict[str, Any]:
    chosen, rejected = row["chosen"], row["rejected"]
    prompt = _conv.as_conversation(row.get("prompt"))
    if not prompt:
        prompt = list(chosen[: _shared_message_prefix_len(chosen, rejected)])
        if not prompt:
            raise ValueError(
                "Preference row has no 'prompt' and chosen/rejected share no leading messages to extract one from."
            )
    for field in ("chosen", "rejected"):
        completion = row[field]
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


def _render_pref_worker_slice(cfg: dict[str, Any], table: pa.Table, start: int, end: int) -> pa.Table:
    render_ctx = {**_BASE_RENDER_KWARGS, **cfg["special_tokens"]}
    fast_render = build_fast_template_renderer(cfg["template_str"], render_ctx)
    compiled = None if fast_render is not None else _compile_jinja_template(cfg["template_str"])
    needed = cfg["needed_columns"]
    wire_form_ok = cfg["wire_form_ok"]

    n_rows = end - start
    slice_dict = table.slice(start, n_rows).to_pydict()
    prompt_texts: list[str] = []
    full_chosen_texts: list[str] = []
    full_rejected_texts: list[str] = []
    for idx in range(n_rows):
        row = _normalize_preference_row({col: slice_dict[col][idx] for col in needed})
        for field in ("prompt", "chosen", "rejected"):
            _conv.reject_image_content(row[field], f"preference field '{field}'")
        p_msgs = row["prompt"]
        p_conv = _resolve_worker_conversation(p_msgs, wire_form_ok=wire_form_ok)
        fc_conv = _resolve_worker_conversation(p_msgs + row["chosen"], wire_form_ok=wire_form_ok)
        fr_conv = _resolve_worker_conversation(p_msgs + row["rejected"], wire_form_ok=wire_form_ok)
        p_text = fast_render(p_conv) if fast_render is not None else None
        if p_text is None:
            if compiled is None:
                compiled = _compile_jinja_template(cfg["template_str"])
            p_text = compiled.render(messages=p_conv, **render_ctx)
        fc_text = fast_render(fc_conv) if fast_render is not None else None
        if fc_text is None:
            if compiled is None:
                compiled = _compile_jinja_template(cfg["template_str"])
            fc_text = compiled.render(messages=fc_conv, **render_ctx)
        fr_text = fast_render(fr_conv) if fast_render is not None else None
        if fr_text is None:
            if compiled is None:
                compiled = _compile_jinja_template(cfg["template_str"])
            fr_text = compiled.render(messages=fr_conv, **render_ctx)
        if not fc_text.startswith(p_text):
            raise ValueError(
                "Chat template broke the prefix invariant: template(prompt + chosen) does not start "
                "with template(prompt), so the completion cannot be split off. "
                f"prompt head: {p_text[:120]!r} / full head: {fc_text[:120]!r}"
            )
        if not fr_text.startswith(p_text):
            raise ValueError(
                "Chat template broke the prefix invariant: template(prompt + rejected) does not start "
                "with template(prompt), so the completion cannot be split off. "
                f"prompt head: {p_text[:120]!r} / full head: {fr_text[:120]!r}"
            )
        prompt_texts.append(p_text)
        full_chosen_texts.append(fc_text)
        full_rejected_texts.append(fr_text)
    return pa.table(
        {
            "p": pa.array(prompt_texts, type=pa.large_string()),
            "fc": pa.array(full_chosen_texts, type=pa.large_string()),
            "fr": pa.array(full_rejected_texts, type=pa.large_string()),
        }
    )


def _render_reward_worker_slice(cfg: dict[str, Any], table: pa.Table, start: int, end: int) -> pa.Table:
    compiled = _compile_jinja_template(cfg["template_str"])
    render_ctx = {**_BASE_RENDER_KWARGS, **cfg["special_tokens"]}
    has_prompt = cfg["has_prompt"]

    n_rows = end - start
    slice_dict = table.slice(start, n_rows).to_pydict()
    prompts = slice_dict["prompt"] if has_prompt else None
    chosens = slice_dict["chosen"]
    rejecteds = slice_dict["rejected"]
    chosen_texts: list[str] = []
    rejected_texts: list[str] = []
    for idx in range(n_rows):
        c_conv = (prompts[idx] + chosens[idx]) if prompts is not None else chosens[idx]
        r_conv = (prompts[idx] + rejecteds[idx]) if prompts is not None else rejecteds[idx]
        chosen_texts.append(compiled.render(messages=c_conv, **render_ctx))
        rejected_texts.append(compiled.render(messages=r_conv, **render_ctx))
    return pa.table(
        {
            "c": pa.array(chosen_texts, type=pa.large_string()),
            "r": pa.array(rejected_texts, type=pa.large_string()),
        }
    )


def _render_offline_grpo_worker_slice(cfg: dict[str, Any], table: pa.Table, start: int, end: int) -> pa.Table:
    render_ctx = {**_BASE_RENDER_KWARGS, **cfg["special_tokens"]}
    fast_render = build_fast_template_renderer(cfg["template_str"], render_ctx)
    compiled = None if fast_render is not None else _compile_jinja_template(cfg["template_str"])
    wire_form_ok = cfg["wire_form_ok"]

    n_rows = end - start
    slice_dict = table.slice(start, n_rows).to_pydict()
    prompts = slice_dict["prompt"]
    completions_col = slice_dict["completions"]
    prompt_texts: list[str] = []
    completion_texts: list[list[str]] = []
    for idx in range(n_rows):
        p_msgs = prompts[idx]
        comp_list = completions_col[idx]
        _conv.reject_image_content(p_msgs, "offline GRPO field 'prompt'")
        p_conv = _resolve_worker_conversation(p_msgs, wire_form_ok=wire_form_ok)
        p_text = fast_render(p_conv) if fast_render is not None else None
        if p_text is None:
            if compiled is None:
                compiled = _compile_jinja_template(cfg["template_str"])
            p_text = compiled.render(messages=p_conv, **render_ctx)
        row_comps: list[str] = []
        for comp in comp_list:
            _conv.reject_image_content(comp, "offline GRPO field 'completions'")
            full_conv = _resolve_worker_conversation(p_msgs + comp, wire_form_ok=wire_form_ok)
            full_text = fast_render(full_conv) if fast_render is not None else None
            if full_text is None:
                if compiled is None:
                    compiled = _compile_jinja_template(cfg["template_str"])
                full_text = compiled.render(messages=full_conv, **render_ctx)
            if not full_text.startswith(p_text):
                raise ValueError(
                    "Chat template broke the prefix invariant: template(prompt + completions) does not start "
                    "with template(prompt), so the completion cannot be split off. "
                    f"prompt head: {p_text[:120]!r} / full head: {full_text[:120]!r}"
                )
            row_comps.append(full_text[len(p_text) :])
        prompt_texts.append(p_text)
        completion_texts.append(row_comps)
    return pa.table(
        {
            "prompt": pa.array(prompt_texts, type=pa.large_string()),
            "completions": pa.array(completion_texts, type=pa.list_(pa.large_string())),
        }
    )


def _render_rlvr_online_worker_slice(cfg: dict[str, Any], table: pa.Table, start: int, end: int) -> pa.Table:
    render_ctx = {
        **_BASE_RENDER_KWARGS,
        **cfg["special_tokens"],
        **cfg["static_kwargs"],
        "add_generation_prompt": True,
    }
    fast_render = build_fast_template_renderer(cfg["template_str"], render_ctx)
    compiled = None if fast_render is not None else _compile_jinja_template(cfg["template_str"])
    prompt_field = cfg["prompt_field"]
    system_prompt = cfg["system_prompt"]
    strip_bos = cfg["strip_bos_token"]
    strip_bos_len = len(strip_bos) if strip_bos else 0
    wire_form_ok = cfg["wire_form_ok"]

    n_rows = end - start
    raw_prompts = table.slice(start, n_rows).column(prompt_field).to_pylist()
    rendered: list[str] = []
    for raw_prompt in raw_prompts:
        prompt_data = _conv.as_conversation(raw_prompt)
        if not isinstance(prompt_data, list):
            raise ValueError(f"Invalid prompt format: {type(prompt_data)}")
        messages = _conv.fold_system_into_conversation(
            list(prompt_data), system_prompt, model_supports_system_role=True
        )
        _conv.reject_image_content(messages, "generation prompt")
        prepped = _resolve_worker_conversation(messages, wire_form_ok=wire_form_ok)
        text = fast_render(prepped) if fast_render is not None else None
        if text is None:
            if compiled is None:
                compiled = _compile_jinja_template(cfg["template_str"])
            text = compiled.render(messages=prepped, **render_ctx)
        if strip_bos and text.startswith(strip_bos):
            text = text[strip_bos_len:]
        rendered.append(text)
    return pa.table({"prompt": pa.array(rendered, type=pa.large_string())})


def render_chat_table_in_process_fast(
    table: pa.Table,
    *,
    template_str: str,
    special_tokens: dict[str, Any],
    static_kwargs: dict[str, Any],
    conv_field: str,
    system_prompt: str | None,
    supports_system: bool,
    strip_bos_token: str | None,
    wire_form_ok: bool,
) -> tuple[pa.ChunkedArray, np.ndarray] | None:
    """Render an entire chat Arrow table in-process when ``build_fast_template_renderer`` handles the dataset's rows,
    avoiding Arrow IPC disk writes and subprocess spawns (~100x faster than Jinja2 sandbox). Falls back to ``None``
    (multi-worker rendering) if sampled rows require Jinja2 (e.g. ``reasoning_content`` or ``tool_calls``)."""
    render_ctx = {**_BASE_RENDER_KWARGS, **special_tokens, **static_kwargs}
    fast_render = build_fast_template_renderer(template_str, render_ctx)
    if fast_render is None:
        return None
    n_rows = table.num_rows
    if n_rows > 0:
        col = table.column(conv_field)
        probe_indices = sorted({0, n_rows // 3, (2 * n_rows) // 3, n_rows - 1})
        for probe_idx in probe_indices:
            raw_conv = col[probe_idx].as_py()
            conv = _conv.resolve_json_value(raw_conv)
            folded = _conv.fold_system_into_conversation(conv, system_prompt, supports_system)
            prepped = _resolve_worker_conversation(folded, wire_form_ok=wire_form_ok)
            if fast_render(prepped) is None:
                return None
    out = _render_chat_worker_slice(
        {
            "template_str": template_str,
            "special_tokens": special_tokens,
            "static_kwargs": static_kwargs,
            "conv_field": conv_field,
            "system_prompt": system_prompt,
            "supports_system": supports_system,
            "strip_bos_token": strip_bos_token,
            "wire_form_ok": wire_form_ok,
        },
        table,
        0,
        table.num_rows,
    )
    return pa.chunked_array(out.column("text").chunks, type=pa.large_string()), out.column("flags").to_numpy(
        zero_copy_only=False
    )


def render_offline_grpo_table_in_process_fast(
    table: pa.Table,
    *,
    template_str: str,
    special_tokens: dict[str, Any],
    wire_form_ok: bool,
) -> pa.Table | None:
    """Render an offline GRPO Arrow table in-process when ``build_fast_template_renderer`` handles sampled rows,
    avoiding Arrow IPC disk writes and subprocess spawns; returns ``None`` to fall back to multi-worker Jinja."""
    render_ctx = {**_BASE_RENDER_KWARGS, **special_tokens}
    fast_render = build_fast_template_renderer(template_str, render_ctx)
    if fast_render is None:
        return None
    n_rows = table.num_rows
    if n_rows > 0:
        p_col = table.column("prompt")
        c_col = table.column("completions")
        for probe_idx in sorted({0, n_rows // 3, (2 * n_rows) // 3, n_rows - 1}):
            p_msgs = p_col[probe_idx].as_py()
            p_conv = _resolve_worker_conversation(p_msgs, wire_form_ok=wire_form_ok)
            if fast_render(p_conv) is None:
                return None
            comps = c_col[probe_idx].as_py()
            if comps:
                full_conv = _resolve_worker_conversation(p_msgs + comps[0], wire_form_ok=wire_form_ok)
                if fast_render(full_conv) is None:
                    return None
    return _render_offline_grpo_worker_slice(
        {"template_str": template_str, "special_tokens": special_tokens, "wire_form_ok": wire_form_ok},
        table,
        0,
        n_rows,
    )


def render_rlvr_online_table_in_process_fast(
    table: pa.Table,
    *,
    template_str: str,
    special_tokens: dict[str, Any],
    static_kwargs: dict[str, Any],
    prompt_field: str,
    system_prompt: str | None,
    strip_bos_token: str | None,
    wire_form_ok: bool,
) -> pa.Table | None:
    """Render an online RLVR Arrow table in-process when ``build_fast_template_renderer`` handles sampled rows,
    avoiding Arrow IPC disk writes and subprocess spawns; returns ``None`` to fall back to multi-worker Jinja."""
    render_ctx = {**_BASE_RENDER_KWARGS, **special_tokens, **static_kwargs, "add_generation_prompt": True}
    fast_render = build_fast_template_renderer(template_str, render_ctx)
    if fast_render is None:
        return None
    n_rows = table.num_rows
    if n_rows > 0:
        p_col = table.column(prompt_field)
        for probe_idx in sorted({0, n_rows // 3, (2 * n_rows) // 3, n_rows - 1}):
            prompt_data = _conv.as_conversation(p_col[probe_idx].as_py())
            if not isinstance(prompt_data, list):
                return None
            messages = _conv.fold_system_into_conversation(
                list(prompt_data), system_prompt, model_supports_system_role=True
            )
            prepped = _resolve_worker_conversation(messages, wire_form_ok=wire_form_ok)
            if fast_render(prepped) is None:
                return None
    return _render_rlvr_online_worker_slice(
        {
            "template_str": template_str,
            "special_tokens": special_tokens,
            "static_kwargs": static_kwargs,
            "prompt_field": prompt_field,
            "system_prompt": system_prompt,
            "strip_bos_token": strip_bos_token,
            "wire_form_ok": wire_form_ok,
        },
        table,
        0,
        n_rows,
    )


def render_offline_grpo_table_in_process(
    table: pa.Table,
    *,
    template_str: str,
    special_tokens: dict[str, Any],
    wire_form_ok: bool,
) -> pa.Table:
    """Render an offline GRPO Arrow table in-process (fast path + lazy Jinja2 fallback) without spawning subprocesses."""
    return _render_offline_grpo_worker_slice(
        {"template_str": template_str, "special_tokens": special_tokens, "wire_form_ok": wire_form_ok},
        table,
        0,
        table.num_rows,
    )


def render_rlvr_online_table_in_process(
    table: pa.Table,
    *,
    template_str: str,
    special_tokens: dict[str, Any],
    static_kwargs: dict[str, Any],
    prompt_field: str,
    system_prompt: str | None,
    strip_bos_token: str | None,
    wire_form_ok: bool,
) -> pa.Table:
    """Render an online RLVR Arrow table in-process (fast path + lazy Jinja2 fallback) without spawning subprocesses."""
    return _render_rlvr_online_worker_slice(
        {
            "template_str": template_str,
            "special_tokens": special_tokens,
            "static_kwargs": static_kwargs,
            "prompt_field": prompt_field,
            "system_prompt": system_prompt,
            "strip_bos_token": strip_bos_token,
            "wire_form_ok": wire_form_ok,
        },
        table,
        0,
        table.num_rows,
    )


def _reraise_worker_error(worker_id: int, err_path: str, stderr_text: str) -> None:
    if os.path.exists(err_path):
        with open(err_path, "rb") as handle:
            exc_name, exc_msg, tb_str = pickle.load(handle)
        if exc_name == "ValueError":
            raise ValueError(exc_msg)
        if exc_name == "TypeError":
            raise TypeError(exc_msg)
        raise RuntimeError(f"Jinja render worker {worker_id} failed:\n{tb_str}")
    raise RuntimeError(f"Jinja render worker {worker_id} exited with error:\n{stderr_text}")


def run_jinja_render_subprocesses(
    table: pa.Table,
    cfg: dict[str, Any],
    *,
    num_workers: int,
    scratch_dir: str | None,
) -> list[pa.Table]:
    """Render ``table`` across ``num_workers`` zero-torch subprocesses and return per-worker Arrow tables in order."""
    with tempfile.TemporaryDirectory(prefix="halo_jinja_spawn_", dir=scratch_dir) as tmp_dir:
        input_path = os.path.join(tmp_dir, "input.arrow")
        with pa.OSFile(input_path, "wb") as sink, pa.ipc.new_file(sink, table.schema) as writer:
            writer.write_table(table)

        worker_cfg = {**cfg, "input_path": input_path, "total_rows": table.num_rows, "num_workers": num_workers}
        cfg_path = os.path.join(tmp_dir, "cfg.pkl")
        with open(cfg_path, "wb") as handle:
            pickle.dump(worker_cfg, handle, protocol=pickle.HIGHEST_PROTOCOL)

        procs: list[tuple[int, str, str, subprocess.Popen[bytes]]] = []
        try:
            for worker_id in range(num_workers):
                out_path = os.path.join(tmp_dir, f"w{worker_id}.arrow")
                stderr_path = out_path + ".stderr"
                with open(stderr_path, "wb") as stderr_file:
                    proc = subprocess.Popen(
                        [sys.executable, _WORKER_SCRIPT, cfg_path, str(worker_id), out_path],
                        stdout=subprocess.DEVNULL,
                        stderr=stderr_file,
                    )
                procs.append((worker_id, out_path, stderr_path, proc))

            for worker_id, out_path, stderr_path, proc in procs:
                rc = proc.wait()
                if rc != 0:
                    stderr_text = ""
                    if os.path.exists(stderr_path):
                        with open(stderr_path, encoding="utf-8", errors="replace") as handle:
                            stderr_text = handle.read()
                    _reraise_worker_error(worker_id, out_path + ".err", stderr_text)
        except BaseException:
            for _wid, _out, _err, proc in procs:
                if proc.poll() is None:
                    proc.terminate()
            for _wid, _out, _err, proc in procs:
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            raise

        tables: list[pa.Table] = []
        for _wid, out_path, _err, _proc in procs:
            with pa.ipc.open_file(out_path) as reader:
                tables.append(reader.read_all())
            with contextlib.suppress(OSError):
                os.unlink(out_path)
        return tables


def _worker_entrypoint(cfg_path: str, worker_id: int, out_path: str) -> None:
    try:
        with open(cfg_path, "rb") as handle:
            cfg = pickle.load(handle)
        total_rows = cfg["total_rows"]
        num_workers = cfg["num_workers"]
        start = (total_rows * worker_id) // num_workers
        end = (total_rows * (worker_id + 1)) // num_workers
        with pa.memory_map(cfg["input_path"], "r") as mm, pa.ipc.open_file(mm) as reader:
            table = reader.read_all()
            if cfg["mode"] == "chat":
                out_table = _render_chat_worker_slice(cfg, table, start, end)
            elif cfg["mode"] == "pref":
                out_table = _render_pref_worker_slice(cfg, table, start, end)
            elif cfg["mode"] == "reward":
                out_table = _render_reward_worker_slice(cfg, table, start, end)
            elif cfg["mode"] == "offline_grpo":
                out_table = _render_offline_grpo_worker_slice(cfg, table, start, end)
            elif cfg["mode"] == "rlvr_online":
                out_table = _render_rlvr_online_worker_slice(cfg, table, start, end)
            else:
                raise ValueError(f"Unknown Jinja worker mode: {cfg['mode']!r}")
        with pa.OSFile(out_path, "wb") as sink, pa.ipc.new_file(sink, out_table.schema) as writer:
            writer.write_table(out_table)
    except BaseException as exc:
        err_path = out_path + ".err"
        with open(err_path, "wb") as handle:
            pickle.dump((type(exc).__name__, str(exc), traceback.format_exc()), handle)
        sys.exit(1)


if __name__ == "__main__":
    _worker_entrypoint(sys.argv[1], int(sys.argv[2]), sys.argv[3])
