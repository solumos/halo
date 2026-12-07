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
        compiled = _compile_jinja_template(template_str)
        render_ctx = {**_BASE_RENDER_KWARGS, **specials, **static_kwargs}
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
            table = table.take(indices.column(0).combine_chunks())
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
    compiled = _compile_jinja_template(cfg["template_str"])
    render_ctx = {**_BASE_RENDER_KWARGS, **cfg["special_tokens"], **cfg["static_kwargs"]}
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
    compiled = _compile_jinja_template(cfg["template_str"])
    render_ctx = {**_BASE_RENDER_KWARGS, **cfg["special_tokens"]}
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
        p_text = compiled.render(messages=p_conv, **render_ctx)
        fc_text = compiled.render(messages=fc_conv, **render_ctx)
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
    compiled = _compile_jinja_template(cfg["template_str"])
    render_ctx = {**_BASE_RENDER_KWARGS, **cfg["special_tokens"]}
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
        p_text = compiled.render(messages=p_conv, **render_ctx)
        row_comps: list[str] = []
        for comp in comp_list:
            _conv.reject_image_content(comp, "offline GRPO field 'completions'")
            full_conv = _resolve_worker_conversation(p_msgs + comp, wire_form_ok=wire_form_ok)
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
    compiled = _compile_jinja_template(cfg["template_str"])
    render_ctx = {
        **_BASE_RENDER_KWARGS,
        **cfg["special_tokens"],
        **cfg["static_kwargs"],
        "add_generation_prompt": True,
    }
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
        text = compiled.render(messages=prepped, **render_ctx)
        if strip_bos and text.startswith(strip_bos):
            text = text[strip_bos_len:]
        rendered.append(text)
    return pa.table({"prompt": pa.array(rendered, type=pa.large_string())})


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
