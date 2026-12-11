"""Fast native chat tokenization: COW-fork Jinja rendering, C99 BPE encoding, and C99 completion-only labels."""

from __future__ import annotations

import contextlib
import hashlib
import multiprocessing
import os
import queue
import tempfile
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from datasets import Dataset, DatasetInfo, Features
from datasets.table import InMemoryTable
from transformers import PreTrainedTokenizer

from halo.data.chat_render import (
    probe_tokenizer_specials,
    render_conversation,
    resolve_final_turn_closer,
    resolve_template_conversation,
    supports_wire_form_arguments,
)
from halo.data.completion_spans import (
    SpanBounds,
    build_span_labels,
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
from halo.data.jinja_render_worker import (
    extract_jinja_render_spec,
    extract_slim_arrow_table,
    has_fast_template_renderer,
    render_chat_table_in_process_fast,
    resolve_muse_fast_template_params,
    run_jinja_render_subprocesses,
)
from halo.data.pipeline.coordinated_map import (
    PACK_BATCH_ROWS,
    get_scratch_cache_dir,
    resolve_map_num_proc,
    run_load_rank_first,
)
from halo.data.preprocessed.bpe_encoder import (
    NativeBpeEncoder,
    build_chat_labels_array,
    build_native_bpe_encoder,
    finalize_chat_ids_array,
    finalize_chat_ids_chunks,
    pack_bfd_chat_chunks,
    render_and_encode_muse_chat_table_native,
    render_muse_chat_table_native,
    warm_native_chat_pack,
)
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.text_tokenization import (
    find_fast_backend_tokenizer,
    find_tokenizer_json_path,
    get_shared_ones_array,
    is_fork_worker_safe,
    unpadded_untruncated,
)
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.model_loading.tokenizer_backend import GigatokenTokenizerProxy

# Conversations per batched apply_chat_template call inside each render worker.
_RENDER_BATCH_SIZE = 256
# Below this row count, in-process rendering avoids process-fork overhead.
_MIN_FORK_ROWS = 512
# Subprocess workers import Python+PyArrow+Jinja2 (~120 ms each), so only fan out on larger corpora.
_MIN_SUBPROCESS_ROWS = 8192
_MIN_OVERLAP_ENCODER_ROWS = _MIN_SUBPROCESS_ROWS
_SUBPROCESS_ROWS_PER_WORKER = 2048
_DEFAULT_RUN_JINJA_RENDER_SUBPROCESSES = run_jinja_render_subprocesses
_WORKER_POLL_SECONDS = 0.5
_FLAG_LAST_ASSISTANT = 1
_FLAG_LAST_TOOL_CALL = 2
_FLAG_WITH_TOOLS = 4
_IDS_TYPE = pa.list_(pa.int32())
_MASK_TYPE = pa.list_(pa.int8())
_MAX_CHUNK_TOKENS = 0x7FFF_0000


@dataclass(frozen=True)
class _ChatRenderState:
    """Read-only inputs inherited copy-on-write by forked chat-render workers."""

    dataset: Dataset
    tokenizer: PreTrainedTokenizer
    render_kwargs: dict[str, Any]
    strip_bos_token: str | None
    use_batched_template: bool
    static_template_kwargs: dict[str, Any]
    total_rows: int
    num_workers: int


_fork_render_state: _ChatRenderState | None = None


def _can_fork_render(num_proc: int, num_rows: int, tokenizer: Any) -> bool:
    """Whether COW fork render workers are safe and worthwhile for ``num_rows``."""
    return is_fork_worker_safe(num_proc, num_rows, _MIN_FORK_ROWS, tokenizer)


def _probe_batched_apply_chat_template(
    tokenizer: PreTrainedTokenizer,
    sample_conv: list[dict[str, Any]],
    static_kwargs: dict[str, Any],
) -> str | None:
    """Return the rendered string when ``tokenizer.apply_chat_template`` accepts a batch of conversations, else ``None``."""
    try:
        out = tokenizer.apply_chat_template(
            [sample_conv], tokenize=False, add_generation_prompt=False, **static_kwargs
        )
    except Exception:
        return None
    if isinstance(out, list) and len(out) == 1 and isinstance(out[0], str):
        return out[0]
    return None


def _render_slice(state: _ChatRenderState, start: int, end: int) -> tuple[pa.Array, np.ndarray]:
    """Render rows ``[start, end)`` into a ``large_string`` Arrow array and per-row ``uint8`` turn flags."""
    n_rows = end - start
    if n_rows <= 0:
        return pa.array([], type=pa.large_string()), np.empty(0, dtype=np.uint8)

    rkw = state.render_kwargs
    conv_field = rkw["conversation_field"]
    tools_field = rkw.get("tools_field")
    effort_field = rkw.get("reasoning_effort_field")
    system_prompt = rkw.get("system_prompt")
    supports_system = rkw.get("model_supports_system_role", True)
    strip_bos = state.strip_bos_token
    strip_bos_len = len(strip_bos) if strip_bos else 0
    tokenizer = state.tokenizer

    slice_dict = state.dataset[start:end]
    raw_convs = slice_dict[conv_field]
    flags = np.zeros(n_rows, dtype=np.uint8)
    rendered: list[str] = []

    if state.use_batched_template:
        static_kw = state.static_template_kwargs
        conv_err_label = f"conversation_field '{conv_field}'"
        for b0 in range(0, n_rows, _RENDER_BATCH_SIZE):
            b1 = min(n_rows, b0 + _RENDER_BATCH_SIZE)
            prepped: list[Any] = []
            for idx in range(b0, b1):
                conv = resolve_json_value(raw_convs[idx])
                if (
                    isinstance(conv, list)
                    and conv
                    and isinstance(conv[-1], dict)
                    and conv[-1].get("role") == "assistant"
                ):
                    flags[idx] = _FLAG_LAST_ASSISTANT | (_FLAG_LAST_TOOL_CALL if conv[-1].get("tool_calls") else 0)
                reject_image_content(conv, conv_err_label)
                folded = fold_system_into_conversation(conv, system_prompt, supports_system)
                prepped.append(resolve_template_conversation(tokenizer, folded, with_tools=False))
            batch_texts = tokenizer.apply_chat_template(
                prepped, tokenize=False, add_generation_prompt=False, **static_kw
            )
            if strip_bos:
                for text in batch_texts:
                    rendered.append(text[strip_bos_len:] if text.startswith(strip_bos) else text)
            else:
                rendered.extend(batch_texts)
    else:
        row_fields = [f for f in (conv_field, tools_field, effort_field) if f and f in slice_dict]
        for idx in range(n_rows):
            row = {f: slice_dict[f][idx] for f in row_fields}
            conv = resolve_json_value(raw_convs[idx])
            fval = 0
            if isinstance(conv, list) and conv and isinstance(conv[-1], dict) and conv[-1].get("role") == "assistant":
                fval |= _FLAG_LAST_ASSISTANT
                if conv[-1].get("tool_calls"):
                    fval |= _FLAG_LAST_TOOL_CALL
            if resolve_row_tools(row, tools_field) is not None:
                fval |= _FLAG_WITH_TOOLS
            flags[idx] = fval
            text = render_conversation(tokenizer, conv, row, **rkw)
            if strip_bos and text.startswith(strip_bos):
                text = text[strip_bos_len:]
            rendered.append(text)

    return pa.array(rendered, type=pa.large_string()), flags


def _fork_render_worker_main(worker_id: int, output_path: str, result_queue: Any) -> None:
    """COW-forked render worker: render one contiguous slice and write a 1-batch Arrow IPC file."""
    state = _fork_render_state
    try:
        assert state is not None
        start = (state.total_rows * worker_id) // state.num_workers
        end = (state.total_rows * (worker_id + 1)) // state.num_workers
        text_arr, flags_arr = _render_slice(state, start, end)
        tbl = pa.Table.from_arrays([text_arr, pa.array(flags_arr, type=pa.uint8())], names=["text", "flags"])
        with pa.ipc.new_file(output_path, tbl.schema) as writer:
            writer.write_table(tbl)
        result_queue.put((worker_id, output_path, None, None))
    except BaseException as exc:
        tb_str = traceback.format_exc()
        try:
            result_queue.put((worker_id, None, exc, tb_str))
        except Exception:
            result_queue.put((worker_id, None, None, tb_str))


def _render_all_rows(
    dataset: Dataset,
    tokenizer: PreTrainedTokenizer,
    render_kwargs: dict[str, Any],
    *,
    strip_bos_token: str | None,
    num_proc: int,
    cached_probe: dict[str, Any] | None = None,
) -> tuple[pa.ChunkedArray, np.ndarray]:
    """Render every conversation in ``dataset`` into a ``large_string`` Arrow column and ``uint8`` turn flags."""
    global _fork_render_state
    total_rows = len(dataset)
    if total_rows == 0:
        return pa.chunked_array([], type=pa.large_string()), np.empty(0, dtype=np.uint8)

    conv_field = render_kwargs["conversation_field"]
    tools_field = render_kwargs.get("tools_field")
    effort_field = render_kwargs.get("reasoning_effort_field")
    keep_cols = [f for f in (conv_field, tools_field, effort_field) if f and f in dataset.column_names]
    slim_ds = dataset.select_columns(keep_cols) if len(keep_cols) < len(dataset.column_names) else dataset

    can_batch = tools_field is None and effort_field is None
    static_kwargs = (
        chat_template_kwargs({}, render_kwargs.get("interleaved_thinking", False), None, None) if can_batch else {}
    )
    use_batched = False
    first_prepped: Any = None
    first_batched_render: str | None = None
    if cached_probe is not None and "use_batched" in cached_probe:
        use_batched = bool(cached_probe["use_batched"])
        first_prepped = cached_probe["first_prepped"]
        first_batched_render = cached_probe["first_batched_render"]
    elif can_batch:
        first_conv = resolve_json_value(slim_ds[0][conv_field])
        reject_image_content(first_conv, f"conversation_field '{conv_field}'")
        first_folded = fold_system_into_conversation(
            first_conv, render_kwargs.get("system_prompt"), render_kwargs.get("model_supports_system_role", True)
        )
        first_prepped = resolve_template_conversation(tokenizer, first_folded, with_tools=False)
        first_batched_render = _probe_batched_apply_chat_template(tokenizer, first_prepped, static_kwargs)
        use_batched = first_batched_render is not None
        if cached_probe is not None:
            cached_probe["use_batched"] = use_batched
            cached_probe["first_prepped"] = first_prepped
            cached_probe["first_batched_render"] = first_batched_render

    # Warm wire-form template probe once in parent so children never repeat it.
    if tools_field is not None:
        supports_wire_form_arguments(tokenizer, with_tools=True)

    num_workers = min(num_proc, max(1, total_rows // _RENDER_BATCH_SIZE))
    state = _ChatRenderState(
        dataset=slim_ds,
        tokenizer=tokenizer,
        render_kwargs=render_kwargs,
        strip_bos_token=strip_bos_token,
        use_batched_template=use_batched,
        static_template_kwargs=static_kwargs,
        total_rows=total_rows,
        num_workers=num_workers,
    )

    # Fast pure-Python renderer for verified Meta Muse templates (~70-100x faster than Jinja2 sandbox, zero IPC/fork).
    if (
        run_jinja_render_subprocesses is _DEFAULT_RUN_JINJA_RENDER_SUBPROCESSES
        and use_batched
        and first_prepped is not None
        and first_batched_render is not None
        and has_fast_template_renderer(getattr(tokenizer, "chat_template", None))
    ):
        if cached_probe is not None and "jinja_spec" in cached_probe:
            fast_spec = cached_probe["jinja_spec"]
        else:
            fast_spec = extract_jinja_render_spec(
                tokenizer,
                sample_conversations=[first_prepped],
                expected_renders=[first_batched_render],
                static_kwargs=static_kwargs,
            )
            if cached_probe is not None:
                cached_probe["jinja_spec"] = fast_spec
        if fast_spec is not None:
            slim_table = extract_slim_arrow_table(slim_ds)
            if slim_table is not None:
                template_str, special_tokens = fast_spec
                native_params = resolve_muse_fast_template_params(
                    template_str,
                    special_tokens,
                    static_kwargs,
                    system_prompt=render_kwargs.get("system_prompt"),
                    supports_system=render_kwargs.get("model_supports_system_role", True),
                    strip_bos_token=strip_bos_token,
                    add_generation_prompt=False,
                )
                if native_params is not None:
                    native_out = render_muse_chat_table_native(
                        slim_table, conv_field, native_params, num_threads=num_proc
                    )
                    if native_out is not None:
                        return native_out
                fast_out = render_chat_table_in_process_fast(
                    slim_table,
                    template_str=template_str,
                    special_tokens=special_tokens,
                    static_kwargs=static_kwargs,
                    conv_field=conv_field,
                    system_prompt=render_kwargs.get("system_prompt"),
                    supports_system=render_kwargs.get("model_supports_system_role", True),
                    strip_bos_token=strip_bos_token,
                    wire_form_ok=supports_wire_form_arguments(tokenizer, with_tools=False),
                )
                if fast_out is not None:
                    return fast_out

    if not _can_fork_render(num_workers, total_rows, tokenizer):
        sub_workers = min(num_proc, max(1, total_rows // _SUBPROCESS_ROWS_PER_WORKER))
        if (
            sub_workers > 1
            and total_rows >= _MIN_SUBPROCESS_ROWS
            and use_batched
            and first_prepped is not None
            and first_batched_render is not None
        ):
            if cached_probe is not None and "jinja_spec" in cached_probe:
                spec = cached_probe["jinja_spec"]
            else:
                spec = extract_jinja_render_spec(
                    tokenizer,
                    sample_conversations=[first_prepped],
                    expected_renders=[first_batched_render],
                    static_kwargs=static_kwargs,
                )
                if cached_probe is not None:
                    cached_probe["jinja_spec"] = spec
            slim_table = extract_slim_arrow_table(slim_ds) if spec is not None else None
            if spec is not None and slim_table is not None:
                template_str, special_tokens = spec
                worker_tables = run_jinja_render_subprocesses(
                    slim_table,
                    {
                        "mode": "chat",
                        "template_str": template_str,
                        "special_tokens": special_tokens,
                        "static_kwargs": static_kwargs,
                        "conv_field": conv_field,
                        "system_prompt": render_kwargs.get("system_prompt"),
                        "supports_system": render_kwargs.get("model_supports_system_role", True),
                        "strip_bos_token": strip_bos_token,
                        "wire_form_ok": supports_wire_form_arguments(tokenizer, with_tools=False),
                    },
                    num_workers=sub_workers,
                    scratch_dir=get_scratch_cache_dir(),
                )
                text_chunks = [c for tbl in worker_tables for c in tbl.column("text").chunks]
                flag_chunks = [tbl.column("flags").to_numpy(zero_copy_only=False) for tbl in worker_tables]
                return pa.chunked_array(text_chunks, type=pa.large_string()), np.concatenate(flag_chunks)
        text_arr, flags_arr = _render_slice(state, 0, total_rows)
        return pa.chunked_array([text_arr]), flags_arr

    with tempfile.TemporaryDirectory(prefix="halo_chat_render_", dir=get_scratch_cache_dir()) as tmp_dir:
        ctx = multiprocessing.get_context("fork")
        result_queue = ctx.Queue()
        processes: list[tuple[int, Any]] = []
        _fork_render_state = state
        try:
            for worker_id in range(num_workers):
                out_path = os.path.join(tmp_dir, f"w{worker_id}.arrow")
                proc = ctx.Process(target=_fork_render_worker_main, args=(worker_id, out_path, result_queue))
                proc.start()
                processes.append((worker_id, proc))

            paths: list[str | None] = [None] * num_workers
            received = 0
            while received < num_workers:
                try:
                    wid, path, err_exc, err_tb = result_queue.get(timeout=_WORKER_POLL_SECONDS)
                except queue.Empty:
                    dead = [wid for wid, proc in processes if paths[wid] is None and not proc.is_alive()]
                    if dead:
                        raise RuntimeError(f"Chat render worker(s) {dead} exited before reporting results.") from None
                    continue
                if err_tb is not None:
                    if err_exc is not None:
                        raise err_exc
                    raise RuntimeError(f"Chat render worker {wid} failed:\n{err_tb}")
                paths[wid] = path
                received += 1

            for _wid, proc in processes:
                proc.join()
                if proc.exitcode != 0:
                    raise RuntimeError(f"Chat render worker exited with code {proc.exitcode}.")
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
            _fork_render_state = None
            result_queue.cancel_join_thread()
            result_queue.close()

        text_chunks: list[pa.Array] = []
        flag_chunks: list[np.ndarray] = []
        for path in paths:
            assert path is not None
            try:
                with pa.OSFile(path, "rb") as src, pa.ipc.open_file(src) as reader:
                    tbl = reader.read_all()
            finally:
                with contextlib.suppress(OSError):
                    os.unlink(path)
            if tbl.num_rows > 0:
                text_chunks.extend(tbl.column("text").chunks)
                flag_chunks.append(tbl.column("flags").combine_chunks().to_numpy(zero_copy_only=False).copy())

        if not text_chunks:
            return pa.chunked_array([], type=pa.large_string()), np.empty(0, dtype=np.uint8)
        return pa.chunked_array(text_chunks), np.concatenate(flag_chunks)


def _all_rendered_rows_non_empty(col: pa.ChunkedArray) -> bool:
    """Zero-copy Arrow offset-diff check that every string row in ``col`` is non-null and non-empty."""
    if col.null_count != 0:
        return False
    for chunk in col.chunks:
        n = len(chunk)
        if n == 0:
            continue
        t = chunk.type
        if pa.types.is_string(t):
            dtype = np.int32
        elif pa.types.is_large_string(t):
            dtype = np.int64
        else:
            return False
        bufs = chunk.buffers()
        if len(bufs) < 2 or bufs[1] is None:
            return False
        offs = np.frombuffer(bufs[1], dtype=dtype, offset=chunk.offset * np.dtype(dtype).itemsize, count=n + 1)
        if not bool(np.all(offs[1:] > offs[:-1])):
            return False
    return True


def _encode_rendered_column(
    rendered_col: pa.ChunkedArray,
    row_flags: np.ndarray,
    tokenizer: PreTrainedTokenizer,
    backend: Any,
    native_encoder: NativeBpeEncoder | None,
    *,
    bos_id: int,
    num_proc: int,
) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray]:
    """Tokenize ``rendered_col`` into per-chunk ``(chunk_ids, chunk_offs, aligned_flags)`` via C99 BPE without
    single-threaded Arrow chunk concatenation."""
    n_rows = len(rendered_col)
    if n_rows == 0:
        return [], [], np.empty(0, dtype=np.uint8)

    if _all_rendered_rows_non_empty(rendered_col):
        all_non_empty = True
        encode_col = rendered_col
    else:
        byte_lens = pc.binary_length(rendered_col).combine_chunks().to_numpy(zero_copy_only=False)
        non_empty_mask = byte_lens > 0
        all_non_empty = bool(np.all(non_empty_mask))
        if not all_non_empty:
            if bos_id < 0:
                if not np.any(non_empty_mask):
                    return [], [], np.empty(0, dtype=np.uint8)
                rendered_col = rendered_col.filter(pa.array(non_empty_mask))
                row_flags = row_flags[non_empty_mask]
                n_rows = len(row_flags)
                all_non_empty = True
                encode_col = rendered_col
            else:
                encode_col = rendered_col.filter(pa.array(non_empty_mask))
        else:
            encode_col = rendered_col

    if native_encoder is not None and len(encode_col) > 0:
        with unpadded_untruncated(backend):
            tbl, _ = native_encoder.encode_column_batches_mt(
                encode_col,
                backend,
                batch_size=_RENDER_BATCH_SIZE,
                eos_id=None,
                append_eos=False,
                truncate=False,
                max_length=0,
                packing_strategy=None,
                include_attention_mask=False,
                num_threads=num_proc,
            )
        ids_chunks = tbl.column("input_ids").chunks
        total_vals = sum(len(chunk.values) for chunk in ids_chunks)
        if total_vals > _MAX_CHUNK_TOKENS:
            raise OverflowError("Encoded chat slice exceeded int32 Arrow list offsets.")
        if all_non_empty:
            chunk_ids: list[np.ndarray] = []
            chunk_offs: list[np.ndarray] = []
            for chunk in ids_chunks:
                if len(chunk) == 0:
                    continue
                chunk_offs.append(chunk.offsets.to_numpy(zero_copy_only=False).astype(np.int32, copy=False))
                chunk_ids.append(chunk.values.to_numpy(zero_copy_only=False).astype(np.int32, copy=False))
            return chunk_ids, chunk_offs, row_flags
        ids_col = ids_chunks[0] if len(ids_chunks) == 1 else pa.concat_arrays(ids_chunks)
        enc_offs = ids_col.offsets.to_numpy(zero_copy_only=False).astype(np.int32, copy=False)
        enc_ids = ids_col.values.to_numpy(zero_copy_only=False).astype(np.int32, copy=False)
    elif len(encode_col) > 0:
        texts = encode_col.to_pylist()
        encoded_ids = tokenizer(texts, add_special_tokens=False, truncation=False, padding=False)["input_ids"]
        all_ids: list[int] = []
        enc_offs = np.empty(len(texts) + 1, dtype=np.int32)
        enc_offs[0] = 0
        for i, row_ids in enumerate(encoded_ids):
            all_ids.extend(row_ids)
            if len(all_ids) > _MAX_CHUNK_TOKENS:
                raise OverflowError("Encoded chat slice exceeded int32 Arrow list offsets.")
            enc_offs[i + 1] = len(all_ids)
        enc_ids = np.asarray(all_ids, dtype=np.int32)
    else:
        enc_ids = np.empty(0, dtype=np.int32)
        enc_offs = np.zeros(1, dtype=np.int32)

    if all_non_empty:
        return [enc_ids], [enc_offs], row_flags

    # Expand encoded offsets back to full row count so empty rendered strings keep rlen == 0 (for BOS-only rows).
    full_lens = np.zeros(n_rows, dtype=np.int32)
    full_lens[non_empty_mask] = enc_offs[1:] - enc_offs[:-1]
    full_offs = np.empty(n_rows + 1, dtype=np.int32)
    full_offs[0] = 0
    np.cumsum(full_lens, out=full_offs[1:])
    return [enc_ids], [full_offs], row_flags


def _resolve_row_closers_chunks(
    chunk_ids: list[np.ndarray],
    chunk_offs: list[np.ndarray],
    row_flags: np.ndarray,
    tokenizer: PreTrainedTokenizer,
    eos_token_ids: frozenset[int],
    *,
    bos_id: int,
) -> np.ndarray | None:
    """Per-row closer token IDs across encoded chunks without concatenating values."""
    if not chunk_ids or tokenizer.eos_token_id is None or len(row_flags) == 0:
        return None
    if len(chunk_ids) == 1:
        return _resolve_row_closers(chunk_ids[0], chunk_offs[0], row_flags, tokenizer, eos_token_ids, bos_id=bos_id)
    row_closers: np.ndarray | None = None
    row_base = 0
    for c_ids, c_offs in zip(chunk_ids, chunk_offs, strict=True):
        c_rows = len(c_offs) - 1
        c_closers = _resolve_row_closers(
            c_ids, c_offs, row_flags[row_base : row_base + c_rows], tokenizer, eos_token_ids, bos_id=bos_id
        )
        if c_closers is not None:
            if row_closers is None:
                row_closers = np.full(len(row_flags), -1, dtype=np.int32)
            row_closers[row_base : row_base + c_rows] = c_closers
        row_base += c_rows
    return row_closers


def _resolve_row_closers(
    ids: np.ndarray,
    offs: np.ndarray,
    row_flags: np.ndarray,
    tokenizer: PreTrainedTokenizer,
    eos_token_ids: frozenset[int],
    *,
    bos_id: int,
) -> np.ndarray | None:
    """Per-row closer token IDs (or ``None`` when no row needs one), bit-exact with ``close_final_assistant_turn``."""
    if tokenizer.eos_token_id is None:
        return None
    n_rows = len(row_flags)
    if n_rows == 0:
        return None

    check_eos = eos_token_ids or frozenset({int(tokenizer.eos_token_id)})
    eos_arr = np.asarray(sorted(check_eos), dtype=np.int32)
    lens = offs[1:] - offs[:-1]
    cand_mask = (row_flags & _FLAG_LAST_ASSISTANT) != 0
    if bos_id < 0:
        cand_mask &= lens > 0
    if not np.any(cand_mask):
        return None

    # Fast vectorized check for the 99.9% case: ends with EOS or `<EOS><single whitespace token>`.
    unresolved = cand_mask.copy()
    non_empty_cand = cand_mask & (lens > 0)
    if np.any(non_empty_cand):
        ne_idx = np.flatnonzero(non_empty_cand)
        last_tok = ids[offs[ne_idx + 1] - 1]
        term1 = np.isin(last_tok, eos_arr)
        unresolved[ne_idx[term1]] = False

        rem_idx = ne_idx[~term1]
        if len(rem_idx) > 0:
            ws_cache: dict[int, bool] = {}
            rem_last = last_tok[~term1]
            ws_ids = []
            for tid in np.unique(rem_last).tolist():
                is_ws = not tokenizer.decode([tid]).strip()
                ws_cache[tid] = is_ws
                if is_ws:
                    ws_ids.append(tid)
            if ws_ids:
                ws_arr = np.asarray(ws_ids, dtype=np.int32)
                is_ws_last = np.isin(rem_last, ws_arr)
                has_prev = is_ws_last & (lens[rem_idx] >= 2)
                if np.any(has_prev):
                    hp_idx = rem_idx[has_prev]
                    prev_tok = ids[offs[hp_idx + 1] - 2]
                    term2 = np.isin(prev_tok, eos_arr)
                    unresolved[hp_idx[term2]] = False
        else:
            ws_cache = {}
    else:
        ws_cache = {}

    rem_rows = np.flatnonzero(unresolved)
    if len(rem_rows) == 0:
        return None

    # Exact backward walk for the tiny residual (open turns or >= 2 trailing whitespace tokens).
    closer_cache: dict[tuple[bool, bool], int] = {}
    row_closers: np.ndarray | None = None
    for r in rem_rows.tolist():
        s0 = int(offs[r])
        s1 = int(offs[r + 1])
        terminated = False
        for pos in range(s1 - 1, s0 - 1, -1):
            tid = int(ids[pos])
            if tid in check_eos:
                terminated = True
                break
            is_ws = ws_cache.get(tid)
            if is_ws is None:
                is_ws = not tokenizer.decode([tid]).strip()
                ws_cache[tid] = is_ws
            if not is_ws:
                break
        else:
            if bos_id >= 0 and bos_id in check_eos:
                terminated = True
        if terminated:
            continue
        calls_tool = bool(row_flags[r] & _FLAG_LAST_TOOL_CALL)
        with_tools = bool(row_flags[r] & _FLAG_WITH_TOOLS)
        key = (calls_tool, with_tools)
        closer = closer_cache.get(key)
        if closer is None:
            msg = {"role": "assistant", "tool_calls": [{}] if calls_tool else None}
            closer = int(resolve_final_turn_closer(tokenizer, msg, eos_token_ids, with_tools=with_tools))
            closer_cache[key] = closer
        if row_closers is None:
            row_closers = np.full(n_rows, -1, dtype=np.int32)
        row_closers[r] = closer

    return row_closers


def _build_python_chat_labels(
    final_ids: np.ndarray,
    final_offs: np.ndarray,
    *,
    tokenizer: PreTrainedTokenizer,
    assistant_template: str,
    response_token_ids: list[int],
    eos_token_ids: frozenset[int],
    span_bounds: SpanBounds | None,
    span_policy: dict[str, bool],
) -> np.ndarray:
    """Fallback completion-only label builder when the native C99 shared library is unavailable."""
    out = np.empty(len(final_ids), dtype=np.int32)
    for row_idx in range(len(final_offs) - 1):
        s0, s1 = int(final_offs[row_idx]), int(final_offs[row_idx + 1])
        seq = final_ids[s0:s1].tolist()
        spans = resolve_spans_or_warn(
            seq,
            response_token_ids,
            eos_token_ids,
            train_on_last_assistant_only=False,
            span_policy=span_policy,
            response_prompt_template=assistant_template,
            tokenizer=tokenizer,
            row_label="example 0",
            span_bounds=span_bounds,
        )
        out[s0:s1] = build_span_labels(seq, seq, spans)
    return out


def supports_fast_chat_tokenizer(
    tokenizer: PreTrainedTokenizer,
    *,
    base_cols: tuple[str, ...],
    train_on_completions_only: bool = False,
    span_policy: dict[str, bool] | None = None,
) -> bool:
    """Whether ``tokenizer`` can use the native COW-fork + C99 chat pipeline bit-identically."""
    if base_cols != ("input_ids", "attention_mask"):
        return False
    if type(tokenizer) is GigatokenTokenizerProxy:
        return False
    if tokenizer.eos_token_id is None:
        return False
    specials = probe_tokenizer_specials(tokenizer)
    if specials.trailing_special_ids:
        return False
    if train_on_completions_only and not (span_policy or {}).get("bound_by_next_start", False):
        return False
    return find_fast_backend_tokenizer(tokenizer) is not None


def supports_fast_chat_tokenization(
    tokenizer: PreTrainedTokenizer,
    config: PreprocessingConfig,
    *,
    base_cols: tuple[str, ...],
    span_policy: dict[str, bool],
) -> bool:
    """Whether ``tokenize_dataset`` can use the native COW-fork + C99 chat pipeline bit-identically."""
    if config.mode != "chat" or config.is_vlm or config.tokenizer_backend != "hf":
        return False
    return supports_fast_chat_tokenizer(
        tokenizer,
        base_cols=base_cols,
        train_on_completions_only=config.train_on_completions_only,
        span_policy=span_policy,
    )


def _try_fused_muse_chat_encode(
    dataset: Dataset,
    tokenizer: PreTrainedTokenizer,
    backend: Any,
    render_kwargs: dict[str, Any],
    encoder_box: list[NativeBpeEncoder | None],
    encoder_built: list[bool],
    cached_probe: dict[str, Any],
    *,
    strip_bos_token: str | None,
    max_length: int,
    num_proc: int,
) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray] | None:
    """Single-pass fused C99 Arrow Meta Muse chat render + BPE encode (zero intermediate UTF-8 allocation and early
    truncation stop past ``max_length``), or ``None`` to fall back to the two-pass render + encode path."""
    if (
        len(dataset) == 0
        or backend is None
        or render_kwargs.get("tools_field") is not None
        or render_kwargs.get("reasoning_effort_field") is not None
        or run_jinja_render_subprocesses is not _DEFAULT_RUN_JINJA_RENDER_SUBPROCESSES
        or not has_fast_template_renderer(getattr(tokenizer, "chat_template", None))
    ):
        return None
    conv_field = render_kwargs["conversation_field"]
    keep_cols = [conv_field] if conv_field in dataset.column_names else []
    if not keep_cols:
        return None
    slim_ds = dataset.select_columns(keep_cols) if len(dataset.column_names) > 1 else dataset
    slim_table = extract_slim_arrow_table(slim_ds)
    if slim_table is None:
        return None

    static_kwargs = chat_template_kwargs({}, render_kwargs.get("interleaved_thinking", False), None, None)
    if "use_batched" in cached_probe:
        use_batched = bool(cached_probe["use_batched"])
        first_prepped = cached_probe["first_prepped"]
        first_batched_render = cached_probe["first_batched_render"]
    else:
        first_conv = resolve_json_value(slim_ds[0][conv_field])
        reject_image_content(first_conv, f"conversation_field '{conv_field}'")
        first_folded = fold_system_into_conversation(
            first_conv, render_kwargs.get("system_prompt"), render_kwargs.get("model_supports_system_role", True)
        )
        first_prepped = resolve_template_conversation(tokenizer, first_folded, with_tools=False)
        first_batched_render = _probe_batched_apply_chat_template(tokenizer, first_prepped, static_kwargs)
        use_batched = first_batched_render is not None
        cached_probe["use_batched"] = use_batched
        cached_probe["first_prepped"] = first_prepped
        cached_probe["first_batched_render"] = first_batched_render

    if not (use_batched and first_prepped is not None and first_batched_render is not None):
        return None

    if "jinja_spec" in cached_probe:
        fast_spec = cached_probe["jinja_spec"]
    else:
        fast_spec = extract_jinja_render_spec(
            tokenizer,
            sample_conversations=[first_prepped],
            expected_renders=[first_batched_render],
            static_kwargs=static_kwargs,
        )
        cached_probe["jinja_spec"] = fast_spec
    if fast_spec is None:
        return None

    template_str, special_tokens = fast_spec
    native_params = resolve_muse_fast_template_params(
        template_str,
        special_tokens,
        static_kwargs,
        system_prompt=render_kwargs.get("system_prompt"),
        supports_system=render_kwargs.get("model_supports_system_role", True),
        strip_bos_token=strip_bos_token,
        add_generation_prompt=False,
    )
    if native_params is None:
        return None

    if not encoder_built[0]:
        tok_json_path = find_tokenizer_json_path(tokenizer)
        with ThreadPoolExecutor(max_workers=1) as warm_pool:
            chat_lib_fut = warm_pool.submit(warm_native_chat_pack)
            try:
                encoder_box[0] = build_native_bpe_encoder(backend, tokenizer_file=tok_json_path, num_threads=num_proc)
                encoder_built[0] = True
            finally:
                with contextlib.suppress(Exception):
                    chat_lib_fut.result()

    encoder = encoder_box[0]
    if encoder is None:
        return None

    with unpadded_untruncated(backend):
        return render_and_encode_muse_chat_table_native(
            slim_table,
            conv_field,
            native_params,
            encoder,
            backend,
            max_length=max_length,
            num_threads=num_proc,
        )


def tokenize_chat_split_to_table(
    dataset: Dataset,
    tokenizer: PreTrainedTokenizer,
    *,
    max_length: int,
    eos_token_ids: frozenset[int],
    render_kwargs: dict[str, Any],
    num_proc: int,
    include_attention_mask: bool = True,
    train_on_completions_only: bool = False,
    assistant_message_template: str | None = None,
    response_token_ids: list[int] | None = None,
    span_bounds: SpanBounds | None = None,
    span_policy: dict[str, bool] | None = None,
    pack_strategy: str | None = None,
    kept_rows_out: list[int] | None = None,
) -> pa.Table:
    """Render, C99-encode, length-filter, and optionally label or BFD-pack one chat split into a ``pa.Table``."""
    direct_bfd = pack_strategy in ("bfd", "bfd_split") and not include_attention_mask and not train_on_completions_only
    empty_cols: list[pa.Array] = [pa.array([], type=_IDS_TYPE)]
    empty_names = ["input_ids"]
    if direct_bfd:
        empty_cols.append(pa.array([], type=_IDS_TYPE))
        empty_names.append("seq_lengths")
    elif include_attention_mask:
        empty_cols.append(pa.array([], type=_MASK_TYPE))
        empty_names.append("attention_mask")
    if train_on_completions_only:
        empty_cols.append(pa.array([], type=_IDS_TYPE))
        empty_names.append("labels")

    total = len(dataset)
    if total == 0:
        if kept_rows_out is not None:
            kept_rows_out.append(0)
        return pa.Table.from_arrays(empty_cols, names=empty_names)

    specials = probe_tokenizer_specials(tokenizer)
    bos_id = int(tokenizer.bos_token_id) if specials.adds_leading_bos and tokenizer.bos_token_id is not None else -1
    strip_bos = tokenizer.bos_token if specials.adds_leading_bos else None
    backend = find_fast_backend_tokenizer(tokenizer)
    eff_policy = span_policy or {}

    def _tokenize_slice(
        sub_ds: Dataset,
        encoder_box: list[NativeBpeEncoder | None],
        encoder_built: list[bool],
        render_probe: dict[str, Any],
        *,
        use_direct_bfd: bool = False,
    ) -> pa.Table | None:
        fused_out = _try_fused_muse_chat_encode(
            sub_ds,
            tokenizer,
            backend,
            render_kwargs,
            encoder_box,
            encoder_built,
            render_probe,
            strip_bos_token=strip_bos,
            max_length=max_length,
            num_proc=num_proc,
        )
        if fused_out is not None:
            chunk_ids, chunk_offs, aligned_flags = fused_out
        else:
            can_overlap_encoder = (
                not encoder_built[0]
                and backend is not None
                and len(sub_ds) >= _MIN_OVERLAP_ENCODER_ROWS
                and render_kwargs.get("tools_field") is None
                and render_kwargs.get("reasoning_effort_field") is None
                and run_jinja_render_subprocesses is _DEFAULT_RUN_JINJA_RENDER_SUBPROCESSES
                and has_fast_template_renderer(getattr(tokenizer, "chat_template", None))
            )
            tok_json_path = find_tokenizer_json_path(tokenizer) if can_overlap_encoder else None
            if can_overlap_encoder and tok_json_path is not None:
                # Overlap C99 BPE compile + vocab parse with pure-Python fast chat rendering (zero COW fork).
                with ThreadPoolExecutor(max_workers=1) as enc_pool:
                    enc_future = enc_pool.submit(
                        build_native_bpe_encoder,
                        backend,
                        tokenizer_file=tok_json_path,
                        num_threads=num_proc,
                    )
                    render_ok = False
                    try:
                        rendered_col, row_flags = _render_all_rows(
                            sub_ds,
                            tokenizer,
                            render_kwargs,
                            strip_bos_token=strip_bos,
                            num_proc=num_proc,
                            cached_probe=render_probe,
                        )
                        render_ok = True
                    finally:
                        if render_ok:
                            encoder_box[0] = enc_future.result()
                            encoder_built[0] = True
                        else:
                            with contextlib.suppress(Exception):
                                encoder_box[0] = enc_future.result()
                            encoder_built[0] = True
            else:
                rendered_col, row_flags = _render_all_rows(
                    sub_ds,
                    tokenizer,
                    render_kwargs,
                    strip_bos_token=strip_bos,
                    num_proc=num_proc,
                    cached_probe=render_probe,
                )
                # Build the native encoder lazily after the first fork-render pool joins so the parent stays
                # single-threaded during fork.
                if not encoder_built[0]:
                    encoder_box[0] = build_native_bpe_encoder(
                        backend,
                        tokenizer_file=find_tokenizer_json_path(tokenizer),
                        num_threads=num_proc,
                    )
                    encoder_built[0] = True
            chunk_ids, chunk_offs, aligned_flags = _encode_rendered_column(
                rendered_col,
                row_flags,
                tokenizer,
                backend,
                encoder_box[0],
                bos_id=bos_id,
                num_proc=num_proc,
            )
        if not chunk_ids:
            return None
        row_closers = _resolve_row_closers_chunks(
            chunk_ids,
            chunk_offs,
            aligned_flags,
            tokenizer,
            eos_token_ids,
            bos_id=bos_id,
        )

        if use_direct_bfd:
            packed_direct = pack_bfd_chat_chunks(
                chunk_ids,
                chunk_offs,
                bos_id=bos_id,
                row_closer_id=row_closers,
                max_length=max_length,
                seq_length=max_length,
                split_overflow=(pack_strategy == "bfd_split"),
                pack_batch_rows=PACK_BATCH_ROWS,
                num_threads=num_proc,
            )
            if packed_direct is not None:
                packed_tbl, kept_n = packed_direct
                if kept_rows_out is not None:
                    kept_rows_out.append(kept_n)
                return packed_tbl if packed_tbl.num_rows > 0 else None

        # Skip finalize copy when a single contiguous chunk needs no BOS/closers and every row is in (0, max_length].
        single_chunk_lens = (
            chunk_offs[0][1:] - chunk_offs[0][:-1]
            if (len(chunk_ids) == 1 and len(chunk_offs[0]) > 1)
            else np.empty(0, dtype=np.int32)
        )
        if (
            len(chunk_ids) == 1
            and bos_id < 0
            and row_closers is None
            and len(single_chunk_lens) > 0
            and int(chunk_offs[0][0]) == 0
            and int(single_chunk_lens.min()) > 0
            and int(single_chunk_lens.max()) <= max_length
        ):
            final_ids, final_offs = chunk_ids[0], chunk_offs[0]
        else:
            finalized = (
                finalize_chat_ids_array(
                    chunk_ids[0],
                    chunk_offs[0],
                    bos_id=bos_id,
                    row_closer_id=row_closers,
                    max_length=max_length,
                    num_threads=num_proc,
                )
                if len(chunk_ids) == 1
                else finalize_chat_ids_chunks(
                    chunk_ids,
                    chunk_offs,
                    bos_id=bos_id,
                    row_closer_id=row_closers,
                    max_length=max_length,
                    num_threads=num_proc,
                )
            )
            if finalized is None:
                kept_ids: list[np.ndarray] = []
                kept_lens: list[int] = []
                g_row = 0
                for c_ids, c_offs in zip(chunk_ids, chunk_offs, strict=True):
                    for i in range(len(c_offs) - 1):
                        parts: list[np.ndarray] = []
                        if bos_id >= 0:
                            parts.append(np.array([bos_id], dtype=np.int32))
                        s0, s1 = int(c_offs[i]), int(c_offs[i + 1])
                        if s1 > s0:
                            parts.append(c_ids[s0:s1])
                        if row_closers is not None and row_closers[g_row] >= 0:
                            parts.append(np.array([int(row_closers[g_row])], dtype=np.int32))
                        g_row += 1
                        flen = sum(len(p) for p in parts)
                        if 0 < flen <= max_length:
                            kept_ids.append(np.concatenate(parts) if len(parts) > 1 else parts[0])
                            kept_lens.append(flen)
                if kept_ids:
                    final_ids = np.concatenate(kept_ids)
                    final_offs = np.empty(len(kept_lens) + 1, dtype=np.int32)
                    final_offs[0] = 0
                    np.cumsum(kept_lens, out=final_offs[1:])
                else:
                    final_ids = np.empty(0, dtype=np.int32)
                    final_offs = np.zeros(1, dtype=np.int32)
            else:
                final_ids, final_offs = finalized

        kept_rows = len(final_offs) - 1
        if kept_rows == 0:
            return None

        offs_pa = pa.array(final_offs, type=pa.int32())
        ids_pa = pa.ListArray.from_arrays(offs_pa, pa.array(final_ids, type=pa.int32()))
        columns: list[pa.Array] = [ids_pa]
        col_names = ["input_ids"]
        if include_attention_mask:
            columns.append(pa.ListArray.from_arrays(offs_pa, get_shared_ones_array(len(final_ids))))
            col_names.append("attention_mask")

        if train_on_completions_only:
            assert response_token_ids is not None
            sb = span_bounds or SpanBounds()
            inj = sb.injected_block
            built_labels = build_chat_labels_array(
                final_ids,
                final_offs,
                response_token_ids=response_token_ids,
                eos_token_ids=eos_token_ids,
                include_marker=bool(eff_policy.get("include_marker", True)),
                bound_by_next_start=bool(eff_policy.get("bound_by_next_start", True)),
                eos_fallback_to_end=bool(eff_policy.get("eos_fallback_to_end", False)),
                turn_opener=sb.turn_opener,
                inj_opener=inj.opener if inj is not None else None,
                inj_head=inj.head if inj is not None else None,
                inj_closer=inj.closer if inj is not None else None,
                segment_closer=sb.segment_closer,
                ignore_index=LABEL_IGNORE_INDEX,
                num_threads=num_proc,
            )
            if built_labels is None:
                labels_np = _build_python_chat_labels(
                    final_ids,
                    final_offs,
                    tokenizer=tokenizer,
                    assistant_template=assistant_message_template or "",
                    response_token_ids=response_token_ids,
                    eos_token_ids=eos_token_ids,
                    span_bounds=span_bounds,
                    span_policy=eff_policy,
                )
            else:
                labels_np, miss_np = built_labels
                for miss_idx in np.flatnonzero(miss_np).tolist():
                    s0, s1 = int(final_offs[miss_idx]), int(final_offs[miss_idx + 1])
                    warn_completion_span_miss(
                        final_ids[s0:s1].tolist(),
                        assistant_message_template or "",
                        tokenizer,
                        matched_marker=(int(miss_np[miss_idx]) == 2),
                        row_label="example 0",
                    )
            columns.append(pa.ListArray.from_arrays(offs_pa, pa.array(labels_np, type=pa.int32())))
            col_names.append("labels")

        return pa.Table.from_arrays(columns, names=col_names)

    # Bound per-slice tokens strictly under INT32_MAX so Arrow int32 ListArray offsets can never overflow.
    # When the entire un-indexed table fits below 1 GiB (e.g. 207k UltraChat ~700 MB -> ~200M tokens), run in
    # 1 slice even at max_length=32768 so BpeWorkerCache stays warm; on larger or skewed corpora keep strict
    # per-slice worst-case max_length bounds.
    max_safe_rows = max(1, ((1 << 31) - 1) // max(1, max_length))
    backing_table = (
        getattr(getattr(dataset, "_data", None), "table", None) if getattr(dataset, "_indices", None) is None else None
    )
    raw_bytes = int(backing_table.nbytes) if isinstance(backing_table, pa.Table) else 0
    if raw_bytes > 0 and total > 0 and (raw_bytes + total * 512) < (1 << 30):
        chunk_rows = total
    else:
        chunk_rows = min(max_safe_rows, max(1024, min(50_000, (1 << 28) // max(1, max_length))))
    tables: list[pa.Table] = []
    encoder_box: list[NativeBpeEncoder | None] = [None]
    encoder_built = [False]
    render_probe: dict[str, Any] = {}
    try:
        if total <= chunk_rows:
            tbl = _tokenize_slice(dataset, encoder_box, encoder_built, render_probe, use_direct_bfd=direct_bfd)
            if tbl is not None:
                tables.append(tbl)
        else:
            for start in range(0, total, chunk_rows):
                end = min(total, start + chunk_rows)
                tbl = _tokenize_slice(
                    dataset.select(range(start, end), keep_in_memory=True), encoder_box, encoder_built, render_probe
                )
                if tbl is not None:
                    tables.append(tbl)
    finally:
        if encoder_box[0] is not None:
            encoder_box[0].close()

    if not tables:
        if direct_bfd and kept_rows_out is not None and not kept_rows_out:
            kept_rows_out.append(0)
        return pa.Table.from_arrays(empty_cols, names=empty_names)
    return tables[0] if len(tables) == 1 else pa.concat_tables(tables)


def tokenize_chat_dataset_fast(
    dataset: Dataset,
    tokenizer: PreTrainedTokenizer,
    config: PreprocessingConfig,
    split_name: str,
    *,
    eos_token_ids: frozenset[int],
    render_kwargs: dict[str, Any],
    out_features: Features,
    response_token_ids: list[int] | None,
    span_bounds: SpanBounds | None,
    span_policy: dict[str, bool],
) -> Dataset:
    """Fast native chat tokenization: COW-fork Jinja render, C99 BPE encode, length filter, and C99 labels."""
    num_proc = resolve_map_num_proc(config.num_proc)
    specials = probe_tokenizer_specials(tokenizer)
    bos_id = int(tokenizer.bos_token_id) if specials.adds_leading_bos and tokenizer.bos_token_id is not None else -1
    strip_bos = tokenizer.bos_token if specials.adds_leading_bos else None

    def execute() -> Dataset:
        table = tokenize_chat_split_to_table(
            dataset,
            tokenizer,
            max_length=config.max_length,
            eos_token_ids=eos_token_ids,
            render_kwargs=render_kwargs,
            num_proc=num_proc,
            train_on_completions_only=config.train_on_completions_only,
            assistant_message_template=config.assistant_message_template,
            response_token_ids=response_token_ids,
            span_bounds=span_bounds,
            span_policy=span_policy,
        )
        kept_rows = table.num_rows
        if kept_rows == 0:
            return Dataset(InMemoryTable(table), info=DatasetInfo(features=out_features))
        fp_key = (
            f"chat|{dataset._fingerprint}|{config.model_name_or_path}|{config.max_length}|"
            f"{getattr(tokenizer, 'chat_template', None)}|{bos_id}|{strip_bos}|"
            f"{getattr(tokenizer, 'eos_token_id', None)}|{sorted(eos_token_ids)}|"
            f"{config.train_on_completions_only}|{config.assistant_message_template}|"
            f"{span_bounds}|{span_policy}|{render_kwargs}|{kept_rows}"
        )
        fingerprint = hashlib.md5(fp_key.encode()).hexdigest()[:16]
        return Dataset(InMemoryTable(table), info=DatasetInfo(features=out_features), fingerprint=fingerprint)

    return run_load_rank_first(execute, f"tokenizing {split_name}")
