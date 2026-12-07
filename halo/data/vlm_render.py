"""VLM render primitives: the chat render, the processor call, the over-length refusal, image decoding and storage,
and the placeholder token ids, shared by every VLM path so a runtime batch and an offline bake tokenize alike."""

import base64
import contextlib
import dataclasses
import io
import json
import threading
import weakref
from collections.abc import Iterator, Mapping
from typing import Any, NamedTuple, get_type_hints

import numpy as np
import torch
from datasets import Dataset, Features, Sequence, Value
from datasets import Image as ImageFeature
from datasets.utils.file_utils import is_local_path, xopen
from PIL import ExifTags, Image
from transformers import BatchFeature, PreTrainedTokenizerBase

from halo.data.chat_render import (
    has_open_final_assistant_turn,
    render_chat_template,
    resolve_final_turn_closer,
    supports_string_content,
)
from halo.data.conversation import (
    IMAGE_PART_PAYLOAD_KEY,
    IMAGE_PART_SOURCE_KEYS,
    IMAGE_PART_TYPE,
    fold_system_into_conversation,
    reject_unsupported_media_parts,
)
from halo.data.pipeline.map_cache_key import CACHE_KEY_ATTR, stamp_cache_key
from halo.data.turn_markers import ends_with_terminator

# The per-image patch grid a processor emits beside ``pixel_values``: Qwen's (temporal, height, width), Nemotron's
# (height, width).
VLM_GRID_COLUMNS = ("image_grid_thw", "image_grid_hw")
# A preprocessed VLM dataset's schema, pinned on the bake (an all-None batch infers null columns).
VLM_OUTPUT_FEATURES = Features(
    {
        "input_ids": Sequence(Value("int64")),
        "attention_mask": Sequence(Value("int64")),
        "labels": Sequence(Value("int64")),
        "pixel_values": Value("binary"),
        "pixel_values_shape": Sequence(Value("int64")),
        **dict.fromkeys(VLM_GRID_COLUMNS, Sequence(Sequence(Value("int64")))),
    }
)

# Per-token processor tensors (M-RoPE): padded and swapped with ``input_ids``, never row-major concatenated.
SEQUENCE_ALIGNED_VISION_KEYS = frozenset({"mm_token_type_ids", "token_type_ids"})
# The history message key holding, as JSON text, every key the message carries beside its role and content (tool calls,
# reasoning, a tool reply's call id and name): the mapped schema pins one struct for every message, which would drop a
# key it does not name, and JSON text keeps a call's arguments exact.
MESSAGE_FIELDS_KEY = "fields_json"
# An image column's read with no mode: the file's own mode, turned by its orientation tag. The VLM row schemas store
# their images under such a column, so a map reading through it sees what collation reads back.
_IMAGE_FEATURE = ImageFeature()
# The turn the image column's read gives each orientation value, as Pillow's ``ImageOps.exif_transpose`` maps them.
_ORIENTATION_TRANSPOSES = {
    2: Image.Transpose.FLIP_LEFT_RIGHT,
    3: Image.Transpose.ROTATE_180,
    4: Image.Transpose.FLIP_TOP_BOTTOM,
    5: Image.Transpose.TRANSPOSE,
    6: Image.Transpose.ROTATE_270,
    7: Image.Transpose.TRANSVERSE,
    8: Image.Transpose.ROTATE_90,
}


class ConversationImage(NamedTuple):
    """An image a conversation carries: its pixels, and the ``Image`` column value of the encoded file they decode from,
    ``None`` where they came decoded, were converted or were read past metadata the column's read fails on."""

    pixels: Image.Image
    source: dict[str, Any] | None


_safe_eos_suffix_cache: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
_trailing_ws_cache: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
_image_processor_locks: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
_image_processor_locks_guard = threading.Lock()


def vlm_row_template_kwargs(row: dict[str, Any]) -> dict[str, Any]:
    """The template variables a mapped VLM row carries, each only when it has one."""
    template_kwargs = {}
    tools = json.loads(row["tools_json"]) if row.get("tools_json") else None
    # ``is None``, not truthiness: a row declaring ``tools: []`` renders under ``tools is defined``.
    if tools is not None:
        template_kwargs["tools"] = tools
    if row.get("reasoning_effort") is not None:
        template_kwargs["reasoning_effort"] = row["reasoning_effort"]
    return template_kwargs


def decode_message_fields(message: dict[str, Any]) -> dict[str, Any]:
    """The message with the keys :func:`_encode_message_fields` folded restored; a mapped row's null slot drops."""
    fields = message.get(MESSAGE_FIELDS_KEY)
    restored = {key: value for key, value in message.items() if key != MESSAGE_FIELDS_KEY}
    return {**restored, **json.loads(fields)} if fields else restored


def _as_text_part(message: dict[str, Any]) -> dict[str, Any]:
    """The message with a non-empty string content as one text part. An empty or absent one stays, as a template
    testing the content would read an empty part as content."""
    content = message.get("content")
    return (
        {**message, "content": [{"type": "text", "text": content}]}
        if isinstance(content, str) and content
        else message
    )


def render_vlm_text(processor, history: list[dict[str, Any]], **template_kwargs) -> str:
    """Every VLM path renders here, so an artifact, a runtime batch and a preference pair tokenize alike: each message
    whole again, its content as the row holds it, a string as a text part only under a template that writes no string
    (:func:`~halo.data.chat_render.supports_string_content`), and its tool calls' arguments as the processor's
    template takes them (:func:`render_chat_template`)."""
    messages = [decode_message_fields(message) for message in history]
    if not supports_string_content(processor):
        messages = [_as_text_part(message) for message in messages]
    return render_chat_template(processor, messages, **template_kwargs)


def _weak_cache_bucket(cache: weakref.WeakKeyDictionary, owner: Any) -> dict | None:
    try:
        bucket = cache.get(owner)
        if bucket is None:
            bucket = {}
            cache[owner] = bucket
        return bucket
    except TypeError:
        return None


def _safe_eos_suffixes(tokenizer: Any, effective_eos: frozenset[int]) -> tuple[str, ...]:
    """Non-overlapping added-special EOS strings that split text cleanly without merging with preceding text."""
    if not isinstance(tokenizer, PreTrainedTokenizerBase) or not getattr(tokenizer, "is_fast", False):
        return ()
    decoder = getattr(tokenizer, "added_tokens_decoder", None)
    if not isinstance(decoder, Mapping) or not decoder:
        return ()
    split_special = bool(getattr(tokenizer, "split_special_tokens", False))
    per_tok = _weak_cache_bucket(_safe_eos_suffix_cache, tokenizer)
    cache_key = (len(decoder), split_special, effective_eos)
    if per_tok is not None and cache_key in per_tok:
        return per_tok[cache_key]

    all_contents = [tok.content for tok in decoder.values() if getattr(tok, "content", "")]
    safe: list[str] = []
    for tid in effective_eos:
        tok = decoder.get(tid)
        if tok is None:
            continue
        content = getattr(tok, "content", "")
        if (
            not content
            or content[0].isspace()
            or content[-1].isspace()
            or tok.lstrip
            or tok.rstrip
            or tok.single_word
            or tok.normalized
        ):
            continue
        if any(
            other != content and (content in other or any(other.endswith(content[:k]) for k in range(1, len(content))))
            for other in all_contents
        ):
            continue
        try:
            if tokenizer(content, add_special_tokens=False)["input_ids"] == [tid]:
                safe.append(content)
        except Exception:
            continue
    result = tuple(safe)
    if per_tok is not None:
        per_tok[cache_key] = result
    return result


def _suffix_stays_terminated(tokenizer: Any, suffix: str, trailing: str, effective_eos: frozenset[int]) -> bool:
    """Whether ``suffix + trailing`` keeps ``suffix`` as the final non-whitespace terminator."""
    per_tok = _weak_cache_bucket(_trailing_ws_cache, tokenizer)
    key = (suffix, trailing, effective_eos) if len(trailing) <= 16 else None
    if per_tok is not None and key is not None and key in per_tok:
        return per_tok[key]
    tail_ids = tokenizer(suffix + trailing, add_special_tokens=False)["input_ids"]
    ok = ends_with_terminator(tail_ids, tokenizer, effective_eos)
    if per_tok is not None and key is not None and len(per_tok) < 128:
        per_tok[key] = ok
    return ok


def render_vlm_training_text(
    processor, tokenizer, history: list[dict[str, Any]], eos_token_ids: frozenset[int], **template_kwargs
) -> str:
    """A training row's render, its closing token (:func:`~halo.data.chat_render.resolve_final_turn_closer`, probed on
    the processor's template) appended where the row ends on an assistant turn the template leaves open
    (:func:`~halo.data.chat_render.has_open_final_assistant_turn`). The text takes it, not the ids: a processor
    tokenizes and pads in one call, so only there does the token reach every per-token column it builds."""
    text = render_vlm_text(processor, history, **template_kwargs)
    if not text or not history or history[-1].get("role") != "assistant":
        return text
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is None:
        return text
    effective_eos = frozenset(eos_token_ids) if eos_token_ids else frozenset({eos_id})
    stripped = text.rstrip()
    if stripped:
        trailing = text[len(stripped) :]
        for suffix in _safe_eos_suffixes(tokenizer, effective_eos):
            if stripped.endswith(suffix):
                if not trailing or _suffix_stays_terminated(tokenizer, suffix, trailing, effective_eos):
                    return text
                break
    # The verdict the processor's ids would give: expanding a placeholder changes no token after it.
    input_ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if has_open_final_assistant_turn(input_ids, history, tokenizer, eos_token_ids):
        closer = resolve_final_turn_closer(
            tokenizer,
            decode_message_fields(history[-1]),
            eos_token_ids,
            with_tools=template_kwargs.get("tools") is not None,
            template_owner=processor,
        )
        text += tokenizer.convert_ids_to_tokens(closer)
    return text


def apply_image_pixel_bounds(processor, min_pixels: int | None, max_pixels: int | None) -> None:
    """On the loaded processor, so every collator and the exported processor config read one geometry. A smart-resize
    image processor keeps them as ``size``'s edges; anything else would ignore them in silence."""
    if min_pixels is None and max_pixels is None:
        return
    image_processor = getattr(processor, "image_processor", None)
    declared = get_type_hints(image_processor.valid_kwargs) if hasattr(image_processor, "valid_kwargs") else {}
    size = getattr(image_processor, "size", None)
    if not ({"min_pixels", "max_pixels"} <= declared.keys() and getattr(size, "longest_edge", None)):
        raise ValueError(
            f"min_pixels/max_pixels bound a smart-resize image processor's pixel count, and "
            f"{type(image_processor).__name__} resizes no such way, so it would ignore them. Drop them for this model."
        )
    image_processor.size = dataclasses.replace(
        size,
        shortest_edge=size.shortest_edge if min_pixels is None else min_pixels,
        longest_edge=size.longest_edge if max_pixels is None else max_pixels,
    )


class _ImageProcessorProxy:
    """Transparent callable proxy forwarding HF processor attribute lookups (e.g. ``merge_size``, ``patch_size``)."""

    def __init__(self, target: Any, call_fn: Any) -> None:
        self._target = target
        self._call_fn = call_fn

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._call_fn(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._target, name)


def _processor_lock(processor: Any) -> Any:
    try:
        with _image_processor_locks_guard:
            lock = _image_processor_locks.get(processor)
            if lock is None:
                lock = threading.Lock()
                _image_processor_locks[processor] = lock
            return lock
    except TypeError:
        return None


def _same_image_item(left: Any, right: Any) -> bool:
    if left is right:
        return True
    if isinstance(left, list) and isinstance(right, list) and len(left) == len(right):
        return all(x is y for x, y in zip(left, right, strict=True))
    return False


def _same_image_sequence(left: Any, right: Any) -> bool:
    return (
        isinstance(left, list)
        and isinstance(right, list)
        and len(left) == len(right)
        and all(_same_image_item(a, b) for a, b in zip(left, right, strict=True))
    )


def _snapshot_image_sequence(imgs: list[Any]) -> list[Any]:
    return [list(item) if isinstance(item, list) else item for item in imgs]


def _safe_equal(left: Any, right: Any) -> bool:
    try:
        return bool(left == right)
    except (TypeError, ValueError, RuntimeError):
        return False


def _clone_nested_list(val: list[Any]) -> list[Any]:
    return [_clone_nested_list(item) if isinstance(item, list) else item for item in val]


def _extract_images_call(args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[Any, bool, dict[str, Any]] | None:
    if args and "images" not in kwargs:
        return args[0], True, kwargs
    if not args and "images" in kwargs:
        rest = {k: v for k, v in kwargs.items() if k != "images"}
        return kwargs["images"], False, rest
    return None


def _double_image_features(result: Any) -> Any | None:
    if not isinstance(result, Mapping) or not result:
        return None
    doubled: dict[str, Any] = {}
    for key, val in result.items():
        if isinstance(val, torch.Tensor):
            if val.ndim < 1:
                return None
            doubled[key] = torch.cat((val, val), dim=0)
        elif isinstance(val, np.ndarray):
            if val.ndim < 1:
                return None
            doubled[key] = np.concatenate((val, val), axis=0)
        elif isinstance(val, list):
            doubled[key] = _clone_nested_list(val) + _clone_nested_list(val)
        else:
            return None
    return BatchFeature(doubled) if isinstance(result, BatchFeature) else doubled


def _clone_feature_container(snapshot: dict[str, Any], as_batch_feature: bool) -> Any:
    copied = {k: (_clone_nested_list(v) if isinstance(v, list) else v) for k, v in snapshot.items()}
    return BatchFeature(copied) if as_batch_feature else copied


@contextlib.contextmanager
def dedup_repeated_vlm_images(processor: Any) -> Iterator[None]:
    """Run ``processor.image_processor`` once when called on ``images + images`` and double outputs along dim 0."""
    proc_dict = getattr(processor, "__dict__", None)
    lock = _processor_lock(processor) if isinstance(proc_dict, dict) else None
    if lock is None or not isinstance(proc_dict, dict):
        yield
        return

    with lock:
        real_ip = proc_dict.get("image_processor")
        if not callable(real_ip):
            yield
            return

        def _dedup_ip(*args: Any, **kwargs: Any) -> Any:
            parsed = _extract_images_call(args, kwargs)
            if parsed is not None:
                imgs, positional, rest = parsed
                if isinstance(imgs, list) and len(imgs) >= 2 and len(imgs) % 2 == 0:
                    half = len(imgs) // 2
                    if all(_same_image_item(imgs[i], imgs[half + i]) for i in range(half)):
                        half_imgs = imgs[:half]
                        first = (
                            real_ip(half_imgs, *args[1:], **rest) if positional else real_ip(images=half_imgs, **rest)
                        )
                        doubled = _double_image_features(first)
                        if doubled is not None:
                            return doubled
            return real_ip(*args, **kwargs)

        processor.image_processor = _ImageProcessorProxy(real_ip, _dedup_ip)
        try:
            yield
        finally:
            processor.image_processor = real_ip


@contextlib.contextmanager
def reuse_vlm_image_features(processor: Any) -> Iterator[None]:
    """Replay the first ``processor.image_processor`` output on repeated calls with identical image objects."""
    proc_dict = getattr(processor, "__dict__", None)
    lock = _processor_lock(processor) if isinstance(proc_dict, dict) else None
    if lock is None or not isinstance(proc_dict, dict):
        yield
        return

    with lock:
        real_ip = proc_dict.get("image_processor")
        if not callable(real_ip):
            yield
            return

        captured: tuple[list[Any], tuple[Any, ...], dict[str, Any], dict[str, Any], bool] | None = None

        def _reuse_ip(*args: Any, **kwargs: Any) -> Any:
            nonlocal captured
            parsed = _extract_images_call(args, kwargs)
            if parsed is not None:
                imgs, positional, rest = parsed
                extra_args = args[1:] if positional else ()
                if captured is not None:
                    cap_imgs, cap_extra, cap_rest, snapshot, as_bf = captured
                    if (
                        _same_image_sequence(imgs, cap_imgs)
                        and _safe_equal(extra_args, cap_extra)
                        and _safe_equal(rest, cap_rest)
                    ):
                        return _clone_feature_container(snapshot, as_bf)
                out = real_ip(*args, **kwargs)
                if captured is None and isinstance(imgs, list) and isinstance(out, Mapping):
                    snapshot = {k: (_clone_nested_list(v) if isinstance(v, list) else v) for k, v in out.items()}
                    captured = (
                        _snapshot_image_sequence(imgs),
                        extra_args,
                        dict(rest),
                        snapshot,
                        isinstance(out, BatchFeature),
                    )
                return out
            return real_ip(*args, **kwargs)

        processor.image_processor = _ImageProcessorProxy(real_ip, _reuse_ip)
        try:
            yield
        finally:
            processor.image_processor = real_ip


def run_vlm_processor(processor, texts, row_images, **overrides):
    """``add_special_tokens=False``, as the render carries them. ``row_images`` holds one image list per text: Gemma
    3/4 read a flat list as one text's images and refuse a batch. A ``StopIteration`` (placeholder vs image count
    mismatch) re-raises as ``ValueError``, since one leaked from a collator ends the dataloader silently."""
    kwargs = {"text": texts, "return_tensors": "pt", "add_special_tokens": False, **overrides}
    if any(row_images):
        kwargs["images"] = [list(images) for images in row_images]
    try:
        return processor(**kwargs)
    except StopIteration as exc:
        raise ValueError(
            "Processor raised StopIteration — the text's image placeholder count does not match the provided images."
        ) from exc


def reject_over_length_vlm_batch(encoded, max_length: int | None, subject: str) -> None:
    """The only point that sees the length once image placeholders expand; ``None`` disables."""
    if max_length is None:
        return
    attention_mask = encoded.get("attention_mask")
    longest = int(attention_mask.sum(dim=-1).max()) if attention_mask is not None else encoded["input_ids"].shape[-1]
    if longest <= max_length:
        return
    raise ValueError(
        f"VLM {subject} contains a {longest}-token sequence, {longest - max_length} tokens over "
        f"max_length={max_length}, and image expansion happens at collation so a text-only pre-filter "
        f"could not see it. VLM sequences cannot be truncated at collation (cutting expanded image "
        f"placeholder tokens desyncs them from pixel_values and their grid), and a runtime batch cannot "
        f"drop rows without desyncing DP ranks. Raise max_length, pre-filter over-length rows (e.g. via "
        f"dataset preprocessing), or use smaller images."
    )


def _upright(image: Image.Image) -> Image.Image:
    """``image`` turned by the orientation Pillow reads from it, its metadata left unwritten; as read where Pillow
    cannot read one."""
    try:
        orientation = image.getexif().get(ExifTags.Base.Orientation)
    except Exception:  # metadata that does not parse holds no orientation to turn by
        return image
    transpose = _ORIENTATION_TRANSPOSES.get(orientation)
    return image if transpose is None else image.transpose(transpose)


def _decode_stored(source: dict[str, Any]) -> ConversationImage:
    """``source`` read as an image column reads it. That read fails on metadata Pillow cannot read, or cannot write back
    after turning the image, and would fail again at collation, so such a file's pixels are read as stored, turned by
    their orientation where Pillow reads one, and kept as pixels; pixels that do not decode, or a missing file, raise
    in that read too."""
    try:
        return ConversationImage(_IMAGE_FEATURE.decode_example(source), source)
    except Exception:  # Pillow's metadata errors take many types; the plain read below judges the pixels
        image = Image.open(io.BytesIO(source["bytes"]) if source["bytes"] is not None else source["path"])
        image.load()
        return ConversationImage(_upright(image), None)


def _decode_image_file(path: str) -> ConversationImage:
    """The file's image in RGB, its bytes kept as the source unless the conversion changed the pixels."""
    with open(path, "rb") as file:
        image = _decode_stored({"bytes": file.read(), "path": None})
    return image if image.pixels.mode == "RGB" else ConversationImage(image.pixels.convert("RGB"), None)


def _decode_column_value(value: dict[str, Any]) -> ConversationImage:
    """An ``Image`` column's ``{"bytes", "path"}``: its bytes where present, the only part of such a value the column
    reads; else the file at its path, a local one kept as that reference, a remote one fetched here and stored."""
    if value.get("bytes") is not None:
        return _decode_stored({"bytes": value["bytes"], "path": None})
    path = value.get("path")
    if path is None:
        raise ValueError(
            f"An image given as a dict needs the encoded file under 'bytes' or its location under 'path', the keys an "
            f"Image column stores, and this one sets neither (its keys: {sorted(value)}). Give the image as such a "
            f"dict, a data URI, a file path or raw bytes."
        )
    if is_local_path(path):
        return _decode_stored({"bytes": None, "path": path})
    # Fetched once here and stored, so collation fetches nothing.
    with xopen(path, "rb") as file:
        return _decode_stored({"bytes": file.read(), "path": None})


def decode_image(image_data) -> ConversationImage:
    """A data URI, a file path (read in RGB), raw bytes, an ``Image`` column's ``{"bytes", "path"}`` or a PIL image. A
    PIL image opened from a file is read from that file and kept as its reference, as an image column stores one; any
    other is taken as decoded."""
    if isinstance(image_data, Image.Image):
        if getattr(image_data, "filename", ""):
            return _decode_column_value({"bytes": None, "path": image_data.filename})
        return ConversationImage(image_data, None)
    if isinstance(image_data, str):
        if image_data.startswith("data:image"):
            return _decode_stored({"bytes": base64.b64decode(image_data.split(",")[1]), "path": None})
        return _decode_image_file(image_data)
    if isinstance(image_data, bytes):
        return _decode_stored({"bytes": image_data, "path": None})
    if isinstance(image_data, dict):
        return _decode_column_value(image_data)
    raise ValueError(f"Unsupported image format: {type(image_data)}")


def _decode_chat_format_source(key: str, source: str) -> ConversationImage:
    """The transformers chat format's ``path``, ``base64`` and ``url``. An ``http(s)`` link in ``url`` is refused, not
    downloaded; only an ``Image`` value naming a remote file is fetched, as the column's own read fetches it."""
    if key == "base64":
        return decode_image(source if source.startswith("data:image") else base64.b64decode(source))
    if key == "url" and source.startswith(("http://", "https://")):
        raise ValueError(
            f"An image part points at the remote URL {source!r} in 'url', which the map does not download. Download the "
            f"images and point 'path' at them, or embed them in '{IMAGE_PART_PAYLOAD_KEY}' or 'base64'."
        )
    return decode_image(source.removeprefix("file://"))


def _without_image_decode(feature: Any) -> Any | None:
    """Return a ``decode=False`` equivalent for a default-mode ``Image`` or list of ``Image`` features, else ``None``."""
    if isinstance(feature, ImageFeature):
        return ImageFeature(decode=False) if feature.decode and feature.mode is None else None
    if isinstance(feature, list) and len(feature) == 1:
        inner = _without_image_decode(feature[0])
        return [inner] if inner is not None else None
    inner_feat = getattr(feature, "feature", None)
    if inner_feat is not None:
        inner = _without_image_decode(inner_feat)
        if inner is not None:
            length = getattr(feature, "length", -1)
            return type(feature)(inner, length=length) if length != -1 else type(feature)(inner)
    return None


def batch_encode_no_specials(tokenizer: Any, texts: list[str]) -> list[list[int]]:
    """Batch-tokenize ``texts`` with ``add_special_tokens=False``, falling back per-item for stub/slow tokenizers."""
    if not texts:
        return []
    if isinstance(tokenizer, PreTrainedTokenizerBase) and len(texts) > 1:
        try:
            encoded = tokenizer(texts, add_special_tokens=False)["input_ids"]
            if isinstance(encoded, list) and len(encoded) == len(texts) and isinstance(encoded[0], list):
                return encoded
        except Exception:
            pass
    return [tokenizer(text, add_special_tokens=False)["input_ids"] for text in texts]


def disable_image_decoding(dataset: Any) -> Any:
    """Return a zero-copy view with default-mode ``Image`` columns set to ``decode=False`` to skip JPEG→PNG round-trips."""
    if not isinstance(dataset, Dataset) or dataset.features is None:
        return dataset
    view = dataset
    for col, feat in dataset.features.items():
        new_feat = _without_image_decode(feat)
        if new_feat is not None:
            view = view.cast_column(col, new_feat)
    if view is not dataset:
        stamp = getattr(dataset, CACHE_KEY_ATTR, None)
        if stamp:
            stamp_cache_key(view, stamp)
    return view


def decode_image_part(part: dict[str, Any]) -> ConversationImage:
    """Presence, not truthiness, so an empty payload reaches the decoder and raises. By now the images column has filled
    every placeholder, so a part with no source has no pixels anywhere."""
    payload = part.get(IMAGE_PART_PAYLOAD_KEY)
    if payload is not None:
        return decode_image(payload)
    for key in IMAGE_PART_SOURCE_KEYS:
        if part.get(key) is not None:
            return _decode_chat_format_source(key, part[key])
    raise ValueError(
        f"An image part carries no source ('{IMAGE_PART_PAYLOAD_KEY}' or one of {list(IMAGE_PART_SOURCE_KEYS)}) and no "
        f"images column filled it, so its placeholder would train with no pixels. Name the column with images_field."
    )


def resolve_image_token_ids(tokenizer, processor=None) -> set:
    """Image/video placeholder token ids to mask out of labels, unioned over every source: a missed one
    raises nothing, its tokens just train as text. A processor that looks up a token its tokenizer lacks holds the
    unknown token's id, which no placeholder is."""
    image_token_ids = set()
    unknown_token_id = getattr(tokenizer, "unk_token_id", None)

    for obj in (processor, getattr(processor, "tokenizer", None), tokenizer):
        for attr in ("image_token_id", "video_token_id"):
            token_id = getattr(obj, attr, None)
            if token_id is not None and token_id != unknown_token_id:
                image_token_ids.add(token_id)

    vocab = tokenizer.get_vocab()
    common_image_tokens = [
        "<image>",
        "<img>",
        "</img>",
        "<|image|>",
        "<|image_pad|>",
        "<|video_pad|>",
        "<|vision_start|>",
        "<|vision_end|>",
        "<image_soft_token>",
    ]
    for token in common_image_tokens:
        if token in vocab:
            image_token_ids.add(vocab[token])

    for obj in (processor, tokenizer):
        token = getattr(obj, "image_token", None)
        if isinstance(token, str) and token in vocab:
            image_token_ids.add(vocab[token])

    return image_token_ids


def _encode_message_fields(message: dict[str, Any]) -> dict[str, str]:
    """A null key is Arrow's padding of one a sibling message carries, so it is no field of this message."""
    fields = {key: value for key, value in message.items() if key not in ("role", "content") and value is not None}
    if not fields:
        return {}
    try:
        return {MESSAGE_FIELDS_KEY: json.dumps(fields)}
    except TypeError as exc:
        raise ValueError(
            f"A '{message.get('role')}' message carries {sorted(fields)} beside its role and content, which the VLM "
            f"row map hands the chat template as JSON, and one holds a value JSON cannot write ({exc}). Store that "
            f"value as JSON text or drop the key from the conversation column."
        ) from exc


def extract_conversation_images(
    conversation: list[dict[str, Any]],
    system_prompt: str | None = None,
    model_supports_system_role: bool = True,
) -> tuple[list[dict[str, Any]], list[ConversationImage]]:
    """The conversation with each image replaced by a bare placeholder, and its images, each decoded here so a broken one
    raises in the map. Each message keeps its content as given and every key it carries, those beside its role and
    content under :data:`MESSAGE_FIELDS_KEY`."""
    reject_unsupported_media_parts(conversation, "This row")
    # Without a system role the prompt is folded into the first turn, not emitted as one the template drops.
    conversation = fold_system_into_conversation(
        conversation, system_prompt, model_supports_system_role, demote_existing_system=False
    )

    history = []
    images = []

    for msg in conversation:
        role = msg["role"]
        content = msg.get("content")
        fields = _encode_message_fields(msg)

        if content is None or isinstance(content, str):
            # As the text path hands it over: a template may write a string apart from the same text as a part
            # (Ministral 3's tool reply, Gemma 4's system turn).
            history.append({"role": role, "content": content, **fields})
        elif isinstance(content, list):
            new_content = []
            for item in content:
                if item.get("type") == IMAGE_PART_TYPE:
                    images.append(decode_image_part(item))
                    new_content.append({"type": IMAGE_PART_TYPE})  # processor expects this placeholder
                else:
                    # Arrow pads a text part with a null image key, which templates test for (Qwen-VL).
                    new_content.append({key: value for key, value in item.items() if value is not None})

            history.append({"role": role, "content": new_content, **fields})
        else:
            raise ValueError(f"Unsupported message content type {type(content).__name__} for role '{role}'")

    return history, images


def _lossless_file(pixels: Image.Image) -> dict[str, Any]:
    """PNG for every mode it holds whole, a palette's transparency included, else TIFF. Neither writes an orientation:
    Pillow writes an EXIF block only when handed one, and the save is of a copy, since TIFF's writer copies a TIFF
    file's own tags, its XMP among them, by which that file's load already turned the pixels."""
    buffer = io.BytesIO()
    pixels.copy().save(buffer, format="PNG" if pixels.mode in {"1", "L", "LA", "P", "RGB", "RGBA"} else "TIFF")
    return {"bytes": buffer.getvalue(), "path": None}


def encode_conversation_images(images: list[ConversationImage]) -> list[dict[str, Any]]:
    """The ``Image`` column values storing exactly these pixels: each image's source file, else a lossless file of its
    pixels. The column's own encode would save a decoded image in its source's format, a JPEG or WebP at that encoder's
    lossy default, and a palette image with no format as TIFF, which drops the palette's transparency."""
    return [image.source if image.source is not None else _lossless_file(image.pixels) for image in images]
