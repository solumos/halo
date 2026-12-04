"""Whether a run takes the VLM data path: the image-column spellings, the image evidence a loaded dataset
carries, and the cross-rank verdicts and refusals read off them."""

import pyarrow as pa
import pyarrow.compute as pc
from datasets import Dataset, Value
from datasets import Image as ImageFeature

from halo.data.conversation import (
    IMAGE_PART_PAYLOAD_KEY,
    IMAGE_PART_SOURCE_KEYS,
    TEXT_PART_TYPES,
    UNSUPPORTED_MEDIA_PART_TYPES,
    conversation_carries_images,
    reject_image_content,
    reject_unsupported_media_parts,
)
from halo.models.introspection.modality import is_vlm_model
from halo.runtime.consensus import agree_probe_across_ranks, reject_across_ranks

# The raw spellings a dataset ships images in, ``images`` first: TRL's vision probe reads the same pair.
VLM_RAW_IMAGE_COLUMNS = ("images", "image")

# Plus ``pixel_values``, what a preprocessed ``--is_vlm`` artifact stores its images as.
VLM_IMAGE_COLUMNS = (*VLM_RAW_IMAGE_COLUMNS, "pixel_values")

_DEFAULT_REJECT_UNSUPPORTED_MEDIA_PARTS = reject_unsupported_media_parts
_DEFAULT_REJECT_IMAGE_CONTENT = reject_image_content
_MEDIA_CHECK_TAKE_CHUNK_ROWS = 65536


def _splits(dataset) -> list:
    return list(dataset.values()) if isinstance(dataset, dict) else [dataset]


def carried_image_columns(dataset) -> set[str]:
    return {column for split in _splits(dataset) for column in split.column_names} & set(VLM_IMAGE_COLUMNS)


def reject_image_columns(dataset, method: str) -> None:
    """Fail loud when a method with no vision path gets image columns: it prunes to the columns it names, so images
    drop silently and the run trains on text alone at full cost."""
    carried = sorted(carried_image_columns(dataset))
    if not carried:
        return
    raise ValueError(
        f"{method} is text-only, but the dataset carries the image column(s) {carried}. They would "
        f"be pruned before the first batch and the run would train on the text alone. Drop the "
        f"column(s), or train this data with a method that has a vision path (SFT, distillation, "
        f"DPO, SMPO)."
    )


def _list_element_feature(feature):
    """``List``/``LargeList``/``Sequence`` or the ``[inner]`` shorthand; ``None`` when not list-shaped."""
    if isinstance(feature, (list, tuple)):
        return feature[0] if len(feature) == 1 else None
    return getattr(feature, "feature", None)


def _struct_fields(feature) -> dict | None:
    return feature if isinstance(feature, dict) else None


def feature_carries_image(feature) -> bool:
    """Whether a HF dataset feature schema declares an ``Image`` column or nested image field."""
    if isinstance(feature, ImageFeature):
        return True
    fields = _struct_fields(feature)
    if fields is not None:
        return any(feature_carries_image(field) for field in fields.values())
    element = _list_element_feature(feature)
    return element is not None and feature_carries_image(element)


def _conversation_schema_declares_images(column_feature) -> bool:
    """A parts-form conversation column can hold image parts. Row-independent: Arrow unions the parts struct."""
    messages = _struct_fields(_list_element_feature(column_feature))
    if messages is None or "content" not in messages:
        return False
    parts = _struct_fields(_list_element_feature(messages["content"]))
    if parts is None:
        return False
    if IMAGE_PART_PAYLOAD_KEY in parts or not parts.keys().isdisjoint(IMAGE_PART_SOURCE_KEYS):
        return True
    return any(feature_carries_image(field) for field in parts.values())


def _column_embeds_images(split, column: str) -> bool:
    """By Arrow schema, else by its first row."""
    features = getattr(split, "features", None) or {}
    if _conversation_schema_declares_images(features.get(column)):
        return True
    return len(split) > 0 and conversation_carries_images(split[0][column])


def _declares_images_locally(dataset, conversation_field: str | None) -> bool:
    """An image column, or image parts embedded in the conversation, on the local slice; ``None`` declares none."""
    if dataset is None:
        return False
    if carried_image_columns(dataset):
        return True
    return any(
        _column_embeds_images(split, conversation_field)
        for split in _splits(dataset)
        if conversation_field in split.column_names
    )


def dataset_image_evidence(dataset) -> str | None:
    """The declaration making ``dataset`` image data locally, or ``None``, probing every column for a consumer that
    never learns the conversation field."""
    if dataset is None:
        return None
    columns = carried_image_columns(dataset)
    if columns:
        return f"the image column(s) {sorted(columns)}"
    for split in _splits(dataset):
        for column in split.column_names or ():
            if _column_embeds_images(split, column):
                return f"image parts embedded in the {column!r} column"
    return None


def dataset_declares_images_across_ranks(dataset, conversation_field: str | None = None) -> bool:
    """COLLECTIVE: whether a loaded dataset carries image data for the VLM path. A sharded load answers per
    rank while the two arms run different coordinated operations, so the verdict is agreed on every call."""
    local = _declares_images_locally(dataset, conversation_field)
    return agree_probe_across_ranks(local, "the loaded dataset", "dataset_declares_images_across_ranks")


def _parts_column_types_pass(col: pa.Array | pa.ChunkedArray, content_idx: int, type_idx: int, reject_row) -> bool:
    msgs = pc.drop_null(pc.list_flatten(col))
    if len(msgs) == 0:
        return True
    parts = pc.drop_null(pc.list_flatten(pc.drop_null(pc.struct_field(msgs, content_idx))))
    if len(parts) == 0:
        return True
    unique_types = set(pc.unique(pc.struct_field(parts, type_idx)).to_pylist())
    if reject_row is _DEFAULT_REJECT_UNSUPPORTED_MEDIA_PARTS:
        return unique_types.isdisjoint(UNSUPPORTED_MEDIA_PART_TYPES)
    return unique_types <= TEXT_PART_TYPES


def _column_passes_media_check_fast(split, column: str, reject_row) -> bool:
    """Return True only when Arrow schema or C++ SIMD ``pc.unique`` proves no row in ``column`` can trip
    ``reject_row``; False falls through to the exact row-by-row Python check."""
    if reject_row is not _DEFAULT_REJECT_UNSUPPORTED_MEDIA_PARTS and reject_row is not _DEFAULT_REJECT_IMAGE_CONTENT:
        return False
    if not isinstance(split, Dataset) or split._format_type is not None:
        return False
    if len(split) == 0:
        return True
    msg_features = _struct_fields(_list_element_feature((split.features or {}).get(column)))
    if msg_features is None:
        return False

    col = split.data.column(column)
    if not (pa.types.is_list(col.type) or pa.types.is_large_list(col.type)) or not pa.types.is_struct(
        col.type.value_type
    ):
        return False
    msg_type = col.type.value_type
    content_indices = [i for i in range(msg_type.num_fields) if msg_type.field(i).name == "content"]
    if len(content_indices) > 1:
        return False
    if not content_indices:
        return True

    content_idx = content_indices[0]
    content_type = msg_type.field(content_idx).type
    content_feat = msg_features.get("content")
    # Exact Value check: Json() stores strings in Arrow but decodes them to list[dict] on Python access.
    if (
        type(content_feat) is Value
        and content_feat.dtype in ("string", "large_string", "null")
        and (
            pa.types.is_string(content_type)
            or pa.types.is_large_string(content_type)
            or pa.types.is_null(content_type)
        )
    ):
        return True

    if not (pa.types.is_list(content_type) or pa.types.is_large_list(content_type)) or not pa.types.is_struct(
        content_type.value_type
    ):
        return False
    part_feat = _struct_fields(_list_element_feature(content_feat))
    if part_feat is None:
        return False
    part_type = content_type.value_type
    type_indices = [i for i in range(part_type.num_fields) if part_type.field(i).name == "type"]
    if len(type_indices) > 1:
        return False
    if not type_indices:
        return True

    type_idx = type_indices[0]
    tf_type = part_type.field(type_idx).type
    tf_feat = part_feat.get("type")
    if type(tf_feat) is not Value or tf_feat.dtype not in ("string", "large_string", "null"):
        return False
    if pa.types.is_null(tf_type):
        # Every part's type is None, which passes both reject_unsupported_media_parts and reject_image_content.
        return True
    if not (pa.types.is_string(tf_type) or pa.types.is_large_string(tf_type)):
        return False

    # Check the backing column zero-copy first: if the superset has no forbidden part types, any _indices slice passes.
    try:
        if _parts_column_types_pass(col, content_idx, type_idx, reject_row):
            return True
        if split._indices is None:
            return False
        idx_col = split._indices.column(0)
        for start in range(0, len(idx_col), _MEDIA_CHECK_TAKE_CHUNK_ROWS):
            chunk_idx = idx_col.slice(start, _MEDIA_CHECK_TAKE_CHUNK_ROWS)
            if not _parts_column_types_pass(col.take(chunk_idx), content_idx, type_idx, reject_row):
                return False
        return True
    except (pa.ArrowCapacityError, pa.ArrowNotImplementedError):
        return False


def reject_unsupported_media_across_ranks(
    dataset, columns: tuple[str, ...], method: str, *, reject_row=reject_unsupported_media_parts
) -> None:
    """COLLECTIVE, for rows TRL renders itself, so no renderer of ours refuses them row by row. A presharded corpus
    answers per rank, so the refusal is agreed. A text run passes ``reject_image_content``, which refuses image parts
    too."""
    reason = None
    try:
        for split in _splits(dataset):
            for column in columns:
                if column in split.column_names and not _column_passes_media_check_fast(split, column, reject_row):
                    for conversation in split[column]:
                        reject_row(conversation, f"{method} column {column!r}")
    except ValueError as refused:
        reason = str(refused)
    reject_across_ranks(reason, f"{method} media parts", ValueError)


def is_vlm_run_across_ranks(
    args,
    model_name_or_path: str,
    dataset=None,
    *,
    config=None,
    vlm_checkpoint: bool | None = None,
) -> bool:
    """A multimodal checkpoint plus image data, agreed across ranks once. A natively multimodal family (Gemma 4,
    Qwen3.5/3.6) is a VLM by config while its text-only recipes are text runs, so the run must also name an
    ``images_field`` or carry image data. One of ``config`` or ``vlm_checkpoint`` is required."""
    if vlm_checkpoint is None:
        if config is None:
            raise ValueError(
                f"is_vlm_run_across_ranks({model_name_or_path!r}) needs the checkpoint's config or its "
                f"probe_checkpoint verdict (vlm_checkpoint)."
            )
        vlm_checkpoint = is_vlm_model(model_name_or_path, config)
    local = vlm_checkpoint and bool(
        getattr(args, "images_field", None)
        or _declares_images_locally(dataset, getattr(args, "conversation_field", None))
    )
    return agree_probe_across_ranks(local, model_name_or_path, "is_vlm_run_across_ranks")
