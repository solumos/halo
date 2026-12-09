"""The offline preparation tool's run around the bake, behind ``scripts/before_training/prepare_dataset.py``:
arguments, input, staging and the publish to a local path, S3 or the Hub."""

import contextlib
import hashlib
import json
import logging
import os
import shutil
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from accelerate import PartialState
from datasets import Dataset, DatasetDict
from filelock import FileLock, Timeout
from huggingface_hub import HfApi, upload_folder
from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError
from transformers import AutoConfig, AutoProcessor, AutoTokenizer, PreTrainedTokenizer

from halo.checkpoint.atomic import DISPLACED_SUFFIX, clear_staging_path
from halo.data.collators.collator_rules import reject_unpackable_family
from halo.data.conversation import TEMPLATE_COLUMN_KNOBS
from halo.data.pipeline.coordinated_map import dataset_num_proc_override, ensure_cache_dir, scratch_dataset_maps
from halo.data.preprocessed.bpe_encoder import (
    DirectTextTokenizer,
    load_direct_text_tokenizer,
    pause_cyclic_gc,
    peek_bpe_family_from_path,
    peek_bpe_needs_direct_from_path,
    warm_native_bpe_encoder,
)
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.preparation import direct_ipc_bake_context, preprocess_dataset
from halo.data.render_columns import reject_missing_render_column
from halo.data.sources.loading import load_dataset_from_source, split_train_test
from halo.data.sources.parquet_reader import (
    is_native_library_loaded as is_native_parquet_library_loaded,
)
from halo.data.sources.parquet_reader import (
    warm_parallel_parquet_reader,
)
from halo.data.sources.paths import EVAL_SPLIT_NAMES, METADATA_FILE, parse_dataset_destination, parse_s3_uri
from halo.data.sources.s3_client import S3Client
from halo.data.vlm_render import apply_image_pixel_bounds
from halo.env import has_accelerate_env
from halo.hardware import available_cpu_count
from halo.model_loading.tokenizer_setup import adopt_tokenizer_chat_template, resolve_tokenizer, set_run_chat_template
from halo.models.segment_markers import has_dense_packing_leak

logger = logging.getLogger(__name__)

# CPUs the bake's default worker count leaves to the tool's own process and the host.
_BAKE_RESERVED_CPUS = 2
_DEFAULT_AUTO_TOKENIZER = AutoTokenizer
_DEFAULT_AUTO_TOKENIZER_LOAD = AutoTokenizer.from_pretrained
_DEFAULT_AUTO_CONFIG = AutoConfig
_DEFAULT_AUTO_CONFIG_LOAD = AutoConfig.from_pretrained
_DEFAULT_PARTIAL_STATE = PartialState
# Env vars set by multi-process launchers; when all are absent and PartialState is unpatched,
# PartialState().num_processes is 1 without probing accelerator devices.
_MULTIPROC_ENV_KEYS: tuple[str, ...] = (
    "WORLD_SIZE",
    "LOCAL_RANK",
    "RANK",
    "GROUP_RANK",
    "SLURM_NTASKS",
    "SLURM_PROCID",
    "PMI_SIZE",
    "PMIX_SIZE",
    "OMPI_COMM_WORLD_SIZE",
    "MV2_COMM_WORLD_SIZE",
    "PJRT_DEVICE",
    "SM_HOSTS",
)
# Known model_types whose PretrainedConfig.__init__ never synthesizes compressed-KV or unmarked linear-attention
# layer_types when reading config.json directly; every other family falls back to AutoConfig.from_pretrained.
_FAST_PACKING_CHECK_MODEL_TYPES = frozenset(
    {
        "bailing_moe_v2",
        "cohere2",
        "cohere2_moe",
        "gemma",
        "gemma2",
        "gemma3",
        "gemma3_text",
        "gemma4",
        "gemma4_text",
        "glm4_moe",
        "inkling2",
        "inkling2_loop",
        "inkling2_loop_text",
        "inkling2_text",
        "llama",
        "mistral",
        "mistral3",
        "mistral4",
        "mixtral",
        "muse_glimmer",
        "muse_glimmer_text",
        "muse_spark",
        "muse_spark_text",
        "nemotron_h",
        "nemotron_h_vl",
        "olmo3",
        "qwen2",
        "qwen3",
        "qwen3_moe",
    }
)

_bake_parquet_managed = threading.local()


class _RawJsonConfig(SimpleNamespace):
    """Minimal view over local ``config.json`` for packing-family checks without importing model modules."""

    def get_text_config(self) -> Any:
        return getattr(self, "text_config", None) or self


@dataclass
class PrepareDatasetArguments:
    """The tool's own flags; the bake's are :class:`PreprocessingConfig`'s."""

    input: str = field(metadata={"help": "Input dataset: an S3 URI, a Hub ID or a local path."})
    output: str = field(metadata={"help": "Destination: an S3 URI, hf://org/name or a local path."})
    test_size: float | None = field(
        default=None, metadata={"help": "Fraction of a single-split input held out as the test split."}
    )
    private: bool = field(default=False, metadata={"help": "Make a Hub dataset private."})
    overwrite: bool = field(default=False, metadata={"help": "Replace an existing output."})
    dry_run: bool = field(default=False, metadata={"help": "Show what would be done without processing."})
    verbose: bool = field(default=False, metadata={"help": "Log at DEBUG."})
    allow_cross_document_linear_attention: bool = field(
        default=False,
        metadata={
            "help": "Bake --pack_sequences rows for a model whose linear-attention layers or other sequence mixers "
            "receive no document boundary. Training them takes the same opt-in; off, the bake is refused as training "
            "would refuse its rows."
        },
    )


def _build_raw_json_config(data: dict[str, Any]) -> _RawJsonConfig:
    converted = {
        key: _build_raw_json_config(val) if isinstance(val, dict) and key.endswith("_config") else val
        for key, val in data.items()
    }
    return _RawJsonConfig(**converted)


def _load_packing_check_config(config: PreprocessingConfig) -> Any:
    """Read local ``config.json`` directly for known safe model types, else ``AutoConfig.from_pretrained``."""
    model_path = config.model_name_or_path
    config_json = os.path.join(model_path, "config.json") if os.path.isdir(model_path) else ""
    if (
        AutoConfig is _DEFAULT_AUTO_CONFIG
        and AutoConfig.from_pretrained == _DEFAULT_AUTO_CONFIG_LOAD
        and not config.trust_remote_code
        and config_json
        and os.path.isfile(config_json)
    ):
        try:
            raw = json.loads(Path(config_json).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raw = None
        if isinstance(raw, dict) and "auto_map" not in raw:
            text_raw = raw.get("text_config") if isinstance(raw.get("text_config"), dict) else raw
            text_model_type = text_raw.get("model_type") or raw.get("model_type")
            raw_layer_types = text_raw.get("layer_types")
            layer_types_ok = "layer_types" not in text_raw or isinstance(raw_layer_types, list)
            if text_model_type in _FAST_PACKING_CHECK_MODEL_TYPES and layer_types_ok:
                ns = _build_raw_json_config(raw)
                # Dense-packing-leak families (e.g. gpt_oss) need the real PretrainedConfig class for flash check.
                if not has_dense_packing_leak(ns):
                    return ns
    return AutoConfig.from_pretrained(config.model_name_or_path, trust_remote_code=config.trust_remote_code)


def bake_num_proc() -> int:
    """``HALO_DATASET_NUM_PROC``, else every CPU but :data:`_BAKE_RESERVED_CPUS`: the tool runs alone on its host, so
    the training default's share and cap would idle most of a large one."""
    override = dataset_num_proc_override()
    return override if override is not None else max(1, available_cpu_count() - _BAKE_RESERVED_CPUS)


def apply_tokenizer_overrides(tokenizer, config: PreprocessingConfig) -> None:
    """Apply recorded pad/eos/bos/chat-template overrides, then guarantee a pad token; both load paths share it."""
    if config.pad_token:
        tokenizer.pad_token = config.pad_token
    if config.eos_token:
        tokenizer.eos_token = config.eos_token
    if config.bos_token:
        tokenizer.bos_token = config.bos_token
    if config.chat_template:
        set_run_chat_template(tokenizer, config.chat_template)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token


def _load_hf_tokenizer(config: PreprocessingConfig) -> PreTrainedTokenizer:
    tokenizer = AutoTokenizer.from_pretrained(config.model_name_or_path, trust_remote_code=config.trust_remote_code)
    apply_tokenizer_overrides(tokenizer, config)
    return tokenizer


def _warm_parquet_reader_quiet() -> None:
    with contextlib.suppress(Exception):
        warm_parallel_parquet_reader()


def load_tokenizer(config: PreprocessingConfig) -> PreTrainedTokenizer:
    pq_thread: threading.Thread | None = None
    is_default_auto_tok = (
        AutoTokenizer is _DEFAULT_AUTO_TOKENIZER and AutoTokenizer.from_pretrained == _DEFAULT_AUTO_TOKENIZER_LOAD
    )
    try:
        if (
            is_default_auto_tok
            and not getattr(_bake_parquet_managed, "active", False)
            and not is_native_parquet_library_loaded()
            and available_cpu_count() >= 4
        ):
            # Standalone callers (e.g. load_tokenizer followed by load_input_dataset) overlap Parquet's 3 C99 TUs with
            # BPE's 12-13 TUs on the same 16-core compile wave; run on a daemon thread without blocking return when
            # DirectTextTokenizer builds asynchronously (parquet_reader._native_lib_lock synchronizes on first use).
            pq_thread = threading.Thread(
                target=_warm_parquet_reader_quiet,
                name="halo-parquet-warm",
                daemon=True,
            )
            pq_thread.start()
        if (
            is_default_auto_tok
            and getattr(config, "mode", None) == "text"
            and not config.is_vlm
            and getattr(config, "tokenizer_backend", "hf") == "hf"
            and not (
                getattr(config, "pad_token", None)
                or getattr(config, "eos_token", None)
                or getattr(config, "bos_token", None)
                or getattr(config, "chat_template", None)
            )
        ):
            direct = load_direct_text_tokenizer(
                config.model_name_or_path,
                num_threads=getattr(config, "num_proc", None),
                full_tokenizer_loader=lambda: _load_hf_tokenizer(config),
            )
            if direct is not None:
                logger.info(f"Loading tokenizer from {config.model_name_or_path}")
                if not direct.is_native_encoder_pending:
                    logger.info(f"Tokenizer vocab size: {len(direct)}")
                logger.info(f"Pad token: {direct.pad_token}")
                logger.info(f"EOS token: {direct.eos_token}")
                return direct
        logger.info(f"Loading tokenizer from {config.model_name_or_path}")
        tokenizer = _load_hf_tokenizer(config)

        logger.info(f"Tokenizer vocab size: {len(tokenizer)}")
        logger.info(f"Pad token: {tokenizer.pad_token}")
        logger.info(f"EOS token: {tokenizer.eos_token}")

        return tokenizer
    except BaseException:
        if pq_thread is not None:
            pq_thread.join(timeout=5.0)
        raise


def load_vlm_processor(config: PreprocessingConfig):
    logger.info(f"Loading VLM processor from {config.model_name_or_path}")
    processor = AutoProcessor.from_pretrained(config.model_name_or_path, trust_remote_code=config.trust_remote_code)
    apply_image_pixel_bounds(processor, config.min_pixels, config.max_pixels)
    tokenizer = resolve_tokenizer(processor)
    apply_tokenizer_overrides(tokenizer, config)
    adopt_tokenizer_chat_template(processor)

    logger.info(f"VLM processor type: {type(processor).__name__}")
    logger.info(f"Tokenizer vocab size: {len(tokenizer)}")

    return processor


def load_input_dataset(args: PrepareDatasetArguments, *, columns: list[str] | None = None) -> DatasetDict:
    """A DatasetDict with a ``train`` split, its test split cut by ``test_size`` when set."""
    logger.info(f"Loading dataset from {args.input}")

    dataset = (
        load_dataset_from_source(args.input, columns=columns)
        if columns is not None
        else load_dataset_from_source(args.input)
    )

    if isinstance(dataset, Dataset):
        if args.test_size:
            logger.info(f"Creating train/test split with test_size={args.test_size}")
            dataset = split_train_test(dataset, args.test_size)
        else:
            logger.info("No test split, using entire dataset as train")
            dataset = DatasetDict({"train": dataset})
    elif "train" not in dataset:
        # Only train and test are baked, so a split set without train would publish an artifact holding no rows.
        raise ValueError(
            f"{args.input} has no 'train' split ({sorted(dataset)}). Point --input at the split to "
            "prepare: an '@<split>' suffix on a Hub ID, or the split's own directory of a saved DatasetDict."
        )
    elif args.test_size:
        # The most common input form loads as a DatasetDict; splitting only a bare Dataset would drop --test_size.
        held_out = [name for name in EVAL_SPLIT_NAMES if name in dataset]
        if held_out:
            raise ValueError(
                f"--test_size was given but {args.input} already carries an eval split ({held_out}). "
                "Drop the flag, or point --input at the train split alone."
            )
        logger.info(f"Creating train/test split with test_size={args.test_size}")
        dataset = DatasetDict({**dataset, **split_train_test(dataset["train"], args.test_size)})

    for split, ds in dataset.items():
        logger.info(f"  {split}: {len(ds)} examples")
        if ds.column_names:
            logger.info(f"    columns: {ds.column_names}")

    return dataset


_DEFAULT_LOAD_INPUT_DATASET = load_input_dataset


def _load_input_dataset_projected(args: PrepareDatasetArguments, columns: list[str] | None) -> DatasetDict:
    if load_input_dataset is _DEFAULT_LOAD_INPUT_DATASET and columns is not None:
        return load_input_dataset(args, columns=columns)
    return load_input_dataset(args)


def require_declared_columns(dataset: DatasetDict, config: PreprocessingConfig, source: str) -> None:
    """Refuse a column knob naming no column of the baked splits, before a map worker dies on a bare ``KeyError`` or an
    optional column is silently left out."""
    rendered = "text_field" if config.mode == "text" else "conversation_field"
    for knob in (rendered, *TEMPLATE_COLUMN_KNOBS, "images_field"):
        column = getattr(config, knob)
        if column:
            reject_missing_render_column(dataset, source, knob, column)


def save_to_s3(output_dir: str, s3_uri: str, overwrite: bool = False):
    logger.info(f"Uploading to S3: {s3_uri}")
    bucket, key = parse_s3_uri(s3_uri)
    S3Client(bucket=bucket).push_folder(output_dir, key, subfolder=None, overwrite=overwrite, show_progress=True)
    logger.info(f"Uploaded to {s3_uri}")


def stage_local_output(dest: str, overwrite: bool = False) -> str:
    """The sibling of ``dest`` a local output bakes into, on its filesystem so the publish is a rename. An existing
    ``dest`` without ``overwrite`` raises here, before the bake."""
    if os.path.exists(dest) and not overwrite:
        raise FileExistsError(f"Output path already exists: {dest}. Use --overwrite to replace.")
    return clear_staging_path(dest)


def stage_remote_output(output_type: str, output_key: str, scratch: str, args: PrepareDatasetArguments) -> str:
    """The directory an S3 or Hub output bakes into, beside ``scratch``. The destination is probed first, so an existing
    one without ``--overwrite``, and on S3 a missing bucket or credentials that may not read it, raise before the bake;
    credentials that may read but not write fail at the upload."""
    if output_type == "s3":
        bucket, key = parse_s3_uri(args.output)
        exists = S3Client(bucket=bucket).exists(key)
    else:
        exists = HfApi().repo_exists(output_key, repo_type="dataset")
    if exists and not args.overwrite:
        raise FileExistsError(f"Dataset already exists at {args.output}. Use --overwrite to replace.")
    return clear_staging_path(scratch)


def publish_local_output(staged: str, dest: str) -> None:
    """Swap the baked ``staged`` tree in as ``dest`` whole: removing the old one first, a run dying mid-write would
    leave a partial tree whose ``metadata.json`` still reads as preprocessed."""
    previous = clear_staging_path(dest, DISPLACED_SUFFIX)
    rotated = os.path.exists(dest)
    if rotated:
        os.rename(dest, previous)
    try:
        os.rename(staged, dest)
    except OSError:
        # Never leave the destination missing while the old dataset sits under a scratch name.
        if rotated:
            os.rename(previous, dest)
        raise
    shutil.rmtree(previous, ignore_errors=True)
    logger.info(f"Saved to {dest}")


def save_to_hf_hub(output_dir: str, repo_id: str, private: bool = False):
    """Upload the staged dataset to the Hub, ``metadata.json`` (the completion marker) cleared first and uploaded
    last, so an interrupted upload reads as raw rather than as a truncated preprocessed dataset. The old bake's files
    the new one lacks go with the upload."""
    logger.info(f"Uploading to HuggingFace Hub: {repo_id}")

    api = HfApi()
    api.create_repo(repo_id, repo_type="dataset", private=private, exist_ok=True)

    with contextlib.suppress(EntryNotFoundError, RepositoryNotFoundError):
        api.delete_file(METADATA_FILE, repo_id=repo_id, repo_type="dataset")

    upload_folder(
        folder_path=output_dir,
        repo_id=repo_id,
        repo_type="dataset",
        ignore_patterns=[METADATA_FILE],
        # A sharded bake replaced by an unsharded one would otherwise keep its shard index, which the loader reads
        # first. The dataset card stays.
        delete_patterns=["dataset_dict.json", "train/*", "test/*"],
    )
    api.upload_file(
        path_or_fileobj=os.path.join(output_dir, METADATA_FILE),
        path_in_repo=METADATA_FILE,
        repo_id=repo_id,
        repo_type="dataset",
    )
    logger.info(f"Uploaded to https://huggingface.co/datasets/{repo_id}")


def publish_remote_output(staged: str, output_type: str, output_key: str, args: PrepareDatasetArguments) -> None:
    """Upload ``staged`` and remove it. A failed upload keeps it and names it: only the upload is left to redo."""
    try:
        if output_type == "s3":
            save_to_s3(staged, args.output, args.overwrite)
        else:
            save_to_hf_hub(staged, output_key, args.private)
    except Exception as e:
        finish = (
            f" `python scripts/before_training/s3.py push {staged} {args.output} --overwrite` finishes the publish."
            if output_type == "s3"
            else ""
        )
        raise RuntimeError(
            f"Publishing the bake to {args.output} failed ({type(e).__name__}: {e}). The baked dataset is kept at "
            f"{staged} until the next run to this output.{finish}"
        ) from e
    shutil.rmtree(staged)


def bake_scratch_path(destination: str) -> str:
    """The directory a bake holds intermediate maps in, named after the destination so a rerun reaps a killed one's."""
    return os.path.join(ensure_cache_dir(), f"prepare-dataset-{hashlib.md5(destination.encode()).hexdigest()}")


def bake(
    dataset: DatasetDict, tokenizer_or_processor, config: PreprocessingConfig, output_dir: str, scratch: str
) -> None:
    """Every intermediate map writes ``scratch``, cleared of a killed bake's first and removed afterwards, since no
    later run re-reads them."""
    logger.info(f"Processing dataset into {output_dir}")
    shutil.rmtree(scratch, ignore_errors=True)
    with scratch_dataset_maps(scratch), direct_ipc_bake_context():
        metadata = preprocess_dataset(
            dataset=dataset, tokenizer_or_processor=tokenizer_or_processor, config=config, output_dir=output_dir
        )["metadata"]

    logger.info("=" * 60)
    logger.info("Preprocessing Complete")
    logger.info("=" * 60)
    logger.info(f"Train examples: {metadata.total_train_examples}")
    logger.info(f"Test examples: {metadata.total_test_examples}")
    logger.info(f"Num shards: {metadata.num_shards}")
    if config.is_vlm:
        logger.info(f"VLM mode: {metadata.is_vlm}")
        logger.info(f"Has pixel_values: {metadata.has_pixel_values}")
    else:
        logger.info(f"Packed: {metadata.packed}")
    logger.info("=" * 60)


def run_dataset_preparation(args: PrepareDatasetArguments, config: PreprocessingConfig) -> None:
    """Refused under a multi-process launch and while another run bakes the same output; a dry run stops after the
    summary. The destination is checked before the input loads; a local output is baked beside it and swapped in."""
    num_processes = (
        PartialState().num_processes
        if PartialState is not _DEFAULT_PARTIAL_STATE
        or bool(getattr(PartialState, "_shared_state", None))
        or has_accelerate_env()
        or any(key in os.environ for key in _MULTIPROC_ENV_KEYS)
        else 1
    )
    if num_processes > 1:
        # The publish does not coordinate: every rank would push one artifact to one S3 key, directory or Hub repo.
        sys.exit(
            f"prepare_dataset.py is a single-process tool but was launched with {num_processes} "
            "processes. Launch it with plain python, not torchrun/accelerate."
        )

    # Output-side classification: a bare "org/name" stays local; only an explicit hf:// uploads.
    output_type, output_bucket, output_key = parse_dataset_destination(args.output)

    if args.allow_cross_document_linear_attention and not config.pack_sequences:
        raise ValueError("--allow_cross_document_linear_attention needs --pack_sequences: only packed rows cross.")

    is_raw_text = getattr(config, "mode", None) == "text" and not config.is_vlm
    is_raw_chat = getattr(config, "mode", None) == "chat" and not config.is_vlm
    warm_bpe = not args.dry_run and (is_raw_text or is_raw_chat) and getattr(config, "tokenizer_backend", "hf") == "hf"
    # Raw-text bakes with native BPE stream directly from mmap'd Parquet inside the BPE runtime .so.
    warm_pq = (
        not args.dry_run
        and not (is_raw_text and warm_bpe and args.test_size is None)
        and not is_native_parquet_library_loaded()
        and args.input.lower().endswith(".parquet")
        and os.path.isfile(args.input)
    )

    # Raw-text bakes operate on acyclic C99/Arrow buffers; pause cyclic GC before AutoConfig and precompilation
    # so large pre-existing Gen-2 graphs (e.g. MistralCommonBackend) do not trigger stop-the-world sweeps.
    with pause_cyclic_gc() if (is_raw_text and not args.dry_run) else contextlib.nullcontext():
        # Precompile C99 libraries concurrently while AutoConfig / lock / staging run on the main thread.
        warm_pool: ThreadPoolExecutor | None = None
        warm_futures = []
        try:
            if warm_bpe or warm_pq:
                n_warm = (1 if warm_bpe else 0) + (1 if warm_pq else 0)
                warm_pool = ThreadPoolExecutor(max_workers=n_warm)
                if warm_pq:
                    warm_futures.append(warm_pool.submit(warm_parallel_parquet_reader, args.input))
                if warm_bpe:
                    fam_key, fam_nfc = peek_bpe_family_from_path(config.model_name_or_path)
                    fam_direct = peek_bpe_needs_direct_from_path(config.model_name_or_path)
                    warm_futures.append(
                        warm_pool.submit(
                            warm_native_bpe_encoder,
                            family_key=fam_key,
                            has_nfc=fam_nfc,
                            needs_direct=fam_direct,
                            wait_runtime=is_raw_chat,
                        )
                    )

            if config.pack_sequences:
                hf_config = _load_packing_check_config(config)
                reject_unpackable_family(
                    hf_config,
                    allow_cross_document_linear_attention=args.allow_cross_document_linear_attention,
                    flag="--pack_sequences",
                )

            logger.info("=" * 60)
            logger.info(f"Dataset Preprocessing ({'VLM' if config.is_vlm else 'Text SFT'})")
            logger.info("=" * 60)
            logger.info(f"Input: {args.input}")
            logger.info(f"Output: {args.output} (type: {output_type})")
            logger.info(f"Model: {config.model_name_or_path}")
            logger.info(f"Max length: {config.max_length}")
            if not config.is_vlm:
                logger.info(f"Pack sequences: {config.pack_sequences}")
            logger.info(f"Num shards: {config.num_shards}")
            logger.info("=" * 60)

            if args.dry_run:
                logger.info("DRY RUN - no changes will be made")
                return

            # The parsed key, not args.output: the parser strips a file:// prefix and an S3 key's trailing slashes, so
            # every spelling of one output takes one lock.
            if output_type == "local":
                destination = os.path.abspath(output_key)
            elif output_type == "s3":
                destination = f"s3://{output_bucket}/{output_key}"
            else:
                destination = args.output
            scratch = bake_scratch_path(destination)
            try:
                held = FileLock(f"{scratch}.lock").acquire(timeout=0)
            except Timeout:
                sys.exit(
                    f"Another prepare_dataset.py is baking {args.output}: two bakes of one output remove each other's "
                    "scratch and staged output. Wait for it to finish, or bake to another --output."
                )
            with held:
                if output_type == "local":
                    staged = stage_local_output(destination, args.overwrite)
                else:
                    staged = stage_remote_output(output_type, output_key, scratch, args)
                load_tok = load_vlm_processor if config.is_vlm else load_tokenizer
                if is_raw_text and config.text_field:
                    projected_columns: list[str] | None = [config.text_field]
                elif is_raw_chat and config.conversation_field:
                    projected_columns = [
                        col
                        for col in (config.conversation_field, config.tools_field, config.reasoning_effort_field)
                        if col
                    ]
                else:
                    projected_columns = None
                # Overlap tokenizer loading and Parquet/disk decoding while pre-warmed C99 builds finish.
                tokenizer_or_processor = None
                try:

                    def _load_tok_in_bake(cfg: PreprocessingConfig):
                        _bake_parquet_managed.active = True
                        try:
                            return load_tok(cfg)
                        finally:
                            _bake_parquet_managed.active = False

                    with ThreadPoolExecutor(max_workers=2) as pool:
                        tok_future = pool.submit(_load_tok_in_bake, config)
                        ds_future = pool.submit(_load_input_dataset_projected, args, projected_columns)
                        tokenizer_or_processor = tok_future.result()
                        dataset = ds_future.result()
                    for fut in warm_futures:
                        fut.result()
                    if warm_pool is not None:
                        warm_pool.shutdown(wait=True)
                        warm_pool = None
                    require_declared_columns(dataset, config, args.input)
                    try:
                        bake(dataset, tokenizer_or_processor, config, staged, scratch)
                        if output_type == "local":
                            publish_local_output(staged, destination)
                    except BaseException:
                        shutil.rmtree(staged, ignore_errors=True)
                        raise
                    if output_type != "local":
                        publish_remote_output(staged, output_type, output_key, args)
                finally:
                    if isinstance(tokenizer_or_processor, DirectTextTokenizer):
                        tokenizer_or_processor.close()
        finally:
            if warm_pool is not None:
                warm_pool.shutdown(wait=True)

    logger.info("Done!")
