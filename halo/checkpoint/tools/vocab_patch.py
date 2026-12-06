"""Grow a model's vocabulary by the patterns that tokenize to more than one token, mean-initializing the new embedding
rows, and save the patched checkpoint as a new base (optionally with a chat template and neutralized sinks)."""

import logging
import os

import torch
from safetensors import safe_open
from transformers import PreTrainedModel, PreTrainedTokenizer

from halo.checkpoint.format import DEFAULT_MAX_SHARD_SIZE
from halo.checkpoint.reading import advise_willneed, reject_partial_checkpoint
from halo.checkpoint.tools.offline_export import (
    build_streaming_checkpoint_plan,
    carried_mtp_tail,
    copy_checkpoint_aux_files,
    finalize_streaming_checkpoint,
    normalize_shard_size_str,
    preflight_model_load_resources,
    preflight_resource_warning,
    reject_in_place_conversion,
    resolve_streaming_target_dtypes,
    save_full_checkpoint,
)
from halo.checkpoint.writing import StreamingShardWriter
from halo.model_loading.dtype import DTYPE_BY_NAME
from halo.model_loading.model_preparation import auto_load_model
from halo.model_loading.tokenizer_setup import (
    adopt_tokenizer_chat_template,
    grow_vocabulary,
    load_chat_template,
    load_processing_class,
    resolve_tokenizer,
    set_run_chat_template,
)
from halo.models.attention.gpt_oss_sinks import (
    SinksPolicy,
    apply_sinks_policy,
    is_sink_key,
    neutralized_sink_value,
    stamped_sinks_policy,
)
from halo.models.introspection.module_tree import embedding_module

logger = logging.getLogger(__name__)
_DEFAULT_AUTO_LOAD_MODEL = auto_load_model


def filter_patterns_needing_multiple_tokens(
    tokenizer: PreTrainedTokenizer, patterns: list[str]
) -> list[tuple[str, int]]:
    patterns_to_add = []
    for pattern in patterns:
        tokens = tokenizer.encode(pattern, add_special_tokens=False)
        if pattern and not tokens:
            raise ValueError(f"The tokenizer encodes {pattern!r} to nothing, so it has no vocabulary to patch.")
        if len(tokens) > 1:
            patterns_to_add.append((pattern, len(tokens)))
    return patterns_to_add


def add_tokens_to_model(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    patterns: list[str],
) -> int:
    """Add tokens to the tokenizer and resize the embeddings; returns the number added."""
    original_vocab_size = len(tokenizer)
    logger.info(f"Original vocabulary size: {original_vocab_size}")

    patterns_to_add = filter_patterns_needing_multiple_tokens(tokenizer, patterns)

    if not patterns_to_add:
        logger.info("No patterns need to be added (all already single tokens)")
        return 0

    logger.info(f"Found {len(patterns_to_add)} patterns that use >1 token:")
    for i, (text, num_tokens) in enumerate(patterns_to_add, 1):
        logger.info(f"{i:2d}. '{text}' - {num_tokens} tokens -> 1 token")

    new_tokens = [text for text, _ in patterns_to_add]
    num_added = tokenizer.add_tokens(new_tokens)
    logger.info(f"Added {num_added} new tokens to tokenizer")

    new_vocab_size = len(tokenizer)
    logger.info(f"New vocabulary size: {new_vocab_size}")
    logger.info(f"Difference: +{new_vocab_size - original_vocab_size}")

    logger.info("Calculating average embeddings for initialization...")
    with torch.no_grad():
        input_embeddings = model.get_input_embeddings().weight
        avg_input_embedding = input_embeddings[:original_vocab_size].mean(dim=0)

        output_embeddings = model.get_output_embeddings().weight
        avg_output_embedding = output_embeddings[:original_vocab_size].mean(dim=0)

    logger.info(f"Model embeddings shape before: {model.get_input_embeddings().weight.shape}")

    # Grow only. gpt-oss ships an embedding padded past len(tokenizer) with every special (harmony EOS, <|call|>) below
    # it, so a shrink recovers only padding and any target under len(tokenizer) cuts the specials.
    current_embedding_size = model.get_input_embeddings().weight.shape[0]
    if new_vocab_size > current_embedding_size:
        grow_vocabulary(model, new_vocab_size)
    else:
        logger.info(
            f"Keeping existing embedding size {current_embedding_size} (>= new vocab {new_vocab_size}); "
            "added tokens reuse existing padding rows — not shrinking (would drop high special tokens)."
        )

    logger.info(f"Model embeddings shape after resize: {model.get_input_embeddings().weight.shape}")

    with torch.no_grad():
        for i in range(original_vocab_size, new_vocab_size):
            model.get_input_embeddings().weight[i] = avg_input_embedding
            model.get_output_embeddings().weight[i] = avg_output_embedding

    logger.info(f"Successfully initialized {new_vocab_size - original_vocab_size} new token embeddings!")

    logger.info("Verification: Testing new tokens in tokenizer")
    for i, (text, _old_num_tokens) in enumerate(patterns_to_add[:5], 1):
        new_tokens_enc = tokenizer.encode(text, add_special_tokens=False)
        decoded = tokenizer.decode(new_tokens_enc)
        match = "✓" if decoded == text else "✗"
        logger.info(f"{i}. '{text}' -> {len(new_tokens_enc)} token(s), ID: {new_tokens_enc}, Match: {match}")

    return num_added


def _find_param_keys(model: PreTrainedModel, target_param: torch.nn.Parameter) -> list[str]:
    return [name for name, param in model.named_parameters(remove_duplicate=False) if param is target_param]


def _grow_embedding_tensor(weight: torch.Tensor, *, original_vocab_size: int, new_vocab_size: int) -> torch.Tensor:
    with torch.no_grad():
        avg = weight[:original_vocab_size].mean(dim=0)
        if new_vocab_size > weight.shape[0]:
            grown = torch.empty((new_vocab_size, weight.shape[1]), dtype=weight.dtype, device=weight.device)
            grown[: weight.shape[0]] = weight
            grown[original_vocab_size:new_vocab_size] = avg
            return grown
        patched = weight.clone()
        patched[original_vocab_size:new_vocab_size] = avg
        return patched


def _try_patch_vocabulary_streaming(
    model_id: str,
    output_dir: str,
    *,
    processing_class,
    tokenizer: PreTrainedTokenizer,
    patterns: list[str],
    reset_sinks: bool,
    target_dtype: torch.dtype,
    device_map: str | None,
    max_shard_size: str,
    trust_remote_code: bool,
) -> bool:
    """Stream local safetensors shards, growing embeddings and/or neutralizing sinks without a full model load."""
    shard_size_str = normalize_shard_size_str(max_shard_size)
    if device_map is not None or shard_size_str is None or auto_load_model is not _DEFAULT_AUTO_LOAD_MODEL:
        return False
    plan = build_streaming_checkpoint_plan(
        model_id, task="causal_lm", target_dtype=target_dtype, trust_remote_code=trust_remote_code
    )
    if plan is None:
        return False

    shell = plan.shell
    original_vocab_size = len(tokenizer)
    patterns_to_add = filter_patterns_needing_multiple_tokens(tokenizer, patterns) if patterns else []

    emb_keys: set[str] = set()
    current_embedding_size = 0
    if patterns_to_add:
        in_emb = embedding_module(shell, "input")
        out_emb = embedding_module(shell, "output")
        if in_emb is None or out_emb is None or getattr(out_emb, "bias", None) is not None:
            return False
        in_keys = [k for k in _find_param_keys(shell, in_emb.weight) if k in plan.stored_dtypes]
        out_keys = [k for k in _find_param_keys(shell, out_emb.weight) if k in plan.stored_dtypes]
        if not in_keys:
            return False
        current_embedding_size = plan.stored_shapes[in_keys[0]][0]
        if original_vocab_size > current_embedding_size:
            return False
        emb_keys.update(in_keys)
        if out_emb.weight is not in_emb.weight:
            if not out_keys or plan.stored_shapes[out_keys[0]][0] != current_embedding_size:
                return False
            emb_keys.update(out_keys)
        else:
            emb_keys.update(out_keys)

    if reset_sinks:
        apply_sinks_policy(shell, shell.config, policy=SinksPolicy.NEUTRALIZED)
        if stamped_sinks_policy(shell) is None:
            raise ValueError(
                f"--reset_sinks was requested, but {model_id} (model_type="
                f"{shell.config.model_type!r}) carries no attention sinks — nothing was reset and the "
                f"saved checkpoint would be identical. Drop --reset_sinks; it applies to sink-carrying "
                f"families (gpt-oss)."
            )
        if not any(is_sink_key(key) for key in plan.stored_dtypes):
            return False

    new_vocab_size = original_vocab_size
    if patterns_to_add:
        new_tokens = [text for text, _ in patterns_to_add]
        num_added = tokenizer.add_tokens(new_tokens)
        new_vocab_size = len(tokenizer)
        logger.info(
            f"Added {num_added} new tokens to tokenizer ({original_vocab_size} -> {new_vocab_size}); "
            f"streaming embedding patch across {len(plan.shards)} shard(s)..."
        )
        if new_vocab_size > current_embedding_size:
            grow_vocabulary(shell, new_vocab_size, mean_resizing=False)

    target_dtypes = resolve_streaming_target_dtypes(shell)

    os.makedirs(output_dir, exist_ok=True)
    with StreamingShardWriter(output_dir, shard_size_str, enabled=True) as writer:
        preflight_resource_warning(
            "patch_vocab",
            output_dir,
            disk_bytes=plan.source_bytes,
            ram_bytes=min(plan.source_bytes, writer.max_resident_bytes),
        )
        copy_checkpoint_aux_files(model_id, output_dir, include_resume_sidecars=False)
        for idx, (shard, keys) in enumerate(plan.shard_keys):
            if idx + 1 < len(plan.shard_keys):
                advise_willneed(plan.shard_keys[idx + 1][0])
            with safe_open(shard, framework="pt", device="cpu") as reader:
                for key in keys:
                    tensor = reader.get_tensor(key)
                    want_dtype = target_dtypes[key]
                    if tensor.is_floating_point() and tensor.dtype != want_dtype:
                        tensor = tensor.to(want_dtype)
                    if key in emb_keys and new_vocab_size > original_vocab_size:
                        tensor = _grow_embedding_tensor(
                            tensor, original_vocab_size=original_vocab_size, new_vocab_size=new_vocab_size
                        )
                    if reset_sinks and is_sink_key(key):
                        tensor = tensor.clone()
                        tensor.fill_(neutralized_sink_value(tensor.dtype))
                    writer.add(key, tensor)
        writer.close_as_hf_checkpoint()

    finalize_streaming_checkpoint(
        shell,
        output_dir,
        target_dtype=target_dtype,
        processing_class=processing_class,
        source_dir=model_id,
    )
    return True


def patch_vocabulary(
    model_id: str,
    output_dir: str,
    *,
    patterns: list[str],
    chat_template: str | None = None,
    reset_sinks: bool = False,
    dtype: str = "bfloat16",
    device_map: str | None = None,
    max_shard_size: str = DEFAULT_MAX_SHARD_SIZE,
    trust_remote_code: bool = False,
) -> None:
    """Add ``patterns`` to the vocabulary (mean-initialized rows), optionally set a chat template and neutralize sinks,
    and save to ``output_dir`` as a new base."""
    # An in-place patch has no undo, and a per-rank source would load random experts while the save looked complete.
    reject_in_place_conversion(model_id, output_dir)
    reject_partial_checkpoint(model_id)

    logger.info("PATCH VOCABULARY SCRIPT")
    logger.info(f"Model: {model_id}")
    logger.info(f"Output: {output_dir}")
    logger.info(f"Dtype: {dtype}")
    logger.info(f"Reset sinks: {reset_sinks}")

    if patterns:
        logger.info(f"Patterns to process: {len(patterns)}")

    # The full processor for VLMs, so the patched checkpoint reloads as multimodal; new tokens go into its tokenizer.
    logger.info("Loading tokenizer/processor...")
    processing_class = load_processing_class(model_id, trust_remote_code=trust_remote_code)
    if processing_class is None:
        raise ValueError(f"{model_id} ships no tokenizer, so there is no vocabulary to add tokens to.")
    tokenizer = resolve_tokenizer(processing_class)

    if chat_template:
        set_run_chat_template(tokenizer, load_chat_template(chat_template))
        adopt_tokenizer_chat_template(processing_class)

    target_dtype = DTYPE_BY_NAME[dtype]
    if _try_patch_vocabulary_streaming(
        model_id,
        output_dir,
        processing_class=processing_class,
        tokenizer=tokenizer,
        patterns=patterns,
        reset_sinks=reset_sinks,
        target_dtype=target_dtype,
        device_map=device_map,
        max_shard_size=max_shard_size,
        trust_remote_code=trust_remote_code,
    ):
        logger.info("DONE!")
        return

    # Without --device_map the whole model lands in host RAM; the output is about the source's size on disk.
    preflight_model_load_resources(model_id, output_dir, tool="patch_vocab", device_map=device_map)

    # The widest Auto* class (AutoModelForCausalLM would drop a vision tower), through the coverage gate, or a
    # truncated source would be saved as a complete-looking patch.
    logger.info("Loading model...")
    model = auto_load_model(
        model_id,
        trust_remote_code=trust_remote_code,
        dtype=target_dtype,
        device_map=device_map,
    )
    logger.info(f"Loaded model class: {type(model).__name__} (model_type={model.config.model_type})")

    if patterns:
        logger.info("ADDING NEW TOKENS")
        add_tokens_to_model(model, tokenizer, patterns)

    if reset_sinks:
        logger.info("RESETTING ATTENTION SINKS")
        # The trainers' own seam, so a patched checkpoint and a trained one agree on what their sinks mean.
        apply_sinks_policy(model, model.config, policy=SinksPolicy.NEUTRALIZED)
        # It returns without error on a sink-less family and the stamp is the only signal; unchecked, the flag would
        # save an untouched checkpoint downstream tools read as sink-free.
        if stamped_sinks_policy(model) is None:
            raise ValueError(
                f"--reset_sinks was requested, but {model_id} (model_type="
                f"{model.config.model_type!r}) carries no attention sinks — nothing was reset and the "
                f"saved checkpoint would be identical. Drop --reset_sinks; it applies to sink-carrying "
                f"families (gpt-oss)."
            )

    logger.info("SAVING MODEL AND TOKENIZER")
    logger.info(f"Saving to: {output_dir}")

    # A new base: a resume sidecar of a source training checkpoint would restore that run over it. Past the patch, whose
    # grown embeddings the head's trunk copies read.
    save_full_checkpoint(
        model,
        output_dir,
        processing_class=processing_class,
        source_dir=model_id,
        include_resume_sidecars=False,
        carried_tensors=carried_mtp_tail(model, model_id, output_dir, tool="patch_vocab", dtype=DTYPE_BY_NAME[dtype]),
        max_shard_size=max_shard_size,
    )

    logger.info("DONE!")
