#!/usr/bin/env python
"""Distributed offline GRPO: group-relative policy optimization over pre-computed completions and rewards."""

from functools import partial

from halo.callbacks.generate_examples import GenerateExamplesCallback
from halo.configs.grpo_offline import OfflineGRPOConfig, OfflineGRPOScriptArguments
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.script_arguments import ModelArguments
from halo.data.chat_render import render_chat_template
from halo.data.conversation import chat_template_kwargs, reject_image_content, template_column_kwargs
from halo.data.jinja_render_worker import worker_source_digest
from halo.data.pipeline.coordinated_map import (
    coordinated_dataset_transform,
    coordinated_map,
    get_scratch_cache_dir,
    resolve_map_num_proc,
)
from halo.data.pipeline.map_cache_key import function_cache_id
from halo.data.pipeline.prompt_completion import (
    render_offline_grpo_split_from_spec,
    render_prompt_completions,
    render_prompt_completions_batch,
    resolve_offline_grpo_subprocess_spec,
)
from halo.data.pipeline.text_rows import prepare_generative_batch
from halo.data.render_columns import render_column_checks_across_ranks
from halo.data.vlm_detection import reject_image_columns
from halo.entrypoints.data_setup import load_script_datasets, log_script_dataset_examples
from halo.entrypoints.model_setup import (
    apply_prompt_completion_window,
    default_padded_attn_implementation,
    load_export_processor,
    load_model_and_tokenizer,
    log_model_info,
)
from halo.entrypoints.script import (
    ScriptContext,
    configure_balancing_and_build_callbacks,
    distributed_trainer_kwargs,
    init_training_script,
    parse_script_args,
    run_trainer,
    with_distributed_teardown,
)
from halo.model_loading.parallel.frozen_models import load_frozen_reference_model
from halo.model_loading.parallel.peft_setup import configure_adapter_training, wraps_in_peft_model
from halo.runtime.collectives import barrier
from halo.runtime.consensus import rank_consensus
from halo.trainers.grpo.offline.offline_rules import reject_unsupported_reference_input
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer


def render_offline_grpo_row(row, tokenizer, tools_field: str | None, reasoning_effort_field: str | None):
    reject_image_content(row["prompt"], "offline GRPO field 'prompt'")
    for completion in row["completions"]:
        reject_image_content(completion, "offline GRPO field 'completions'")
    template_kwargs = chat_template_kwargs(
        row, interleaved_thinking=False, tools_field=tools_field, reasoning_effort_field=reasoning_effort_field
    )
    row["prompt"], row["completions"] = render_prompt_completions(
        partial(render_chat_template, tokenizer, **template_kwargs),
        row["prompt"],
        [("completions", completion) for completion in row["completions"]],
    )
    return row


def render_offline_grpo_batch(batch, tokenizer, tools_field: str | None, reasoning_effort_field: str | None):
    n_rows = len(batch["prompt"])
    if n_rows == 0:
        return {"prompt": [], "completions": []}
    prompts = batch["prompt"]
    completions_col = batch["completions"]
    for prompt, completions in zip(prompts, completions_col, strict=True):
        reject_image_content(prompt, "offline GRPO field 'prompt'")
        for completion in completions:
            reject_image_content(completion, "offline GRPO field 'completions'")
    comp_groups = [[("completions", comp) for comp in completions] for completions in completions_col]
    template_kwargs_list = None
    if tools_field or reasoning_effort_field:
        batch_keys = tuple(batch.keys())
        template_kwargs_list = [
            chat_template_kwargs(
                {k: batch[k][idx] for k in batch_keys},
                interleaved_thinking=False,
                tools_field=tools_field,
                reasoning_effort_field=reasoning_effort_field,
            )
            for idx in range(n_rows)
        ]
    prompt_texts, completion_texts = render_prompt_completions_batch(
        tokenizer, prompts, comp_groups, template_kwargs_list=template_kwargs_list
    )
    return {"prompt": prompt_texts, "completions": completion_texts}


def _load_kl_reference(
    args,
    context: ScriptContext,
    offline_grpo_config: OfflineGRPOConfig,
    model_config: ModelArguments,
    *,
    policy,
    tokenizer,
    peft_config,
    attn_default: str | None,
):
    """The frozen KL reference the trainer cannot derive from ``policy``, or ``None``. Full fine-tuning sweeps raw
    run-start scores once; only native expert LoRA needs a live, unadapted base, loaded from the configured model, not
    a trained resume checkpoint."""
    if not OfflineGRPOTrainer.requires_ref_model(policy, offline_grpo_config, context.parallelism_config, peft_config):
        return None
    return load_frozen_reference_model(
        args,
        model_config,
        offline_grpo_config,
        tokenizer,
        model_config.model_name_or_path,
        is_vlm=False,
        reset_sinks=args.reset_sinks,
        attn_default=attn_default,
    )


def main():
    args, offline_grpo_config, model_config, dist_args = parse_script_args(
        OfflineGRPOScriptArguments, OfflineGRPOConfig, ModelArguments, ParallelismArguments
    )

    context = init_training_script(
        args,
        offline_grpo_config,
        model_config,
        dist_args,
        script_prefix="offline-grpo",
        trainer_cls=OfflineGRPOTrainer,
    )
    parallelism_config = context.parallelism_config

    ds, dataset_presharded = load_script_datasets(
        args,
        parallelism_config,
        conversation_field="prompt",
    )
    with render_column_checks_across_ranks(str(args.dataset), sharded=dataset_presharded):
        reject_image_columns(ds, "Offline GRPO")
    # The trainer refuses the same splits at construction; checked here, before the model load.
    reject_unsupported_reference_input(
        ds["train"],
        ds["test"],
        active=OfflineGRPOTrainer.sweeps_run_start_reference(
            model_config.model_name_or_path,
            offline_grpo_config.kl_beta,
            parallelism_config,
            peft=wraps_in_peft_model(model_config),
        ),
        presharded=dataset_presharded,
    )

    # Padded batches: the CP collator right-pads full rows, the non-CP layout left-pads prompts.
    requested_attn = default_padded_attn_implementation(
        model_config, sinks_reset=args.reset_sinks, context_parallel=parallelism_config.is_cp_mode
    )
    model, tokenizer = load_model_and_tokenizer(
        context, offline_grpo_config, model_config, args, attn_default=requested_attn
    )

    # Both budgets are truncation caps here, and either may be null ("no cap"), so the tokenizer is
    # pinned only when they jointly bound the sequence.
    tokenizer, _ = apply_prompt_completion_window(
        args,
        model,
        tokenizer,
        max_prompt_length=offline_grpo_config.max_prompt_length,
        max_completion_length=offline_grpo_config.max_completion_length,
    )

    peft_config = configure_adapter_training(args, model, model_config, "CAUSAL_LM")

    ref_model = _load_kl_reference(
        args,
        context,
        offline_grpo_config,
        model_config,
        policy=model,
        tokenizer=tokenizer,
        peft_config=peft_config,
        attn_default=requested_attn,
    )

    log_model_info(model, tokenizer)

    map_kwargs = {"num_proc": resolve_map_num_proc(offline_grpo_config.dataset_num_proc)}
    tpl_kwargs = template_column_kwargs(args)

    def _render_split(split_name: str, split_ds, spec):
        if split_ds is None:
            return None
        if spec is not None:
            _, template_str, special_tokens, _ = spec
            cache_extras = {
                "split": split_name,
                "tokenizer": tokenizer,
                "chat_template": template_str,
                "special_tokens": special_tokens,
                "render_fn": function_cache_id(render_offline_grpo_split_from_spec),
                "worker_digest": worker_source_digest(),
            }
            return coordinated_dataset_transform(
                split_ds,
                lambda s=split_ds, sp=spec: render_offline_grpo_split_from_spec(
                    s, tokenizer, sp, scratch_dir=get_scratch_cache_dir()
                ),
                f"offline_grpo_render_{split_name}",
                cache_extras,
            )
        return coordinated_map(
            split_ds,
            partial(render_offline_grpo_batch, tokenizer=tokenizer, **tpl_kwargs),
            desc="Applying chat templates",
            batched=True,
            **map_kwargs,
        )

    sub_specs = (
        {
            split_name: (
                resolve_offline_grpo_subprocess_spec(
                    split_ds, tokenizer, num_workers=map_kwargs["num_proc"], **tpl_kwargs
                )
                if split_ds is not None
                else None
            )
            for split_name, split_ds in ds.items()
        }
        if not dataset_presharded
        else {}
    )
    agreed_specs = {
        split_name: (sub_specs[split_name] if rank_consensus(sub_specs[split_name] is not None).all_ok else None)
        for split_name in sorted(sub_specs)
    }
    if any(spec is not None for spec in agreed_specs.values()):
        ds_processed = {
            split_name: _render_split(split_name, split_ds, agreed_specs.get(split_name))
            for split_name, split_ds in ds.items()
        }
    else:
        ds_processed = coordinated_map(
            ds,
            partial(render_offline_grpo_batch, tokenizer=tokenizer, **tpl_kwargs),
            desc="Applying chat templates",
            batched=True,
            **map_kwargs,
        )

    # Only when the callback will consume it: the prep tokenizes the whole test split.
    generate_dataset = (
        coordinated_map(
            ds["test"],
            partial(
                prepare_generative_batch,
                tokenizer=tokenizer,
                max_length=offline_grpo_config.max_prompt_length,
                **template_column_kwargs(args),
            ),
            desc="Preparing generation dataset",
            batched=True,
            **map_kwargs,
        )
        if args.generate_eval_examples
        else None
    )

    train_dataset = ds_processed["train"]
    eval_dataset = ds_processed["test"]

    log_script_dataset_examples(
        {"train": train_dataset, "test": eval_dataset, "generate": generate_dataset},
        tokenizer,
        args,
        offline_grpo_config,
    )

    callbacks = configure_balancing_and_build_callbacks(
        args,
        offline_grpo_config,
        model,
        context,
        generate_callback=GenerateExamplesCallback.from_config(args, offline_grpo_config, generate_dataset, tokenizer),
    )

    barrier()

    will_save = str(getattr(offline_grpo_config, "save_strategy", "no")).lower() not in (
        "no",
        "savestrategy.no",
    ) or bool(getattr(offline_grpo_config, "push_to_hub", False))
    export_processor = load_export_processor(model_config, args, tokenizer) if will_save else None
    trainer = OfflineGRPOTrainer(
        model=model,
        args=offline_grpo_config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
        ref_model=ref_model,
        callbacks=callbacks,
        resume_checkpoint=context.resume_checkpoint,
        **distributed_trainer_kwargs(args, parallelism_config, dataset_presharded=dataset_presharded),
    )
    trainer.export_processing_class = export_processor
    run_trainer(trainer, context, method_name="Offline GRPO")


if __name__ == "__main__":
    with_distributed_teardown(main)()
