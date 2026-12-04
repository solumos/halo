#!/usr/bin/env python
"""Verify lockstep frozen FSDP2 sharding across all pre-disqualifier regimes on 2+ CUDA ranks.

Exercises ``apply_fsdp2_per_layer(..., shard_frozen=True, min_frozen_numel=1)`` on dense Qwen3 LoRA without manual
``enable_scoped_gradient_checkpointing`` so ``ensure_recompute_scopes`` is genuinely tested:
1. Dense reentrant GC: ``embed_tokens`` + per-layer LoRA ``base_layer``s are DTensors, ``lm_head`` stays in root group,
   at most ONE frozen ``base_layer`` group is unsharded at a time during recompute, exact grad parity, all resharded.
2. Reentrant GC + interleaved ``no_grad()``/``disable_adapter()`` AND bare ``disable_adapter()`` (no ``no_grad``).
3. No GC + interleaved ``no_grad()``/``disable_adapter()`` reference pass before backward (zero UAF, all resharded).
4. Non-reentrant GC + interleaved ``no_grad()``/``disable_adapter()`` reference pass before backward.
5. Tied embeddings (``tie_word_embeddings=True``) are never split under ``shard_frozen=True``.
"""

import torch
import torch.distributed as dist
from peft import LoraConfig, get_peft_model
from torch.distributed.fsdp import FSDPModule
from torch.distributed.tensor import DTensor
from transformers import AutoConfig, AutoModelForCausalLM

from halo.distributed.fsdp import (
    IdentityParamSet,
    apply_fsdp2_per_layer,
    fsdp2_param_groups,
    mixed_precision_policy,
    reject_unfinished_fsdp2_backward,
)
from halo.distributed.mesh import build_dp_mesh
from halo.models.introspection.unwrapping import base_transformers_model
from tests.common.harness import gpu_test_main
from tests.common.models import TINY_QWEN3_CONFIG
from tests.common.rank_log import log

SEED = 42
BATCH = 2
SEQ_LEN = 16
NUM_LAYERS = 3
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj"]
GRAD_REL_TOL = 2e-2


def _build_lora_model(*, tie_word_embeddings: bool, gc_mode: str):
    torch.manual_seed(SEED)
    cfg = AutoConfig.for_model(
        "qwen3",
        **{**TINY_QWEN3_CONFIG, "tie_word_embeddings": tie_word_embeddings, "num_hidden_layers": NUM_LAYERS},
    )
    model = AutoModelForCausalLM.from_config(cfg).cuda().to(torch.bfloat16)
    model.train()
    if gc_mode != "off":
        # Stock HF gradient_checkpointing_enable (not enable_scoped_gradient_checkpointing) to prove
        # _shard_frozen_submodules installs recompute scopes on dense models too.
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": gc_mode == "reentrant"})
    torch.manual_seed(SEED + 1)
    lora_cfg = LoraConfig(r=4, lora_alpha=8, target_modules=LORA_TARGETS, init_lora_weights=False)
    model = get_peft_model(model, lora_cfg)
    if gc_mode != "off":
        model.enable_input_require_grads()
    return model


def _wrap_lockstep(model, dp_mesh):
    policy = mixed_precision_policy(torch.bfloat16, fp32_reduce=True, cast_forward_inputs=True)
    return apply_fsdp2_per_layer(
        model,
        dp_mesh,
        policy,
        reshard_after_forward=False,
        ignored_params=IdentityParamSet(),
        shard_frozen=True,
        min_frozen_numel=1,
    )


def _lora_grads(model) -> dict[str, torch.Tensor]:
    out = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        assert param.grad is not None, f"missing gradient for {name}"
        grad = param.grad.full_tensor() if isinstance(param.grad, DTensor) else param.grad
        out[name] = grad.detach().float().clone()
    return out


def _max_rel_err(ref: dict[str, torch.Tensor], got: dict[str, torch.Tensor]) -> float:
    assert set(ref) == set(got), f"grad keys differ: {set(ref) ^ set(got)}"
    worst = 0.0
    for name in ref:
        diff = (ref[name] - got[name]).abs().max().item()
        denom = max(ref[name].abs().max().item(), 1e-6)
        worst = max(worst, diff / denom)
    return worst


def _frozen_base_groups(model):
    inner = base_transformers_model(model)
    seen = {}
    for layer in inner.model.layers:
        for sub in layer.modules():
            base = getattr(sub, "base_layer", None)
            if isinstance(base, FSDPModule):
                group = base._get_fsdp_state()._fsdp_param_group
                if group is not None:
                    seen[id(group)] = group
    return list(seen.values())


def _assert_sharding_layout(model) -> tuple[bool, bool, bool]:
    inner = base_transformers_model(model)
    embed = inner.get_input_embeddings()
    head = inner.get_output_embeddings()
    embed_sharded = isinstance(embed, FSDPModule) and isinstance(embed.weight, DTensor)
    # lm_head must NOT be split into its own FSDPModule (upstream Liger / HeadProjector / MTP / VLM safety).
    head_in_root = not isinstance(head, FSDPModule)
    base_groups = _frozen_base_groups(model)
    base_sharded = len(base_groups) == NUM_LAYERS
    return embed_sharded, head_in_root, base_sharded


def _all_frozen_resharded(model) -> bool:
    for group in fsdp2_param_groups(model):
        if (
            group.post_forward_mesh_info is not None
            and not any(p.sharded_param.requires_grad for p in group.fsdp_params)
            and group.is_unsharded
        ):
            return False
    return True


def _run_lora_regime(
    ids: torch.Tensor,
    dp_mesh,
    *,
    gc_mode: str,
    reference_pass: bool,
    bare_disable_adapter: bool = False,
    check_recompute_bound: bool = False,
) -> dict[str, bool | float | int]:
    ref = _build_lora_model(tie_word_embeddings=False, gc_mode=gc_mode)
    ref_loss = ref(input_ids=ids, labels=ids).loss
    if reference_pass:
        with torch.no_grad(), ref.disable_adapter():
            _ = ref(input_ids=ids).logits
    ref_loss.backward()
    ref_grads = _lora_grads(ref)
    del ref
    torch.cuda.empty_cache()

    model = _build_lora_model(tie_word_embeddings=False, gc_mode=gc_mode)
    _wrap_lockstep(model, dp_mesh)
    embed_sharded, head_in_root, base_sharded = _assert_sharding_layout(model)
    base_groups = _frozen_base_groups(model)

    peak_unsharded_in_recompute = 0
    handles = []
    if check_recompute_bound:
        inner = base_transformers_model(model)

        def _sample(_mod, _args, _out):
            nonlocal peak_unsharded_in_recompute
            if torch.is_grad_enabled():
                count = sum(1 for g in base_groups if g.is_unsharded)
                peak_unsharded_in_recompute = max(peak_unsharded_in_recompute, count)

        for layer in inner.model.layers:
            handles.append(layer.self_attn.register_forward_hook(_sample))

    # Standalone bare disable_adapter() (without no_grad()) must not leak pinned groups.
    bare_resharded = True
    if bare_disable_adapter:
        with model.disable_adapter():
            _ = model(input_ids=ids).logits
        bare_resharded = _all_frozen_resharded(model)

    loss = model(input_ids=ids, labels=ids).loss
    if reference_pass:
        with torch.no_grad(), model.disable_adapter():
            ref_logits = model(input_ids=ids).logits
        assert torch.isfinite(ref_logits).all(), "non-finite reference pass logits"
    loss.backward()
    for handle in handles:
        handle.remove()

    reject_unfinished_fsdp2_backward(fsdp2_param_groups(model))
    got_grads = _lora_grads(model)
    err = _max_rel_err(ref_grads, got_grads)
    resharded = _all_frozen_resharded(model)

    del model
    torch.cuda.empty_cache()
    return {
        "sharded": embed_sharded and head_in_root and base_sharded,
        "parity": err <= GRAD_REL_TOL,
        "resharded": resharded and bare_resharded,
        "peak_recompute": peak_unsharded_in_recompute,
        "err": err,
    }


def _run_tied_check(ids: torch.Tensor, dp_mesh) -> bool:
    model = _build_lora_model(tie_word_embeddings=True, gc_mode="reentrant")
    inner = base_transformers_model(model)
    tied_before = inner.get_input_embeddings().weight is inner.get_output_embeddings().weight
    _wrap_lockstep(model, dp_mesh)
    tied_after = inner.get_input_embeddings().weight is inner.get_output_embeddings().weight
    loss = model(input_ids=ids, labels=ids).loss
    loss.backward()
    reject_unfinished_fsdp2_backward(fsdp2_param_groups(model))
    del model
    torch.cuda.empty_cache()
    return tied_before and tied_after


def run(ctx):
    dp_mesh = build_dp_mesh(ctx.world_size)
    torch.manual_seed(SEED)
    ids = torch.randint(0, TINY_QWEN3_CONFIG["vocab_size"], (BATCH, SEQ_LEN), device="cuda")
    dist.broadcast(ids, src=0)

    r_reentrant = _run_lora_regime(
        ids,
        dp_mesh,
        gc_mode="reentrant",
        reference_pass=True,
        bare_disable_adapter=True,
        check_recompute_bound=True,
    )
    r_nogc_ref = _run_lora_regime(ids, dp_mesh, gc_mode="off", reference_pass=True, bare_disable_adapter=True)
    r_nonre_ref = _run_lora_regime(ids, dp_mesh, gc_mode="nonreentrant", reference_pass=True)
    tied_ok = _run_tied_check(ids, dp_mesh)

    checks = {
        "reentrant_gc_layout_ok": bool(r_reentrant["sharded"]),
        "reentrant_gc_grad_parity": bool(r_reentrant["parity"]),
        "reentrant_gc_resharded": bool(r_reentrant["resharded"]),
        # Non-vacuous core invariant: across 3 layers, at most 1 frozen base_layer group is gathered during recompute.
        "reentrant_gc_at_most_one_layer_gathered": r_reentrant["peak_recompute"] == 1,
        "nogc_ref_pass_layout_ok": bool(r_nogc_ref["sharded"]),
        "nogc_ref_pass_grad_parity": bool(r_nogc_ref["parity"]),
        "nogc_ref_pass_resharded": bool(r_nogc_ref["resharded"]),
        "nonreentrant_ref_pass_layout_ok": bool(r_nonre_ref["sharded"]),
        "nonreentrant_ref_pass_grad_parity": bool(r_nonre_ref["parity"]),
        "nonreentrant_ref_pass_resharded": bool(r_nonre_ref["resharded"]),
        "tied_embeddings_preserved": tied_ok,
    }

    log(f"\n{'=' * 70}\nFSDP2 LOCKSTEP FROZEN SHARDING (world_size={ctx.world_size})\n{'=' * 70}")
    log(
        f"  reentrant GC + ref err={r_reentrant['err']:.5f}  "
        f"peak_gathered={r_reentrant['peak_recompute']}/{NUM_LAYERS}  resharded={r_reentrant['resharded']}"
    )
    log(f"  no-GC + ref err={r_nogc_ref['err']:.5f}  resharded={r_nogc_ref['resharded']}")
    log(f"  non-reentrant + ref err={r_nonre_ref['err']:.5f}  resharded={r_nonre_ref['resharded']}")
    log(f"  tied preserved={tied_ok}")

    return {"checks": checks}


main = gpu_test_main(min_world_size=2, prefix="fsdp2_lockstep_frozen_sharding", partial_state=False)(run)

if __name__ == "__main__":
    main()
