#!/usr/bin/env python
"""Verify lockstep frozen FSDP2 sharding across all 5 pre-disqualifier regimes on 2+ CUDA ranks.

Exercises ``apply_fsdp2_per_layer(..., shard_frozen=True, min_frozen_numel=1)`` so tiny test models genuinely shard
``embed_tokens``, ``lm_head``, and per-layer LoRA ``base_layer`` weights into DTensors:
1. LoRA + reentrant GC: DTensor sharding active, exact grad parity, every frozen group resharded after backward.
2. LoRA + no GC + interleaved ``no_grad()``/``disable_adapter()`` reference pass before backward (zero UAF).
3. LoRA + non-reentrant GC + interleaved ``no_grad()``/``disable_adapter()`` reference pass before backward.
4. Tied embeddings (``tie_word_embeddings=True``) are never split under ``shard_frozen=True``.
5. Direct ``lm_head.weight`` reads via CUDA ``fused_head_ce_sum`` and unfused ``head_token_ce_sum(..., fused=False)``.
"""

import torch
import torch.distributed as dist
from peft import LoraConfig, get_peft_model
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
from halo.model_loading.liger.cross_entropy import fused_head_loss, head_token_ce_sum
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from halo.models.introspection.module_tree import base_transformers_model
from tests.common.harness import gpu_test_main
from tests.common.models import TINY_QWEN3_CONFIG
from tests.common.rank_log import log

SEED = 42
BATCH = 2
SEQ_LEN = 16
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj"]
GRAD_REL_TOL = 2e-2


def _build_lora_model(*, tie_word_embeddings: bool, gc_mode: str):
    torch.manual_seed(SEED)
    cfg = AutoConfig.for_model(
        "qwen3",
        **{**TINY_QWEN3_CONFIG, "tie_word_embeddings": tie_word_embeddings, "num_hidden_layers": 3},
    )
    model = AutoModelForCausalLM.from_config(cfg).cuda().to(torch.bfloat16)
    model.train()
    if gc_mode != "off":
        enable_scoped_gradient_checkpointing(
            model, gradient_checkpointing_kwargs={"use_reentrant": gc_mode == "reentrant"}
        )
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


def _assert_frozen_sharded(model) -> tuple[bool, bool, bool]:
    inner = base_transformers_model(model)
    embed_sharded = isinstance(inner.get_input_embeddings().weight, DTensor)
    head_sharded = isinstance(inner.get_output_embeddings().weight, DTensor)
    base_weights = [
        sub.base_layer.weight
        for sub in inner.modules()
        if getattr(sub, "base_layer", None) is not None and isinstance(sub.base_layer, torch.nn.Linear)
    ]
    base_sharded = bool(base_weights) and all(isinstance(w, DTensor) for w in base_weights)
    return embed_sharded, head_sharded, base_sharded


def _all_frozen_resharded(model) -> bool:
    for group in fsdp2_param_groups(model):
        if (
            group.post_forward_mesh_info is not None
            and not any(p.sharded_param.requires_grad for p in group.fsdp_params)
            and group.is_unsharded
        ):
            return False
    return True


def _run_lora_regime(ids: torch.Tensor, dp_mesh, *, gc_mode: str, reference_pass: bool) -> dict[str, bool | float]:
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
    embed_sharded, head_sharded, base_sharded = _assert_frozen_sharded(model)

    loss = model(input_ids=ids, labels=ids).loss
    if reference_pass:
        with torch.no_grad(), model.disable_adapter():
            ref_logits = model(input_ids=ids).logits
        assert torch.isfinite(ref_logits).all(), "non-finite reference pass logits"
    loss.backward()
    reject_unfinished_fsdp2_backward(fsdp2_param_groups(model))
    got_grads = _lora_grads(model)
    err = _max_rel_err(ref_grads, got_grads)
    resharded = _all_frozen_resharded(model)

    del model
    torch.cuda.empty_cache()
    return {
        "sharded": embed_sharded and head_sharded and base_sharded,
        "parity": err <= GRAD_REL_TOL,
        "resharded": resharded,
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


def _run_head_loss_checks(dp_mesh) -> tuple[bool, bool, float, float]:
    torch.manual_seed(SEED + 7)
    hidden_ref = torch.randn(BATCH * SEQ_LEN, TINY_QWEN3_CONFIG["hidden_size"], device="cuda", dtype=torch.bfloat16)
    targets = torch.randint(0, TINY_QWEN3_CONFIG["vocab_size"], (BATCH * SEQ_LEN,), device="cuda")
    dist.broadcast(hidden_ref, src=0)
    dist.broadcast(targets, src=0)

    ref = _build_lora_model(tie_word_embeddings=False, gc_mode="off")
    sharded = _build_lora_model(tie_word_embeddings=False, gc_mode="off")
    _wrap_lockstep(sharded, dp_mesh)

    # 1. Direct CUDA fused_head_ce_sum on a sharded frozen lm_head.
    h_ref = hidden_ref.clone().requires_grad_(True)
    h_got = hidden_ref.clone().requires_grad_(True)
    ref_fused, _ = fused_head_loss(ref)(h_ref, targets, frozen_head=True)
    got_fused, _ = fused_head_loss(sharded)(h_got, targets, frozen_head=True)
    ref_fused.backward()
    got_fused.backward()
    fused_err = (h_ref.grad.float() - h_got.grad.float()).abs().max().item() / max(
        h_ref.grad.float().abs().max().item(), 1e-6
    )
    head_group = base_transformers_model(sharded).get_output_embeddings()._get_fsdp_state()._fsdp_param_group
    fused_ok = (
        abs(ref_fused.item() - got_fused.item()) / max(abs(ref_fused.item()), 1e-6) <= GRAD_REL_TOL
        and fused_err <= GRAD_REL_TOL
        and not head_group.is_unsharded
    )

    # 2. Unfused chunk_ce via head_token_ce_sum(..., fused=False) on the same sharded frozen lm_head.
    h_ref2 = hidden_ref.clone().requires_grad_(True)
    h_got2 = hidden_ref.clone().requires_grad_(True)
    ref_chunk = head_token_ce_sum(ref, fused=False)(h_ref2, targets, frozen_head=True)
    got_chunk = head_token_ce_sum(sharded, fused=False)(h_got2, targets, frozen_head=True)
    ref_chunk.backward()
    got_chunk.backward()
    chunk_err = (h_ref2.grad.float() - h_got2.grad.float()).abs().max().item() / max(
        h_ref2.grad.float().abs().max().item(), 1e-6
    )
    chunk_ok = (
        abs(ref_chunk.item() - got_chunk.item()) / max(abs(ref_chunk.item()), 1e-6) <= GRAD_REL_TOL
        and chunk_err <= GRAD_REL_TOL
    )

    del ref, sharded
    torch.cuda.empty_cache()
    return fused_ok, chunk_ok, fused_err, chunk_err


def run(ctx):
    dp_mesh = build_dp_mesh(ctx.world_size)
    torch.manual_seed(SEED)
    ids = torch.randint(0, TINY_QWEN3_CONFIG["vocab_size"], (BATCH, SEQ_LEN), device="cuda")
    dist.broadcast(ids, src=0)

    r_reentrant = _run_lora_regime(ids, dp_mesh, gc_mode="reentrant", reference_pass=False)
    r_nogc_ref = _run_lora_regime(ids, dp_mesh, gc_mode="off", reference_pass=True)
    r_nonre_ref = _run_lora_regime(ids, dp_mesh, gc_mode="nonreentrant", reference_pass=True)
    tied_ok = _run_tied_check(ids, dp_mesh)
    fused_ok, chunk_ok, fused_err, chunk_err = _run_head_loss_checks(dp_mesh)

    checks = {
        "reentrant_gc_sharded": bool(r_reentrant["sharded"]),
        "reentrant_gc_grad_parity": bool(r_reentrant["parity"]),
        "reentrant_gc_resharded": bool(r_reentrant["resharded"]),
        "nogc_ref_pass_sharded": bool(r_nogc_ref["sharded"]),
        "nogc_ref_pass_grad_parity": bool(r_nogc_ref["parity"]),
        "nogc_ref_pass_resharded": bool(r_nogc_ref["resharded"]),
        "nonreentrant_ref_pass_sharded": bool(r_nonre_ref["sharded"]),
        "nonreentrant_ref_pass_grad_parity": bool(r_nonre_ref["parity"]),
        "nonreentrant_ref_pass_resharded": bool(r_nonre_ref["resharded"]),
        "tied_embeddings_preserved": tied_ok,
        "fused_head_ce_sum_sharded_head": fused_ok,
        "chunk_ce_sharded_head": chunk_ok,
    }

    log(f"\n{'=' * 70}\nFSDP2 LOCKSTEP FROZEN SHARDING (world_size={ctx.world_size})\n{'=' * 70}")
    log(f"  reentrant GC err={r_reentrant['err']:.5f}  resharded={r_reentrant['resharded']}")
    log(f"  no-GC + ref err={r_nogc_ref['err']:.5f}  resharded={r_nogc_ref['resharded']}")
    log(f"  non-reentrant + ref err={r_nonre_ref['err']:.5f}  resharded={r_nonre_ref['resharded']}")
    log(f"  tied preserved={tied_ok}  fused_head err={fused_err:.5f}  chunk_ce err={chunk_err:.5f}")

    return {"checks": checks}


main = gpu_test_main(min_world_size=2, prefix="fsdp2_lockstep_frozen_sharding", partial_state=False)(run)

if __name__ == "__main__":
    main()
