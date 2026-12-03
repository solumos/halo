#!/usr/bin/env python
"""Two-GPU verification of P2-A on Muse Spark (EP=2 + DeepEP + LoRA + FSDP2 ZeRO-2 + reentrant GC + FLCE):
lockstep frozen-weight sharding (unused VLM towers stay sharded, embed/lm_head/self_attn base weights reshard cleanly
without racing DeepEP) and Pass-1 frozen-expert activation retention (zero Pass-2 grouped_mm calls, exact grad parity)."""

from __future__ import annotations

import contextlib
import os

import torch
import torch.nn.functional as F
from peft import LoraConfig, inject_adapter_in_model
from torch.distributed.fsdp import FSDPModule

from halo.distributed.expert_parallel.config import EPConfig
from halo.distributed.expert_parallel.deepep.dispatcher import destroy_all_dispatchers
from halo.distributed.expert_parallel.moe_layer.layer import named_ep_layers
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.distributed.fsdp import (
    IdentityParamSet,
    apply_fsdp2_per_layer,
    complete_fsdp2_post_backward,
    fsdp2_param_groups,
    mixed_precision_policy,
    reject_unfinished_fsdp2_backward,
    reshard_fsdp2_modules,
)
from halo.distributed.mesh import build_dp_mesh
from halo.model_loading.liger.family_specs import LIGER_FAMILY_SPECS
from halo.model_loading.liger.fused_modules import apply_fused_modules_to_model
from halo.models.families.muse_spark import apply_muse_spark_patches, warm_muse_spark
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err
from tests.common.tiny_models import TINY_MOE_VLM_FAMILIES, tiny_family_model

EP_SIZE = 2


@contextlib.contextmanager
def _env(overrides: dict[str, str]):
    previous = {k: os.environ.get(k) for k in overrides}
    os.environ.update(overrides)
    try:
        yield
    finally:
        for k, v in previous.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _build_muse_spark_ep2_lora(
    device: torch.device,
    *,
    shard_frozen: bool,
    min_frozen_numel: int = 1,
):
    torch.manual_seed(41)
    model = tiny_family_model(TINY_MOE_VLM_FAMILIES["muse_spark"]).to(device=device, dtype=torch.bfloat16)
    spec = next(s for s in LIGER_FAMILY_SPECS if "muse_spark" in s.model_types)
    apply_fused_modules_to_model(model, spec, {"fused_linear_cross_entropy": True})
    ep_cfg = EPConfig(
        ep_size=EP_SIZE,
        stage_world_size=EP_SIZE,
        nvlink_domain_size=EP_SIZE,
        experts_fsdp_managed=False,
        fp32_router=True,
    )
    model = apply_ep_layers(model, ep_cfg)
    lora_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.0,
        target_modules=r".*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj|gate_proj)",
    )
    model = inject_adapter_in_model(lora_cfg, model).to(device=device, dtype=torch.bfloat16)
    for name, param in model.named_parameters():
        is_lora = "lora_" in name
        param.requires_grad_(is_lora)
        if is_lora and "lora_B" in name:
            with torch.no_grad():
                param.normal_(std=0.05)

    ep_params = [p for _, layer in named_ep_layers(model) for p in layer.parameters()]
    dp_mesh = build_dp_mesh(EP_SIZE)
    mp_policy = mixed_precision_policy(torch.bfloat16, fp32_reduce=True, cast_forward_inputs=True)
    apply_fsdp2_per_layer(
        model,
        dp_mesh,
        mp_policy,
        reshard_after_forward=False,
        ignored_params=IdentityParamSet(ep_params),
        shard_frozen=shard_frozen,
        min_frozen_numel=min_frozen_numel,
    )
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
    warm_muse_spark(model)
    return model.train()


def _step_and_collect(model, input_ids: torch.Tensor, labels: torch.Tensor):
    model.zero_grad()
    out = model(input_ids=input_ids, labels=labels)
    out.loss.backward()
    groups = fsdp2_param_groups(model)
    complete_fsdp2_post_backward(groups)
    reject_unfinished_fsdp2_backward(groups)
    grads = {
        name: param.grad.to_local().detach().clone()
        if hasattr(param.grad, "to_local")
        else param.grad.detach().clone()
        for name, param in model.named_parameters()
        if param.requires_grad and param.grad is not None
    }
    return out.loss.detach().clone(), grads


def _check_frozen_shard_parity_and_state(ctx):
    device = torch.device(f"cuda:{ctx.local_rank}")
    torch.manual_seed(100 + ctx.rank)
    input_ids = torch.randint(0, 64, (2, 24), device=device)
    labels = input_ids.clone()
    labels[:, :4] = -100

    with _env({"HALO_EP_RETAIN_ACTIVATIONS": "0"}):
        ref_model = _build_muse_spark_ep2_lora(device, shard_frozen=False)
        opt_model = _build_muse_spark_ep2_lora(device, shard_frozen=True, min_frozen_numel=1)

        assert isinstance(opt_model.model.vision_tower, FSDPModule)
        assert isinstance(opt_model.model.audio_tower, FSDPModule)
        assert isinstance(opt_model.model.language_model.embed_tokens, FSDPModule)
        assert isinstance(opt_model.lm_head, FSDPModule)
        layer0_q_base = opt_model.model.language_model.layers[0].self_attn.q_proj.base_layer
        assert isinstance(layer0_q_base, FSDPModule)

        # Track whether unused vision_tower / audio_tower are ever unsharded during a text-only step.
        vt_group = opt_model.model.vision_tower._get_fsdp_state()._fsdp_param_group
        at_group = opt_model.model.audio_tower._get_fsdp_state()._fsdp_param_group
        orig_vt_unshard = vt_group.unshard
        orig_at_unshard = at_group.unshard
        tower_unshards = [0]

        def _count_vt(*args, **kwargs):
            tower_unshards[0] += 1
            return orig_vt_unshard(*args, **kwargs)

        def _count_at(*args, **kwargs):
            tower_unshards[0] += 1
            return orig_at_unshard(*args, **kwargs)

        vt_group.unshard = _count_vt
        at_group.unshard = _count_at
        try:
            ref_loss, ref_grads = _step_and_collect(ref_model, input_ids, labels)
            opt_loss, opt_grads = _step_and_collect(opt_model, input_ids, labels)
        finally:
            vt_group.unshard = orig_vt_unshard
            at_group.unshard = orig_at_unshard

        assert tower_unshards[0] == 0, f"unused VLM towers were unsharded {tower_unshards[0]} times on text-only batch"
        assert not opt_model.model.language_model.embed_tokens._get_fsdp_state()._fsdp_param_group.is_unsharded
        assert not opt_model.lm_head._get_fsdp_state()._fsdp_param_group.is_unsharded
        assert not layer0_q_base._get_fsdp_state()._fsdp_param_group.is_unsharded

        torch.testing.assert_close(opt_loss.float(), ref_loss.float(), rtol=2e-3, atol=2e-3)
        assert opt_grads.keys() == ref_grads.keys() and len(opt_grads) > 0
        for name, ref_g in ref_grads.items():
            if ref_g.norm() > 0:
                err = fro_rel_err(opt_grads[name], ref_g)
                assert err < 2e-2, f"frozen-shard grad mismatch on {name}: {err:.3e}"

        # Export path: reshard + state_dict succeeds cleanly.
        reshard_fsdp2_modules(opt_model)
        assert len(opt_model.state_dict()) > 0


def _check_ep2_moe_retain_parity(ctx):
    device = torch.device(f"cuda:{ctx.local_rank}")
    torch.manual_seed(200 + ctx.rank)
    input_ids = torch.randint(0, 64, (2, 24), device=device)
    labels = input_ids.clone()
    labels[:, :4] = -100

    base_model = _build_muse_spark_ep2_lora(device, shard_frozen=True, min_frozen_numel=1)
    # Warm DeepEP + expert kernels once before counting grouped_mm calls.
    with _env({"HALO_EP_RETAIN_ACTIVATIONS": "0"}):
        _step_and_collect(base_model, input_ids, labels)

    def _measure(retain: str):
        orig_gmm = F.grouped_mm
        calls = [0]

        def _counting(*args, **kwargs):
            calls[0] += 1
            return orig_gmm(*args, **kwargs)

        with _env({"HALO_EP_RETAIN_ACTIVATIONS": retain, "HALO_EP_RETAIN_RESERVE_GIB": "0"}):
            F.grouped_mm = _counting
            try:
                loss, grads = _step_and_collect(base_model, input_ids, labels)
            finally:
                F.grouped_mm = orig_gmm
        return loss, grads, calls[0]

    ref_loss, ref_grads, ref_calls = _measure("0")
    ret_loss, ret_grads, ret_calls = _measure("1")

    # Retained Pass 2 skips 2 grouped_mm calls per MoE layer (ref=6/layer vs ret=4/layer).
    assert ret_calls < ref_calls, f"expected fewer grouped_mm calls with retention ({ret_calls} vs {ref_calls})"
    assert torch.equal(ret_loss, ref_loss), f"loss mismatch: {ret_loss.item()} vs {ref_loss.item()}"
    assert ret_grads.keys() == ref_grads.keys() and len(ret_grads) > 0
    for name, ref_g in ref_grads.items():
        assert torch.equal(ret_grads[name], ref_g), f"retained EP2 grad mismatch on {name}"


@gpu_test_main(exact_world_size=EP_SIZE, prefix="ep_frozen_shard_moe_retain", partial_state=False)
def run(ctx) -> dict:
    apply_muse_spark_patches()
    checks: dict[str, bool] = {}
    try:
        record_check(checks, "p2a_frozen_shard_lora_ep2", lambda: _check_frozen_shard_parity_and_state(ctx))
        record_check(checks, "p2a_ep2_moe_retain_exact", lambda: _check_ep2_moe_retain_parity(ctx))
    finally:
        destroy_all_dispatchers()
    return {"checks": checks}


if __name__ == "__main__":
    run()
