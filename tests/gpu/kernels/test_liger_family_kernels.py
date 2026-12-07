#!/usr/bin/env python
"""Every toolkit Liger family patch is numerically equivalent to the module it replaces, forward and backward.

The head layer runs first: the class swaps are process-global and irreversible, so a reference built after them would
not be the stock module. Cohere's ``logit_scale`` fold is exact only because ``(s·h) @ Wᵀ == s·(h @ Wᵀ)``. The gated
(GDN) norm's kernel is deliberately more precise than the eager module, so it is pinned to the function in fp64.
"""

import importlib
import inspect
import os
import time
from unittest.mock import patch

import torch
from liger_kernel.transformers.swiglu import LigerExperts
from transformers import AutoModelForCausalLM
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

from halo.distributed.expert_parallel.config import EPConfig
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.kernels.rms_norm import fused_rms_norm
from halo.model_loading.liger import cross_entropy as ce_mod
from halo.model_loading.liger.cross_entropy import (
    _SyncFreeFusedLinearCrossEntropy,
    liger_fused_linear_cross_entropy,
)
from halo.model_loading.liger.family_specs import LIGER_FAMILY_SPECS
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.ep_reference import compare_grad, ep_layers
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, TINY_INKLING2_TEXT
from tests.common.liger_appliers import liger_applier
from tests.common.models import (
    TINY_COHERE2_MOE_CONFIG,
    TINY_GLM4_MOE_LITE_CONFIG,
    TINY_NEMOTRON_H_CONFIG,
    TINY_QWEN35_MOE_CONFIG,
)
from tests.common.numerics import cos_sim, max_abs_rel_err, max_or_nan
from tests.common.rank_log import log

# Required before any cuBLAS call when _check_flce_single_pass_trained_head enables deterministic algorithms.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

SEED = 42
BATCH, SEQ, HIDDEN, INTERMEDIATE, HEAD_DIM = 2, 64, 256, 512, 128
NORM_EPS = 1e-5

# A production GDN plane (8192 tokens x 32 value heads), plus small 4-D and flattened 2-D forms: the kernel must reduce
# over the last dim in all three.
GATED_NORM_SHAPES = ((1, 8192, 32, HEAD_DIM), (BATCH, SEQ, 4, HEAD_DIM), (BATCH * SEQ, HEAD_DIM))

# Liger reduces in fp32 and stores in the input dtype like the eager modules, so the residual is ~1 ULP of storage,
# plus the fused GLU's own budget (the same 5e-2 `tests/gpu/kernels/test_fused_glu.py` pins for bf16).
TOL_FP32 = 1e-4
TOL_BF16 = 3e-2
TOL_GLU_BF16 = 5e-2
# Pinned against the function: fla keeps reduction, weight multiply and gate in fp32 while the Qwen modules round the
# normalized activation to storage first, so fused cannot agree with eager past bf16 rounding. Worst measured:
# fused-vs-oracle 3.3e-3 (dx), fused/eager error ratio 0.37-1.00; a wrong gate, axis or upcast exceeds both by orders.
TOL_GATED_ORACLE = 2e-2
GATED_ORACLE_RATIO_MAX = 1.05
# Below this the eager module is already exact against the oracle and the ratio would divide by noise.
GATED_ORACLE_ERROR_FLOOR = 1e-5
# Eager materializes ~10 intermediates against the kernel's one; measured 2.3-4.6x at the production shape. The floor
# only has to catch a patch that silently stopped firing.
GATED_NORM_MIN_SPEEDUP = 1.2
LOSS_ATOL = 2e-2  # Both bf16 matmul + fp32 reduction.
GRAD_COS_MIN = 0.99

NATIVE_SPECS = [spec for spec in LIGER_FAMILY_SPECS if spec.modeling_module]

# Buildable from a tiny config in this repo. Cohere2 MoE carries a `logit_scale`; GLM-4.7-Flash's and Nemotron-H's FLCE
# defaults are what production relies on for long-context runs.
FUSED_HEAD_FAMILIES = {
    "cohere2_moe": TINY_COHERE2_MOE_CONFIG,
    "glm4_moe_lite": TINY_GLM4_MOE_LITE_CONFIG,
    "nemotron_h": TINY_NEMOTRON_H_CONFIG,
    "inkling2_text": TINY_INKLING2_TEXT,
    "inkling2_loop_text": TINY_INKLING2_LOOP_TEXT,
}

# Keyed by the text model_type: the composite config ignores flat decoder kwargs, so only the text one builds tiny.
EP_SHARED_EXPERT_FAMILIES = {"qwen3_5_moe_text": TINY_QWEN35_MOE_CONFIG}

# bf16 rounding on the block's output: measured 1.4e-5 relative, and a routing flip stayed under 1.2e-4.
EP_SHARED_EXPERT_LOSS_TOL = 5e-3
# Same norm to within bf16 accumulation over four layers.
EP_SHARED_EXPERT_GRAD_RATIO_TOL = 2e-2


def _flags(applier, **requested) -> dict:
    parameters = set(inspect.signature(applier).parameters) - {"model"}
    return {name: requested.get(name, False) for name in parameters}


def _fwd_bwd(module, x: torch.Tensor):
    module.zero_grad(set_to_none=True)
    x = x.clone().requires_grad_(True)
    out = module(x)
    out.float().pow(2).sum().backward()
    return out.detach(), x.grad, [p.grad for p in module.parameters()]


def _compare(name: str, reference, patched, tol: float) -> None:
    ref_out, ref_dx, ref_dw = reference
    pat_out, pat_dx, pat_dw = patched
    residuals = {"fwd": max_abs_rel_err(pat_out, ref_out), "dx": max_abs_rel_err(pat_dx, ref_dx)}
    for index, (ref_grad, pat_grad) in enumerate(zip(ref_dw, pat_dw, strict=True)):
        residuals[f"dw{index}"] = max_abs_rel_err(pat_grad, ref_grad)
    log(f"  {name}: " + " ".join(f"{key}={value:.1e}" for key, value in residuals.items()))
    failing = {key: value for key, value in residuals.items() if not value < tol}
    assert not failing, f"{name} residuals {failing} exceed {tol:.2e}"


def _snapshot_stock_classes(spec) -> dict[str, type]:
    """Captured before any applier runs: one flag swaps both norm roles and the EP check applies ``swiglu`` early, so a
    check capturing its own original afterwards would compare the patched class against itself."""
    module = importlib.import_module(spec.modeling_module)
    return {name: getattr(module, name) for name in spec.rms_norm + spec.gated_rms_norm + spec.glu_mlp}


def _check_norms(spec, originals, device) -> None:
    module = importlib.import_module(spec.modeling_module)
    applier = liger_applier(spec.model_types[0])
    applier(**_flags(applier, rms_norm=True))

    for name in spec.rms_norm:
        original = originals[name]
        patched = getattr(module, name)
        assert patched is not original, f"{name} was not swapped"
        for dtype, tol in ((torch.float32, TOL_FP32), (torch.bfloat16, TOL_BF16)):
            torch.manual_seed(SEED)
            reference_norm = original(HIDDEN, NORM_EPS).to(device=device, dtype=dtype)
            reference_norm.weight.data.normal_()
            patched_norm = patched(HIDDEN, NORM_EPS).to(device=device, dtype=dtype)
            patched_norm.weight.data.copy_(reference_norm.weight.data)
            x = torch.randn(BATCH, SEQ, HIDDEN, device=device, dtype=dtype)
            _compare(f"{name}[{dtype}]", _fwd_bwd(reference_norm, x), _fwd_bwd(patched_norm, x), tol)
            # Strided, as Laguna's hub modeling code normalizes q/k per head after the head transpose.
            x = torch.randn(BATCH, SEQ, 2, HIDDEN, device=device, dtype=dtype).transpose(1, 2)
            _compare(f"{name}[{dtype}, strided]", _fwd_bwd(reference_norm, x), _fwd_bwd(patched_norm, x), tol)


def _gated_norm_outputs(norm, x, gate, dy, dtype):
    """Driven by a fixed upstream gradient: the oracle's output differs, so a loss over it would seed a different
    one."""
    norm.zero_grad()
    xi = x.to(dtype).clone().requires_grad_(True)
    gi = gate.to(dtype).clone().requires_grad_(True)
    out = norm(xi, gi)
    out.backward(dy.to(out.dtype))
    return out.detach(), xi.grad, gi.grad, norm.weight.grad.clone()


def _compare_gated_norm(name, original, patched, shape, weight_dtype, device) -> None:
    torch.manual_seed(SEED)
    weight = torch.empty(shape[-1]).normal_(mean=1.0, std=0.02)
    x = torch.randn(*shape, device=device, dtype=torch.bfloat16)
    gate = torch.randn(*shape, device=device, dtype=torch.bfloat16)
    dy = torch.randn(*shape, device=device, dtype=torch.bfloat16)

    def build(cls, dtype):
        # Rounded to storage first, or the oracle's own rounding is common-mode in both errors and flatters the kernel.
        norm = cls(shape[-1], eps=NORM_EPS)
        norm.weight.data.copy_(weight.to(weight_dtype))
        return norm.to(device=device, dtype=dtype)

    reference_norm, patched_norm = build(original, weight_dtype), build(patched, weight_dtype)
    assert sorted(patched_norm.state_dict()) == sorted(reference_norm.state_dict()), (
        f"{name} gained or lost a checkpoint key"
    )

    # The family's own module in fp64: its forward upcasts internally, stating the function ~4 orders more precisely.
    oracle = _gated_norm_outputs(build(original, torch.float64), x, gate, dy, torch.float64)
    eager = _gated_norm_outputs(reference_norm, x, gate, dy, torch.bfloat16)
    fused = _gated_norm_outputs(patched_norm, x, gate, dy, torch.bfloat16)

    assert fused[0].shape == torch.Size(shape) and fused[0].dtype == torch.bfloat16
    assert fused[3].dtype == weight_dtype, f"{name} returned a {fused[3].dtype} gradient for a {weight_dtype} weight"

    keys = ("fwd", "dx", "dgate", "dweight")
    errors = {key: max_abs_rel_err(fused[i], oracle[i]) for i, key in enumerate(keys)}
    ratios = {
        key: errors[key] / max(max_abs_rel_err(eager[i], oracle[i]), GATED_ORACLE_ERROR_FLOOR)
        for i, key in enumerate(keys)
    }
    agreement = max_or_nan(max_abs_rel_err(fused[i], eager[i]) for i in range(len(keys)))
    log(
        f"  {name} {tuple(shape)} w={weight_dtype}: "
        + " ".join(f"{key}={errors[key]:.1e}/{ratios[key]:.2f}x" for key in keys)
        + f" (vs eager {agreement:.1e})"
    )

    failing = {key: value for key, value in errors.items() if not value < TOL_GATED_ORACLE}
    assert not failing, f"{name} {tuple(shape)} w={weight_dtype} errors {failing} exceed {TOL_GATED_ORACLE:.2e}"
    less_accurate = {key: value for key, value in ratios.items() if not value <= GATED_ORACLE_RATIO_MAX}
    assert not less_accurate, (
        f"{name} {tuple(shape)} w={weight_dtype} is less accurate than the eager module it replaces by "
        f"{less_accurate} (x the eager error)"
    )


def _time_gated_norm(name, original, patched, device) -> None:
    shape = GATED_NORM_SHAPES[0]
    torch.manual_seed(SEED)
    x = torch.randn(*shape, device=device, dtype=torch.bfloat16).requires_grad_(True)
    gate = torch.randn(*shape, device=device, dtype=torch.bfloat16).requires_grad_(True)
    dy = torch.randn(*shape, device=device, dtype=torch.bfloat16)

    elapsed = []
    for cls in (original, patched):
        norm = cls(shape[-1], eps=NORM_EPS).to(device=device, dtype=torch.bfloat16)
        for _ in range(5):
            norm(x, gate).backward(dy)
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(20):
            norm(x, gate).backward(dy)
        torch.cuda.synchronize()
        elapsed.append((time.perf_counter() - start) / 20 * 1e3)

    speedup = elapsed[0] / elapsed[1]
    log(f"  {name} {tuple(shape)}: eager {elapsed[0]:.2f} ms, fused {elapsed[1]:.2f} ms fwd+bwd ({speedup:.2f}x)")
    assert speedup >= GATED_NORM_MIN_SPEEDUP, f"{name} fused gated norm is only {speedup:.2f}x the eager module"


def _check_gated_norms(spec, originals, device) -> None:
    """Must agree on the reduction axis, the activation and the gradient wrt the gate: a kernel gating on the wrong
    tensor still returns a plausible loss. Both weight dtypes run, since `fp32_non_ep_params` keeps these norms in fp32
    and an fp32 master silently handed a bf16 gradient is an optimizer bug the shapes alone would not show."""
    module = importlib.import_module(spec.modeling_module)
    applier = liger_applier(spec.model_types[0])
    applier(**_flags(applier, rms_norm=True))

    for name in spec.gated_rms_norm:
        original = originals[name]
        patched = getattr(module, name)
        assert patched is not original, f"{name} was not swapped"
        assert patched.forward is not original.forward, f"{name} kept the eager forward"
        for weight_dtype in (torch.bfloat16, torch.float32):
            for shape in GATED_NORM_SHAPES:
                _compare_gated_norm(name, original, patched, shape, weight_dtype, device)
        _time_gated_norm(name, original, patched, device)


def _build_mlp(cls, config):
    """Gemma 4's MLP is sized per layer; a family whose MLP takes an explicit width is a MoE shared expert, whose text
    config spells its size per role."""
    # The fused subclass's ``__init__`` forwards ``*args``, so the upstream one in its MRO names the parameters.
    if any("layer_idx" in inspect.signature(k.__init__).parameters for k in cls.__mro__ if "__init__" in vars(k)):
        return cls(config, layer_idx=0)
    try:
        return cls(config)
    except TypeError:
        return cls(config, INTERMEDIATE)


def _check_glu_mlps(spec, originals, device) -> None:
    module = importlib.import_module(spec.modeling_module)
    # A composite family's decoder sizes live on its text sub-config, and the MLP reads `hidden_size` off what it is
    # handed.
    config = CONFIG_MAPPING[spec.model_types[0]](
        hidden_size=HIDDEN, intermediate_size=INTERMEDIATE, num_hidden_layers=2, vocab_size=128
    ).get_text_config()
    applier = liger_applier(spec.model_types[0])
    # Both spellings: a delegating spec offers whichever flag upstream declares.
    applier(**_flags(applier, swiglu=True, geglu=True))

    for name in spec.glu_mlp:
        original, patched = originals[name], getattr(module, name)
        assert patched is not original, f"{name} was not swapped"
        torch.manual_seed(SEED)
        reference_mlp = _build_mlp(original, config).to(device=device, dtype=torch.bfloat16)
        patched_mlp = _build_mlp(patched, config).to(device=device, dtype=torch.bfloat16)
        patched_mlp.load_state_dict(reference_mlp.state_dict())
        assert patched_mlp._halo_glu_mul is not None, f"{name}'s activation was not recognized as fusable"
        x = torch.randn(BATCH, SEQ, config.hidden_size, device=device, dtype=torch.bfloat16)
        _compare(name, _fwd_bwd(reference_mlp, x), _fwd_bwd(patched_mlp, x), TOL_GLU_BF16)


def _loss_and_grads(model, input_ids) -> tuple[float, dict[str, torch.Tensor]]:
    model.train()
    output = model(input_ids=input_ids, labels=input_ids.clone())
    output.loss.backward()
    return output.loss.item(), {n: p.grad.detach() for n, p in model.named_parameters() if p.grad is not None}


def _check_ep_shared_expert(model_type, tiny, stock, device) -> None:
    """The shared-expert MLP a delegating spec names must arrive fused through the EP layer. Compared on its own
    gradients: a bf16 ULP flips a near-tied top-k pick and rewrites a routed expert's gradient wholesale."""
    applier = liger_applier(model_type)
    spec = applier.spec
    originals = stock[spec.model_types[0]]
    # All-full-attention: the gated-delta-net layers pull in `fla`'s autotuned kernels and have no shared expert to
    # check.
    config = CONFIG_MAPPING[model_type](
        **{**tiny, "layer_types": ["full_attention"] * tiny["num_hidden_layers"], "attn_implementation": "eager"}
    )
    ep_config = EPConfig(
        ep_size=1, stage_world_size=1, nvlink_domain_size=1, use_grouped_gemm=True, experts_fsdp_managed=True
    )
    input_ids = torch.randint(0, config.vocab_size, (BATCH, SEQ), device=device)

    torch.manual_seed(SEED)
    reference = AutoModelForCausalLM.from_config(config).to(device=device, dtype=torch.bfloat16)
    weights = {name: tensor.clone() for name, tensor in reference.state_dict().items()}
    apply_ep_layers(reference, ep_config)
    reference_loss, reference_grads = _loss_and_grads(reference, input_ids)

    applier(**_flags(applier, swiglu=True, geglu=True))
    modeling = importlib.import_module(spec.modeling_module)
    for name in spec.glu_mlp:
        assert getattr(modeling, name) is not originals[name], f"{name} was not swapped"
    assert not any(value is LigerExperts for value in vars(modeling).values()), (
        "upstream's LigerExperts swap reached the modeling module; the delegating spec must withhold swiglu"
    )

    torch.manual_seed(SEED)
    fused = AutoModelForCausalLM.from_config(config).to(device=device, dtype=torch.bfloat16)
    fused.load_state_dict(weights)
    apply_ep_layers(fused, ep_config)

    wrapped = ep_layers(fused)
    assert wrapped, "no MoE layer was EP-wrapped — the check would prove nothing about the wrapper"
    assert not any(hasattr(layer, "experts") for layer in wrapped), (
        "the EP layer kept an `experts` submodule; upstream's LigerExperts swap would no longer be inert"
    )
    shared = [
        (f"{name}.{parameter}", module)
        for name, module in fused.named_modules()
        if type(module).__name__ in spec.glu_mlp
        for parameter, _ in module.named_parameters()
    ]
    assert shared, "the EP layer kept no MLP the spec names"
    assert all(getattr(module, "_halo_glu_mul", None) is not None for _, module in shared), (
        "the shared expert the EP layer adopted is not fused"
    )

    fused_loss, fused_grads = _loss_and_grads(fused, input_ids)
    loss_delta = abs(fused_loss - reference_loss) / max(abs(reference_loss), 1e-9)
    # Norm ratio and cosine: whole-model gradients carry four layers of bf16 rounding. The pair separates a mis-scaled
    # activation (ratio) from a wrong one (cosine).
    compared = {name: compare_grad(fused_grads[name], reference_grads[name], name) for name, _ in shared}
    worst_ratio = max(compared, key=lambda name: abs(compared[name][0] - 1.0))
    worst_cos = min(compared, key=lambda name: compared[name][1])
    log(
        f"  {model_type}: {len(wrapped)} EP layers, loss {reference_loss:.5f} vs {fused_loss:.5f} "
        f"(rel {loss_delta:.1e}), shared-expert grads: worst ratio {compared[worst_ratio][0]:.4f} "
        f"({worst_ratio}), worst cosine {compared[worst_cos][1]:.5f}"
    )
    assert loss_delta < EP_SHARED_EXPERT_LOSS_TOL, f"fused shared expert moved the loss by {loss_delta:.2e}"
    assert abs(compared[worst_ratio][0] - 1.0) < EP_SHARED_EXPERT_GRAD_RATIO_TOL, (
        f"{worst_ratio} gradient norm scaled by {compared[worst_ratio][0]:.4f}"
    )
    assert compared[worst_cos][1] > GRAD_COS_MIN, f"{worst_cos} gradient diverged (cos={compared[worst_cos][1]:.5f})"


def _check_rope(spec, device) -> None:
    """On the `[batch, heads, seq, head_dim]` layout: a kernel expecting another would rotate the wrong axis at the
    right shape."""
    module = importlib.import_module(spec.modeling_module)
    original = module.apply_rotary_pos_emb
    applier = liger_applier(spec.model_types[0])
    applier(**_flags(applier, rope=True))
    patched = module.apply_rotary_pos_emb
    assert patched is not original, "the rotary was not swapped"

    head_dim, heads = 64, 4
    torch.manual_seed(SEED)
    base_q = torch.randn(BATCH, heads, SEQ, head_dim, device=device, dtype=torch.bfloat16)
    base_k = torch.randn(BATCH, heads, SEQ, head_dim, device=device, dtype=torch.bfloat16)
    angles = torch.rand(BATCH, SEQ, head_dim // 2, device=device, dtype=torch.float32) * 6.28
    cos = torch.cat((angles.cos(), angles.cos()), dim=-1).to(torch.bfloat16)
    sin = torch.cat((angles.sin(), angles.sin()), dim=-1).to(torch.bfloat16)

    residuals = {}
    outputs = {}
    for name, rope in (("reference", original), ("patched", patched)):
        q, k = base_q.clone().requires_grad_(True), base_k.clone().requires_grad_(True)
        rotated_q, rotated_k = rope(q, k, cos, sin)
        (rotated_q.float().pow(2).sum() + rotated_k.float().pow(2).sum()).backward()
        outputs[name] = (rotated_q.detach(), rotated_k.detach(), q.grad, k.grad)
    for index, label in enumerate(("q", "k", "dq", "dk")):
        residuals[label] = max_abs_rel_err(outputs["patched"][index], outputs["reference"][index])
    log(f"  {spec.model_types[0]} rope: " + " ".join(f"{k}={v:.1e}" for k, v in residuals.items()))
    failing = {key: value for key, value in residuals.items() if not value < TOL_BF16}
    assert not failing, f"rope residuals {failing} exceed {TOL_BF16:.2e}"


def _check_fused_head(model_type, tiny_config, device) -> None:
    if model_type.startswith("inkling2"):
        apply_inkling2_patches()
    config = CONFIG_MAPPING[model_type](**{**tiny_config, "attn_implementation": "eager"})
    torch.manual_seed(SEED)
    reference = AutoModelForCausalLM.from_config(config).to(device=device, dtype=torch.bfloat16)
    reference.train()

    vocab_limit = getattr(config, "unpadded_vocab_size", config.vocab_size)
    input_ids = torch.randint(0, vocab_limit, (BATCH, SEQ), device=device)
    labels = input_ids.clone()
    reference_output = reference(input_ids=input_ids, labels=labels)
    reference_output.loss.backward()
    reference_grads = {name: p.grad.detach().clone() for name, p in reference.named_parameters() if p.grad is not None}

    applier = liger_applier(model_type)
    applier(**_flags(applier, fused_linear_cross_entropy=True))

    torch.manual_seed(SEED)
    fused = AutoModelForCausalLM.from_config(config).to(device=device, dtype=torch.bfloat16)
    fused.load_state_dict(reference.state_dict())
    fused.train()
    fused_output = fused(input_ids=input_ids, labels=labels)
    assert fused_output.logits is None, "the fused head must not materialize the logits plane"
    fused_output.loss.backward()

    delta = abs(fused_output.loss.item() - reference_output.loss.item())
    log(f"  {model_type}: loss {reference_output.loss.item():.6f} vs {fused_output.loss.item():.6f} (Δ{delta:.2e})")
    assert delta < LOSS_ATOL, f"{model_type} fused loss differs by {delta:.3e}"

    fused_grads = {name: p.grad for name, p in fused.named_parameters() if p.grad is not None}
    # A parameter the fused head leaves without a gradient would otherwise drop out of the comparison.
    assert fused_grads.keys() == reference_grads.keys(), (
        f"{model_type} gradient coverage differs: only in the reference "
        f"{sorted(reference_grads.keys() - fused_grads.keys())}, "
        f"only fused {sorted(fused_grads.keys() - reference_grads.keys())}"
    )
    cosines = {name: cos_sim(grad, reference_grads[name], label=name) for name, grad in fused_grads.items()}
    worst_name = min(cosines, key=cosines.get)
    worst_cos = cosines[worst_name]
    log(f"  {model_type}: worst gradient cosine {worst_cos:.5f} at {worst_name} over {len(cosines)} tensors")
    assert worst_cos > GRAD_COS_MIN, f"{model_type} gradient {worst_name} diverged (cos={worst_cos:.5f})"


def _check_flce_ignored_row_compaction(device) -> None:
    """Large-vocab ``ignore_index`` row compaction in ``liger_fused_linear_cross_entropy`` matches the uncompacted path
    across 50%-ignored, 100%-ignored, ``mean``/``sum``, frozen/trainable ``weight`` + ``bias``, token accuracy,
    predicted tokens, and ``NaN`` upstream gradients."""
    torch.manual_seed(SEED)
    n_rows, hidden, vocab = 512, 256, 65536
    x0 = torch.randn(n_rows, hidden, device=device, dtype=torch.bfloat16)
    w0 = torch.randn(vocab, hidden, device=device, dtype=torch.bfloat16) * 0.02
    b0 = torch.randn(vocab, device=device, dtype=torch.bfloat16) * 0.02
    target_half = torch.randint(0, vocab, (n_rows,), device=device, dtype=torch.int64)
    target_half[::2] = -100
    target_all_ign = torch.full((n_rows,), -100, device=device, dtype=torch.int64)

    def _run_pair(target, reduction, req_w, use_bias, grad_val, softcap):
        results = {}
        for mode_name, debug_mode in (("uncompacted", "warn"), ("compacted", "default")):
            x = x0.clone().requires_grad_(True)
            w = w0.clone().requires_grad_(req_w)
            b = b0.clone().requires_grad_(req_w) if use_bias else None
            prev = torch.cuda.get_sync_debug_mode()
            torch.cuda.set_sync_debug_mode(debug_mode)
            try:
                out = liger_fused_linear_cross_entropy(
                    x,
                    w,
                    target,
                    bias=b,
                    ignore_index=-100,
                    reduction=reduction,
                    softcap=softcap,
                    return_token_accuracy=True,
                    return_predicted_tokens=True,
                )
                g_out = torch.tensor(grad_val, device=device, dtype=out.loss.dtype)
                out.loss.backward(g_out)
            finally:
                torch.cuda.set_sync_debug_mode(prev)
            results[mode_name] = (
                out.loss.detach(),
                out.token_accuracy.detach(),
                out.predicted_tokens.detach(),
                x.grad.detach(),
                None if w.grad is None else w.grad.detach(),
                None if (b is None or b.grad is None) else b.grad.detach(),
            )
        ref = results["uncompacted"]
        got = results["compacted"]
        torch.testing.assert_close(got[0], ref[0], rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(got[1], ref[1], rtol=1e-5, atol=1e-5)
        assert torch.equal(got[2], ref[2]), "predicted_tokens mismatch"
        if torch.isnan(torch.tensor(grad_val)):
            assert torch.isnan(got[3]).all(), "NaN grad_output must propagate NaN to all rows including ignored"
            if req_w:
                assert torch.isnan(got[4]).all()
        else:
            torch.testing.assert_close(got[3], ref[3], rtol=2e-2, atol=2e-2)
            if req_w:
                torch.testing.assert_close(got[4], ref[4], rtol=2e-2, atol=2e-2)
                if use_bias:
                    torch.testing.assert_close(got[5], ref[5], rtol=2e-2, atol=2e-2)

    _run_pair(target_half, "mean", False, False, 1.0, 30.0)
    _run_pair(target_half, "sum", True, True, 0.5, 30.0)
    _run_pair(target_half, "mean", True, False, 1.0, None)
    _run_pair(target_half, "mean", False, False, float("nan"), 30.0)
    _run_pair(target_all_ign, "mean", True, True, 1.0, 30.0)
    _run_pair(target_all_ign, "sum", False, False, float("nan"), 30.0)

    # Argmax-free y_beaten token_accuracy parity (return_token_accuracy=True, return_predicted_tokens=False) across
    # exact left/right ties within and across 8192-column blocks and in the partial tail block.
    v_tie = 20000  # 2 full 8192 blocks (0..16383) + tail block (16384..19999)
    h_tie = torch.eye(8, device=device, dtype=torch.float32)
    w_tie = torch.full((v_tie, 8), -2.0, device=device, dtype=torch.float32)
    y_tie = torch.tensor([10000, 10000, 10000, 10000, 10000, 18000, 18000, 18000], device=device, dtype=torch.int64)
    # Row 0: unique winner at y=10000 -> 1
    w_tie[10000, 0] = 5.0
    # Row 1: exact tie in earlier full block (c=100 < 8192 <= y=10000) -> 0
    w_tie[10000, 1] = 5.0
    w_tie[100, 1] = 5.0
    # Row 2: exact tie in same full block to the left (c=9000 < y=10000) -> 0
    w_tie[10000, 2] = 5.0
    w_tie[9000, 2] = 5.0
    # Row 3: exact tie in same full block to the right (y=10000 < c=11000) -> 1
    w_tie[10000, 3] = 5.0
    w_tie[11000, 3] = 5.0
    # Row 4: exact tie in later tail block (y=10000 < c=17000) -> 1
    w_tie[10000, 4] = 5.0
    w_tie[17000, 4] = 5.0
    # Row 5: unique winner in tail block (y=18000) -> 1
    w_tie[18000, 5] = 5.0
    # Row 6: exact tie in tail block to the left (c=17500 < y=18000) -> 0
    w_tie[18000, 6] = 5.0
    w_tie[17500, 6] = 5.0
    # Row 7: exact tie in tail block to the right (y=18000 < c=19500) -> 1
    w_tie[18000, 7] = 5.0
    w_tie[19500, 7] = 5.0
    expected_acc = 5.0 / 8.0
    for sc in (30.0, None):
        out_fast = liger_fused_linear_cross_entropy(
            h_tie, w_tie, y_tie, softcap=sc, return_token_accuracy=True, return_predicted_tokens=False
        )
        out_pred = liger_fused_linear_cross_entropy(
            h_tie, w_tie, y_tie, softcap=sc, return_token_accuracy=True, return_predicted_tokens=True
        )
        torch.testing.assert_close(
            out_fast.token_accuracy, torch.tensor(expected_acc, device=device), rtol=0, atol=1e-6
        )
        torch.testing.assert_close(out_fast.token_accuracy, out_pred.token_accuracy, rtol=0, atol=1e-6)
    # Also exercise HAS_SOFTCAP=False in _softcap_scale_ce_kernel via valid_vocab truncation + boundary y (0, 8192,
    # 18999) + decoy logit in padded tail + NaN target logit (must report 0.0 accuracy).
    h_b = torch.eye(4, device=device, dtype=torch.float32)
    w_b = torch.full((v_tie, 4), -2.0, device=device, dtype=torch.float32)
    y_b = torch.tensor([0, 8192, 18999, 100], device=device, dtype=torch.int64)
    w_b[0, 0] = 5.0
    w_b[19500, 0] = 9.0  # padded tail beyond valid_vocab=19000 must be ignored -> row 0 wins (1)
    w_b[8192, 1] = 5.0
    w_b[8191, 1] = 5.0  # tie in preceding block right at boundary -> row 1 beaten (0)
    w_b[18999, 2] = 5.0
    w_b[19100, 2] = 9.0  # padded tail ignored -> row 2 wins (1)
    w_b[100, 3] = float("nan")  # NaN target logit -> must report 0 (beaten)
    _, acc_trunc, _ = _SyncFreeFusedLinearCrossEntropy.apply(
        h_b, w_b, y_b, None, -100, "mean", None, torch.float32, True, False, 1.0, 19000, None
    )
    torch.testing.assert_close(acc_trunc, torch.tensor(0.5, device=device), rtol=0, atol=1e-6)
    log("  flce_ignored_row_compaction (50%/100% ignored, mean/sum, softcap/plain, NaN grad, y_beaten ties): PASS")


def _check_flce_single_pass_trained_head(device) -> None:
    """Single-pass trained-head softcap FLCE matches the 2-pass softcap path across Zipfian/correlated hot-token
    targets, padded ``valid_vocab``, uncompacted NaN-on-ignored rows, multi-chunk accumulation, pre-scale folding
    (``loss_divisor`` / ``WORLD_SIZE > 1`` / non-unit & zero ``grad_output`` / ``logit_scale``), CUDA autocast with
    fp32 master weights, ``int32`` targets, weight-only grad, bf16 non-swamping fallback, and deterministic mode."""
    torch.manual_seed(SEED + 17)
    # 1024 * 32768 = 33.55M >= _COMPACT_MIN_LOGITS (32M) so compaction genuinely runs on every compacted case.
    n_rows, hidden, vocab = 1024, 256, 32768
    x0 = torch.randn(n_rows, hidden, device=device, dtype=torch.bfloat16)
    w0 = torch.randn(vocab, hidden, device=device, dtype=torch.bfloat16) * 0.02
    # Zipfian hot-token targets (~20% token 0) + ~33% ignored rows to stress both index_add_ and compaction.
    y0 = torch.randint(0, vocab, (n_rows,), device=device, dtype=torch.int64)
    y0[::5] = 0
    y0[::3] = -100

    def _run_compare(
        x_in,
        w_in,
        target,
        *,
        req_x=True,
        reduction="mean",
        accum_dtype=torch.float32,
        logit_scale=1.0,
        valid_vocab=None,
        loss_divisor=None,
        grad_val=1.0,
        force_uncompacted=False,
        budget_bytes=None,
        use_autocast=False,
        rtol=2e-2,
        atol=2e-2,
    ):
        results = {}
        orig_budget = ce_mod._FLCE_LOGITS_BUDGET_BYTES
        orig_compact_min = ce_mod._TRAINED_SOFTCAP_COMPACT_MIN_ROWS
        prev_debug = torch.cuda.get_sync_debug_mode()
        try:
            if budget_bytes is not None:
                ce_mod._FLCE_LOGITS_BUDGET_BYTES = budget_bytes
            if force_uncompacted:
                torch.cuda.set_sync_debug_mode("warn")
            else:
                ce_mod._TRAINED_SOFTCAP_COMPACT_MIN_ROWS = 256
            # return_predicted_tokens=True forces the 2-pass _softcap_scale_ce_kernel reference.
            for mode_name, ret_pred in (("two_pass", True), ("single_pass", False)):
                x = x_in.clone().requires_grad_(req_x)
                w = w_in.clone().requires_grad_(True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_autocast):
                    loss, acc, _ = _SyncFreeFusedLinearCrossEntropy.apply(
                        x,
                        w,
                        target,
                        None,
                        -100,
                        reduction,
                        30.0,
                        accum_dtype,
                        True,
                        ret_pred,
                        logit_scale,
                        valid_vocab,
                        None,
                        loss_divisor,
                    )
                loss.backward(torch.tensor(grad_val, device=device, dtype=loss.dtype))
                results[mode_name] = (
                    loss.detach(),
                    acc.detach(),
                    None if x.grad is None else x.grad.detach(),
                    w.grad.detach(),
                )
        finally:
            ce_mod._FLCE_LOGITS_BUDGET_BYTES = orig_budget
            ce_mod._TRAINED_SOFTCAP_COMPACT_MIN_ROWS = orig_compact_min
            torch.cuda.set_sync_debug_mode(prev_debug)
        ref, got = results["two_pass"], results["single_pass"]
        torch.testing.assert_close(got[0], ref[0], rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(got[1], ref[1], rtol=1e-5, atol=1e-5)
        if torch.isnan(torch.tensor(grad_val)):
            if req_x:
                assert torch.isnan(got[2]).all()
            assert torch.isnan(got[3]).all()
        else:
            if req_x:
                torch.testing.assert_close(got[2], ref[2], rtol=rtol, atol=atol)
            torch.testing.assert_close(got[3], ref[3], rtol=rtol, atol=atol)

    # Compacted fp32 accum + loss_divisor + WORLD_SIZE > 1 + non-unit/zero/NaN grad_output + logit_scale.
    _run_compare(x0, w0, y0, reduction="mean", grad_val=1.0)
    _run_compare(x0, w0, y0, reduction="mean", grad_val=0.0)
    with patch.dict(os.environ, {"WORLD_SIZE": "8"}):
        _run_compare(x0, w0, y0, reduction="sum", loss_divisor=torch.tensor(400.0, device=device), grad_val=8.0)
        _run_compare(x0, w0, y0, reduction="sum", loss_divisor=torch.tensor(400.0, device=device), grad_val=2.5)
    _run_compare(x0, w0, y0, reduction="mean", logit_scale=0.5, grad_val=1.0)
    _run_compare(x0, w0, y0, reduction="mean", grad_val=float("nan"))
    # Padded-tail valid_vocab truncation (e.g. Inkling 2).
    y_trunc = y0.clone()
    y_trunc = torch.where(y_trunc >= 30000, y_trunc % 30000, y_trunc)
    _run_compare(x0, w0, y_trunc, valid_vocab=30000)
    # Correlated non-zero-mean hidden states with 420 active hits on token 0: catches bf16 index_add_ swamping.
    x_hot = torch.randn(n_rows, hidden, device=device, dtype=torch.bfloat16) * 0.2 + 1.0
    y_hot = torch.zeros((n_rows,), device=device, dtype=torch.int64)
    y_hot[420:] = torch.randint(1, vocab, (n_rows - 420,), device=device, dtype=torch.int64)
    seg_calls: list[torch.dtype] = []
    orig_seg = ce_mod._segmented_target_add_grad_weight

    def _spy_seg(gw, *args, **kwargs):
        seg_calls.append(gw.dtype)
        return orig_seg(gw, *args, **kwargs)

    with patch.object(ce_mod, "_segmented_target_add_grad_weight", _spy_seg):
        # Single-chunk bf16 weights (both accum_dtype=fp32 and None) take the deterministic FP32 segmented BF16 dW path.
        _run_compare(x_hot, w0, y_hot, accum_dtype=torch.float32, rtol=1e-2, atol=1e-2)
        _run_compare(x_hot, w0, y_hot, accum_dtype=None, rtol=1e-2, atol=1e-2)
        # Non-power-of-two hidden > 1024 (H=1536, gy=2, EVEN_COLS=False, mirroring Gemma 4 H=2816) with hot + ignored.
        x_wide = torch.randn(n_rows, 1536, device=device, dtype=torch.bfloat16) * 0.2 + 1.0
        w_wide = torch.randn(4096, 1536, device=device, dtype=torch.bfloat16) * 0.05
        y_wide = y_hot.clamp(max=4095).clone()
        y_wide[::5] = -100
        _run_compare(x_wide, w_wide, y_wide, accum_dtype=torch.float32, force_uncompacted=True, rtol=1e-2, atol=1e-2)
    assert seg_calls == [torch.bfloat16, torch.bfloat16, torch.bfloat16], (
        f"expected single-chunk BF16 segmented dW, got {seg_calls}"
    )
    # Multi-chunk accum_dtype=None with bf16 weights stays on 2-pass and also matches without swamping.
    _run_compare(x_hot, w0, y_hot, accum_dtype=None, budget_bytes=256 * vocab * 2, rtol=1e-2, atol=1e-2)
    # CUDA autocast with fp32 master weights (weight.dtype=fp32, hidden.dtype=bf16, accum_dtype=None -> fp32).
    _run_compare(x0, w0.float(), y0, accum_dtype=None, use_autocast=True, rtol=1e-2, atol=1e-2)
    # Multi-chunk accumulation (forces 3 chunks over 640 rows).
    _run_compare(x0, w0, y0, reduction="mean", budget_bytes=256 * vocab * 2)
    # Weight-only grad + int32 targets.
    _run_compare(x0, w0, y0.to(torch.int32), req_x=False, reduction="mean")
    # Uncompacted parity against 2-pass.
    _run_compare(x0, w0, y0, force_uncompacted=True)
    # Uncompacted with NaN in hidden on an ignored row: single-pass must zero ignored hidden rows so neither
    # U.T @ H_scaled nor index_add_ pollutes grad_weight[0] or active grad_input rows with 0 * NaN.
    x_zero = x0.clone()
    x_zero[0].zero_()
    x_nan = x0.clone()
    x_nan[0].fill_(float("nan"))
    y_nan = y0.clone()
    y_nan[0] = -100
    prev_debug = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("warn")
    try:
        xz = x_zero.clone().requires_grad_(True)
        wz = w0.clone().requires_grad_(True)
        loss_z = liger_fused_linear_cross_entropy(
            xz, wz, y_nan, ignore_index=-100, reduction="mean", softcap=30.0, accum_dtype=torch.float32
        )
        loss_z.backward()
        xn = x_nan.clone().requires_grad_(True)
        wn = w0.clone().requires_grad_(True)
        loss_n = liger_fused_linear_cross_entropy(
            xn, wn, y_nan, ignore_index=-100, reduction="mean", softcap=30.0, accum_dtype=torch.float32
        )
        loss_n.backward()
    finally:
        torch.cuda.set_sync_debug_mode(prev_debug)
    assert torch.isfinite(wn.grad).all(), "NaN on ignored hidden row polluted grad_weight"
    assert torch.isfinite(xn.grad).all(), "NaN on ignored hidden row polluted grad_input"
    torch.testing.assert_close(xn.grad, xz.grad, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(wn.grad, wz.grad, rtol=1e-2, atol=1e-2)
    # FP32 inputs (high-precision check).
    _run_compare(x0.float(), w0.float(), y0, accum_dtype=None, rtol=1e-4, atol=1e-4)
    # Deterministic mode must fall back cleanly to 2-pass without index_add_ RuntimeError.
    prev_det = torch.are_deterministic_algorithms_enabled()
    prev_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        x_det = x0[:64].clone().requires_grad_(True)
        w_det = w0.clone().requires_grad_(True)
        loss_det = liger_fused_linear_cross_entropy(
            x_det, w_det, y0[:64], ignore_index=-100, reduction="mean", softcap=30.0, accum_dtype=torch.float32
        )
        loss_det.backward()
        assert torch.isfinite(x_det.grad).all() and torch.isfinite(w_det.grad).all()
    finally:
        torch.use_deterministic_algorithms(prev_det, warn_only=prev_warn_only)
    # Verify H=2816 (11*256) uses 4-warp 1024-wide row-scale tile rather than 1-warp 256.
    assert ce_mod._resolve_row_scale_tile(2816) == (ce_mod._SCALE_COLS_PER_CTA, 1024, 4, False)
    log("  flce_single_pass_trained_head (segmented-bf16, hot-token, valid_vocab, autocast, NaN-ignored, det): PASS")


def _check_hybrid_gemma_rms_norm_zero_ulp(device: torch.device) -> None:
    """Contiguous same-dtype CUDA ``fused_rms_norm(..., casting_mode='gemma', offset=0.0)`` must match ``F.rms_norm``
    bit-identically in forward (0-ULP) while matching backward gradients via Triton."""
    torch.manual_seed(SEED)
    for shape in ((1, 8, 256, 256), (1, 16, 256, 512), (2, 128, 2816)):
        hidden = shape[-1]
        x0 = (torch.randn(shape, device=device) * 3.0).to(torch.bfloat16)
        w0 = torch.empty(hidden, device=device, dtype=torch.bfloat16).normal_(1.0, 0.2)
        dy = torch.randn(shape, device=device, dtype=torch.bfloat16)

        x_ref = x0.clone().requires_grad_(True)
        w_ref = w0.clone().requires_grad_(True)
        y_ref = torch.nn.functional.rms_norm(x_ref, (hidden,), w_ref, 1e-6)
        y_ref.backward(dy)

        x_got = x0.clone().requires_grad_(True)
        w_got = w0.clone().requires_grad_(True)
        y_got = fused_rms_norm(x_got, w_got, 1e-6, casting_mode="gemma", offset=0.0)
        y_got.backward(dy)

        assert torch.equal(y_got, y_ref), f"shape={shape}: forward drifted from 0-ULP F.rms_norm"
        assert max_abs_rel_err(x_got.grad, x_ref.grad) < TOL_BF16, f"shape={shape}: dx exceeded tolerance"
        assert max_abs_rel_err(w_got.grad, w_ref.grad) < TOL_BF16, f"shape={shape}: dw exceeded tolerance"

    # no_grad and fp16 must also match F.rms_norm bit-identically in forward.
    with torch.no_grad():
        for dtype in (torch.bfloat16, torch.float16):
            x_ng = (torch.randn(1, 8, 128, 256, device=device) * 2.0).to(dtype)
            w_ng = torch.ones(256, device=device, dtype=dtype)
            assert torch.equal(
                fused_rms_norm(x_ng, w_ng, 1e-6, casting_mode="gemma", offset=0.0),
                torch.nn.functional.rms_norm(x_ng, (256,), w_ng, 1e-6),
            )
    # Non-contiguous slice must fall back to Triton cleanly without crashing.
    base = (torch.randn(2, 64, 320, device=device) * 2.0).to(torch.bfloat16)
    x_nc = base[..., :256].detach().requires_grad_(True)
    w_nc = torch.ones(256, device=device, dtype=torch.bfloat16, requires_grad=True)
    y_nc = fused_rms_norm(x_nc, w_nc, 1e-6, casting_mode="gemma", offset=0.0)
    y_nc.sum().backward()
    assert torch.isfinite(y_nc).all() and torch.isfinite(x_nc.grad).all() and torch.isfinite(w_nc.grad).all()
    log("  hybrid_gemma_rms_norm_zero_ulp (256/512/2816 0-ULP fwd + fp16/no_grad + Triton bwd + strided): PASS")


@gpu_test_main(min_world_size=1, prefix="test_liger_family_kernels")
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    torch.cuda.set_device(ctx.device)

    # Class swaps are process-global and irreversible, so capture the stock classes before the first applier runs.
    stock = {spec.model_types[0]: _snapshot_stock_classes(spec) for spec in NATIVE_SPECS}

    log("\n--- fused head (whole model) ---")
    record_check(checks, "flce_ignored_row_compaction", lambda: _check_flce_ignored_row_compaction(ctx.device))
    record_check(checks, "flce_single_pass_trained_head", lambda: _check_flce_single_pass_trained_head(ctx.device))
    for model_type, tiny_config in FUSED_HEAD_FAMILIES.items():
        record_check(
            checks,
            f"fused_head[{model_type}]",
            lambda model_type=model_type, tiny_config=tiny_config: _check_fused_head(
                model_type, tiny_config, ctx.device
            ),
        )

    log("\n--- RMSNorm ---")
    record_check(
        checks, "hybrid_gemma_rms_norm_zero_ulp", lambda: _check_hybrid_gemma_rms_norm_zero_ulp(ctx.device)
    )
    for spec in NATIVE_SPECS:
        if spec.rms_norm:
            record_check(
                checks,
                f"rms_norm[{spec.model_types[0]}]",
                lambda spec=spec: _check_norms(spec, stock[spec.model_types[0]], ctx.device),
            )

    log("\n--- gated RMSNorm (fla) ---")
    for spec in NATIVE_SPECS:
        if spec.gated_rms_norm:
            record_check(
                checks,
                f"gated_rms_norm[{spec.model_types[0]}]",
                lambda spec=spec: _check_gated_norms(spec, stock[spec.model_types[0]], ctx.device),
            )

    # Before the per-module GLU check: this needs an EP-wrapped model built from the stock classes.
    log("\n--- shared expert under the EP layer ---")
    for model_type, tiny_config in EP_SHARED_EXPERT_FAMILIES.items():
        record_check(
            checks,
            f"ep_shared_expert[{model_type}]",
            lambda model_type=model_type, tiny_config=tiny_config: _check_ep_shared_expert(
                model_type, tiny_config, stock, ctx.device
            ),
        )

    log("\n--- fused GLU MLP ---")
    for spec in NATIVE_SPECS:
        if spec.glu_mlp:
            record_check(
                checks,
                f"swiglu[{spec.model_types[0]}]",
                lambda spec=spec: _check_glu_mlps(spec, stock[spec.model_types[0]], ctx.device),
            )

    log("\n--- RoPE ---")
    for spec in NATIVE_SPECS:
        if spec.rope:
            record_check(checks, f"rope[{spec.model_types[0]}]", lambda spec=spec: _check_rope(spec, ctx.device))

    return {"checks": checks}


if __name__ == "__main__":
    run()
