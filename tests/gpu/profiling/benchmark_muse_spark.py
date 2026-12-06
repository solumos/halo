#!/usr/bin/env python
"""Microbenchmark of Muse Spark's release-shaped eager vs fused layer kernels and 202k-vocab head FLCE on one GPU:
forward/backward ms per call, saved graph MiB, and peak MiB under frozen-base LoRA settings.

    python tests/gpu/profiling/benchmark_muse_spark.py --tokens 4096 8192
"""

from __future__ import annotations

import argparse
import functools
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, inject_adapter_in_model
from transformers.models.muse_spark.configuration_muse_spark import MuseSparkTextConfig
from transformers.models.muse_spark.modeling_muse_spark import (
    MuseSparkResidualGate,
    MuseSparkRMSNorm,
    MuseSparkTextCenteredRMSNorm,
    MuseSparkTextInputScaledRMSNorm,
    apply_rotary_pos_emb,
)

from halo.kernels.moe_permute import MoEWeightedUnpermute, build_inv_map
from halo.kernels.muse_spark import (
    input_scaled_rms_norm,
    input_scaled_rms_norm_residual_gate,
    input_scaled_rms_norm_weighted_unpermute,
    qk_rms_norm_rope_bthd,
    replay_frozen_sigmoid_router,
    rms_norm_residual_gate,
    rms_norm_residual_gate_centered_norm,
    rms_norm_sigmoid_gate,
    rms_norm_sigmoid_gate_lora_a,
    split3_bf16_weight,
    split3_fp32_linear,
)
from halo.model_loading.liger.cross_entropy import _SyncFreeFusedLinearCrossEntropy
from halo.models.families import muse_spark as muse_spark_family

KNOB = "HALO_MUSE_SPARK_KERNELS"
_MIB = 2**20


def _time_fwd_bwd(fn, inputs, calls: int) -> dict[str, float]:
    out = fn()
    cotangent = torch.randn_like(out) if out.ndim > 0 else None
    for _ in range(3):
        y = fn()
        if cotangent is None:
            torch.autograd.grad(y, inputs)
        else:
            torch.autograd.grad(y, inputs, cotangent)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(calls):
        fn()
    torch.cuda.synchronize()
    fwd_ms = (time.perf_counter() - t0) / calls * 1e3
    bwd_s = 0.0
    for _ in range(calls):
        y = fn()
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        if cotangent is None:
            torch.autograd.grad(y, inputs)
        else:
            torch.autograd.grad(y, inputs, cotangent)
        torch.cuda.synchronize()
        bwd_s += time.perf_counter() - t1
    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    y = fn()
    torch.cuda.synchronize()
    graph_mib = (torch.cuda.memory_allocated() - base) / _MIB
    if cotangent is None:
        torch.autograd.grad(y, inputs)
    else:
        torch.autograd.grad(y, inputs, cotangent)
    peak_mib = (torch.cuda.max_memory_allocated() - base) / _MIB
    return {"fwd_ms": fwd_ms, "bwd_ms": bwd_s / calls * 1e3, "graph_mib": graph_mib, "peak_mib": peak_mib}


def _report(name: str, eager: dict[str, float], fused: dict[str, float], count: int) -> None:
    e_tot = eager["fwd_ms"] + eager["bwd_ms"]
    f_tot = fused["fwd_ms"] + fused["bwd_ms"]
    spd = e_tot / max(f_tot, 1e-6)
    saved_ms = (e_tot - f_tot) * count
    print(
        f"{name:34s}  eager {e_tot:6.2f} ms (peak {eager['peak_mib']:7.1f} MiB)  "
        f"fused {f_tot:6.2f} ms (peak {fused['peak_mib']:7.1f} MiB)  "
        f"{spd:4.2f}x  62L_delta {saved_ms:+7.1f} ms",
        flush=True,
    )


def _eager_post_attn_res(res_gate, post_attn, res_h, x_h):
    return res_gate(res_h, post_attn(x_h))


def _eager_post_ffn_res(res_gate, post_ffn, res_h, x_h):
    return res_gate(res_h, post_ffn(x_h))


def _eager_qk_norm_rope(post_attn, q_raw, k_raw, cos, sin):
    q = post_attn(q_raw.transpose(1, 2)) * 5.473
    k = post_attn(k_raw.transpose(1, 2))
    q, k = apply_rotary_pos_emb(q, k, cos, sin)
    return q.transpose(1, 2).contiguous(), k.transpose(1, 2).contiguous()


def _sum_pair(fn):
    a, b = fn()
    return a.sum() + b.sum()


def _eager_qkv_gate_lora(projs, x_h):
    return projs.q_proj(x_h), projs.k_proj(x_h), projs.v_proj(x_h), projs.gate_proj(x_h)


def _sum_quad(fn):
    a, b, c, d = fn()
    return a.sum() + b.sum() + c.sum() + d.sum()


def _eager_o_norm_gate(post_attn, q_raw, g_raw, tokens):
    return post_attn(q_raw).reshape(1, tokens, -1) * torch.sigmoid(g_raw)


def _o_norm_gate_lora_a_out(q_raw, g_raw, a_w, split_h):
    return rms_norm_sigmoid_gate_lora_a(q_raw, g_raw, a_w, 1e-5, split_h=split_h)[0]


def _eager_head(lm_head, x_h, targets):
    logits = lm_head(x_h) * 0.17677669529663687
    logits = torch.tanh(logits / 20.0) * 20.0
    return F.cross_entropy(logits.float(), targets)


def _fused_head(lm_head, x_h, targets):
    loss, _, _ = _SyncFreeFusedLinearCrossEntropy.apply(
        x_h,
        lm_head.weight,
        targets,
        None,
        -100,
        "mean",
        20.0,
        torch.float32,
        True,
        False,
        0.17677669529663687,
    )
    return loss


def _eager_post_attn_res_pre_ffn(res_gate, post_attn, centered, res_h, x_h):
    mixed = res_gate(res_h, post_attn(x_h))
    return mixed + centered(mixed)


def _fused_post_attn_res_pre_ffn(res_gate, centered, res_h, x_h):
    mixed, normed = rms_norm_residual_gate_centered_norm(
        res_h, x_h, res_gate.gate, centered.weight, res_gate.temperature, res_gate.eps, 1e-8, 1e-5
    )
    return mixed + normed


def _eager_sigmoid_router(x_h, w_fp32, topk_idx):
    scores = torch.sigmoid(F.linear(x_h.float(), w_fp32) * 0.25)
    raw = scores.gather(1, topk_idx)
    return (raw / (raw.sum(dim=-1, keepdim=True) + 1e-6)) * 2.5


def _unfused_post_exp_unperm(x_exp, nw, sw, tok_idx, inv_map):
    return MoEWeightedUnpermute.apply(input_scaled_rms_norm(x_exp, nw, 1e-8), sw, tok_idx, inv_map)


def _eager_fp32_router(x_h, w_fp32):
    return F.linear(x_h.float(), w_fp32) * 0.25


def _bench_for_tokens(tokens: int, calls: int, modules: dict[str, nn.Module], dtype: torch.dtype) -> None:
    post_exp = modules["post_exp"]
    centered = modules["centered"]
    post_attn = modules["post_attn"]
    post_ffn = modules["post_ffn"]
    res_gate = modules["res_gate"]
    lm_head = modules["lm_head"]

    print(f"\n=== Muse Spark Open release shapes: T={tokens} (bf16, frozen base / LoRA) ===", flush=True)

    x_exp = torch.randn(tokens * 8, 4096, device="cuda", dtype=dtype, requires_grad=True)
    os.environ[KNOB] = "0"
    e1 = _time_fwd_bwd(functools.partial(post_exp, x_exp), (x_exp,), calls)
    os.environ[KNOB] = "1"
    f1 = _time_fwd_bwd(functools.partial(post_exp, x_exp), (x_exp,), calls)
    _report("post_expert_norm [8T,4096]", e1, f1, 62)

    tok_idx = torch.arange(tokens, device="cuda", dtype=torch.long).repeat_interleave(8)
    inv_map = build_inv_map(tok_idx, tokens, 8)
    sw = torch.randn(tokens * 8, device="cuda", dtype=dtype, requires_grad=True)
    e1b = _time_fwd_bwd(
        functools.partial(_unfused_post_exp_unperm, x_exp, post_exp.weight, sw, tok_idx, inv_map), (x_exp, sw), calls
    )
    f1b = _time_fwd_bwd(
        functools.partial(
            input_scaled_rms_norm_weighted_unpermute, x_exp, post_exp.weight, sw, tok_idx, inv_map, 1e-8
        ),
        (x_exp, sw),
        calls,
    )
    _report("post_exp_norm+unperm [8T,4096]", e1b, f1b, 62)

    x_h = torch.randn(tokens, 8192, device="cuda", dtype=dtype, requires_grad=True)
    os.environ[KNOB] = "0"
    e2 = _time_fwd_bwd(functools.partial(centered, x_h), (x_h,), calls)
    os.environ[KNOB] = "1"
    f2 = _time_fwd_bwd(functools.partial(centered, x_h), (x_h,), calls)
    _report("centered_rms_norm [T,8192]", e2, f2, 124)

    res_h = torch.randn(tokens, 8192, device="cuda", dtype=dtype, requires_grad=True)
    os.environ[KNOB] = "0"
    e3 = _time_fwd_bwd(functools.partial(_eager_post_attn_res, res_gate, post_attn, res_h, x_h), (res_h, x_h), calls)
    f3 = _time_fwd_bwd(
        functools.partial(rms_norm_residual_gate, res_h, x_h, res_gate.gate, res_gate.temperature, res_gate.eps, 1e-8),
        (res_h, x_h),
        calls,
    )
    _report("post_attn_norm+res_gate [T,8192]", e3, f3, 62)

    os.environ[KNOB] = "0"
    e3b = _time_fwd_bwd(
        functools.partial(_eager_post_attn_res_pre_ffn, res_gate, post_attn, centered, res_h, x_h), (res_h, x_h), calls
    )
    os.environ[KNOB] = "1"
    f3b = _time_fwd_bwd(
        functools.partial(_fused_post_attn_res_pre_ffn, res_gate, centered, res_h, x_h), (res_h, x_h), calls
    )
    _report("post_attn+res+pre_ffn [T,8192]", e3b, f3b, 62)

    os.environ[KNOB] = "0"
    e4 = _time_fwd_bwd(functools.partial(_eager_post_ffn_res, res_gate, post_ffn, res_h, x_h), (res_h, x_h), calls)
    f4 = _time_fwd_bwd(
        functools.partial(
            input_scaled_rms_norm_residual_gate,
            res_h,
            x_h,
            post_ffn.weight,
            res_gate.gate,
            res_gate.temperature,
            res_gate.eps,
            1e-8,
        ),
        (res_h, x_h),
        calls,
    )
    _report("post_ffn_norm+res_gate [T,8192]", e4, f4, 62)

    q_raw = torch.randn(1, tokens, 128, 64, device="cuda", dtype=dtype, requires_grad=True)
    k_raw = torch.randn(1, tokens, 16, 64, device="cuda", dtype=dtype, requires_grad=True)
    cos = torch.ones(1, tokens, 64, device="cuda", dtype=dtype)
    sin = torch.zeros(1, tokens, 64, device="cuda", dtype=dtype)
    e5 = _time_fwd_bwd(
        functools.partial(_sum_pair, functools.partial(_eager_qk_norm_rope, post_attn, q_raw, k_raw, cos, sin)),
        (q_raw, k_raw),
        calls,
    )
    f5 = _time_fwd_bwd(
        functools.partial(
            _sum_pair,
            functools.partial(qk_rms_norm_rope_bthd, q_raw, k_raw, cos, sin, 1e-5, 5.473, orthogonal_rope=True),
        ),
        (q_raw, k_raw),
        calls,
    )
    _report("qk_norm+rope_bthd [T,128+16,64]", e5, f5, 46)
    f5n = _time_fwd_bwd(
        functools.partial(_sum_pair, functools.partial(qk_rms_norm_rope_bthd, q_raw, k_raw, None, None, 1e-5, 5.473)),
        (q_raw, k_raw),
        calls,
    )
    _report("qk_norm_nope_bthd [T,128+16,64]", e5, f5n, 16)

    g_raw = torch.randn(1, tokens, 8192, device="cuda", dtype=dtype, requires_grad=True)
    e6 = _time_fwd_bwd(functools.partial(_eager_o_norm_gate, post_attn, q_raw, g_raw, tokens), (q_raw, g_raw), calls)
    f6 = _time_fwd_bwd(functools.partial(rms_norm_sigmoid_gate, q_raw, g_raw, 1e-5), (q_raw, g_raw), calls)
    _report("o_norm+sigmoid_gate [T,128,64]", e6, f6, 62)

    attn_lora = modules["attn_lora"]
    qkv_params = tuple(p for n, p in attn_lora.named_parameters() if p.requires_grad and not n.startswith("o_proj."))
    e_lora = _time_fwd_bwd(
        functools.partial(_sum_quad, functools.partial(_eager_qkv_gate_lora, attn_lora, x_h)),
        (x_h, *qkv_params),
        calls,
    )
    f_lora = _time_fwd_bwd(
        functools.partial(_sum_quad, functools.partial(muse_spark_family._project_qkv_gate, attn_lora, x_h)),
        (x_h, *qkv_params),
        calls,
    )
    _report("attn_qkv_gate_lora [T,8192,r=32]", e_lora, f_lora, 62)

    o_params = tuple(p for p in attn_lora.o_proj.parameters() if p.requires_grad)
    e_o = _time_fwd_bwd(functools.partial(attn_lora.o_proj, x_h), (x_h, *o_params), calls)
    f_o = _time_fwd_bwd(
        functools.partial(muse_spark_family._project_single_lora, attn_lora.o_proj, x_h), (x_h, *o_params), calls
    )
    _report("attn_o_proj_lora [T,8192,r=32]", e_o, f_o, 62)

    f_og_o = _time_fwd_bwd(
        functools.partial(
            muse_spark_family._project_o_norm_gate_lora, attn_lora.o_proj, q_raw, g_raw, 1e-5, (1, tokens)
        ),
        (q_raw, g_raw, *o_params),
        calls,
    )
    e_og_o = {
        "fwd_ms": e6["fwd_ms"] + e_o["fwd_ms"],
        "bwd_ms": e6["bwd_ms"] + e_o["bwd_ms"],
        "graph_mib": max(e6["graph_mib"], e_o["graph_mib"]),
        "peak_mib": max(e6["peak_mib"], e_o["peak_mib"]),
    }
    _report("o_norm+gate+o_proj_lora [T,8192]", e_og_o, f_og_o, 62)

    o_a_w = attn_lora.o_proj.lora_A["default"].weight.detach().to(dtype).contiguous()
    for split_h in (1, 2, 4, 8):
        f_sh = _time_fwd_bwd(
            functools.partial(_o_norm_gate_lora_a_out, q_raw, g_raw, o_a_w, split_h),
            (q_raw, g_raw),
            calls,
        )
        print(
            f"  o_norm+gate+lora_a split_h={split_h:<2d}  fwd {f_sh['fwd_ms']:5.3f} ms  bwd {f_sh['bwd_ms']:5.3f} ms  "
            f"tot {f_sh['fwd_ms'] + f_sh['bwd_ms']:5.3f} ms",
            flush=True,
        )

    w_router = modules["router_w"]
    w_cat3 = modules["router_w_cat3"]
    e_rtr = _time_fwd_bwd(functools.partial(_eager_fp32_router, x_h, w_router), (x_h,), calls)
    f_rtr = _time_fwd_bwd(functools.partial(split3_fp32_linear, x_h, w_cat3, 0.25), (x_h,), calls)
    _report("fp32_router_split3 [T,8192->256]", e_rtr, f_rtr, 62)

    topk_idx = torch.randint(0, 256, (tokens, 8), device="cuda", dtype=torch.long)
    raw_scores = torch.sigmoid(torch.randn(tokens, 8, device="cuda", dtype=torch.float32))
    e_rep = _time_fwd_bwd(functools.partial(_eager_sigmoid_router, x_h, w_router, topk_idx), (x_h,), calls)
    f_rep = _time_fwd_bwd(
        functools.partial(replay_frozen_sigmoid_router, x_h, w_cat3, topk_idx, raw_scores, 0.25, 2.5, 1e-6),
        (x_h,),
        calls,
    )
    _report("replay_router_bwd [T,8192->256]", e_rep, f_rep, 62)

    targets = torch.randint(0, 202048, (tokens,), device="cuda")
    e7 = _time_fwd_bwd(functools.partial(_eager_head, lm_head, x_h, targets), (x_h,), max(3, calls // 3))
    f7 = _time_fwd_bwd(functools.partial(_fused_head, lm_head, x_h, targets), (x_h,), max(3, calls // 3))
    _report("lm_head_softcap_ce [T,202048]", e7, f7, 1)

    masked_targets = targets.clone()
    masked_targets[::2] = -100
    f7m = _time_fwd_bwd(functools.partial(_fused_head, lm_head, x_h, masked_targets), (x_h,), max(3, calls // 3))
    _report("lm_head_softcap_50% [T,202048]", e7, f7m, 1)

    odd_targets = torch.full_like(targets, -100)
    odd_valid = (int(tokens * 0.483) | 1)
    odd_targets[:odd_valid] = targets[:odd_valid]
    f7o = _time_fwd_bwd(functools.partial(_fused_head, lm_head, x_h, odd_targets), (x_h,), max(3, calls // 3))
    _report(f"lm_head_softcap_odd({odd_valid}) [T,202k]", e7, f7o, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tokens", type=int, nargs="+", default=[1024, 2048, 4096, 8192])
    parser.add_argument("--calls", type=int, default=15)
    args = parser.parse_args()

    muse_spark_family.apply_muse_spark_patches()
    dtype = torch.bfloat16
    cfg = MuseSparkTextConfig(hidden_size=8192)

    class _QKVGate(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(8192, 8192, bias=False, device="cuda", dtype=dtype)
            self.k_proj = nn.Linear(8192, 1024, bias=False, device="cuda", dtype=dtype)
            self.v_proj = nn.Linear(8192, 1024, bias=False, device="cuda", dtype=dtype)
            self.gate_proj = nn.Linear(8192, 8192, bias=False, device="cuda", dtype=dtype)
            self.o_proj = nn.Linear(8192, 8192, bias=False, device="cuda", dtype=dtype)

    lora_cfg = LoraConfig(
        r=32, lora_alpha=64, lora_dropout=0.0, target_modules=["q_proj", "k_proj", "v_proj", "gate_proj", "o_proj"]
    )
    attn_lora = inject_adapter_in_model(lora_cfg, _QKVGate()).cuda().to(dtype)
    for name, param in attn_lora.named_parameters():
        param.requires_grad_("lora_" in name)

    router_w = torch.randn(256, 8192, device="cuda", dtype=torch.float32) * 0.05
    modules = {
        "post_exp": MuseSparkTextInputScaledRMSNorm(4096, eps=1e-8).cuda().to(dtype).requires_grad_(False),
        "centered": MuseSparkTextCenteredRMSNorm(8192, eps=1e-5).cuda().to(dtype).requires_grad_(False),
        "post_attn": MuseSparkRMSNorm(eps=1e-8, with_scale=False).cuda(),
        "post_ffn": MuseSparkTextInputScaledRMSNorm(8192, eps=1e-8).cuda().to(dtype).requires_grad_(False),
        "res_gate": MuseSparkResidualGate(cfg).cuda().to(dtype).requires_grad_(False),
        "lm_head": nn.Linear(8192, 202048, bias=False, device="cuda", dtype=dtype).requires_grad_(False),
        "attn_lora": attn_lora,
        "router_w": router_w,
        "router_w_cat3": split3_bf16_weight(router_w),
    }
    for tokens in args.tokens:
        _bench_for_tokens(tokens, args.calls, modules, dtype)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
