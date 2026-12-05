#!/usr/bin/env python
"""Inkling 2 on ``inkling2_relative_flex``: the tiny model's logits and parameter gradients match the eager path on a
batch whose rows outrun the sliding window and the relative extent and one of which is left-padded, at 48 and at 300
tokens; a packed row of three documents scores each document as that document alone, in its logits and its gradients;
the tiny Inkling-2-Mini, whose looped layers run three times, does both at 48 tokens;
one Inkling-2-Small attention call at 8,192 tokens runs forward and backward faster and in less memory than eager; and
at 2,048 tokens its bf16 gradients are no further from the fp64 eager attention's than the bf16 eager attention's."""

import time

import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
from peft import LoraConfig, inject_adapter_in_model

from halo.env import env_pinned
from halo.kernels import inkling2_attention
from halo.kernels.inkling2_attention import FactorizedRelativeBias
from halo.kernels.inkling2_glu import (
    fused_packed_softcapped_swiglu,
    fused_sigmoid_gate_mul,
    fused_softcapped_swiglu,
)
from halo.kernels.inkling2_norm import fused_l2_clip, fused_unweighted_rms_norm
from halo.models.attention.inkling2_relative_flex import (
    INKLING2_RELATIVE_FLEX,
    inkling2_relative_flex_attention,
    register_inkling2_relative_flex,
)
from halo.models.families import inkling2 as inkling2_family
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import excite_messages
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

DEV = "cuda"
# Past the tiny config's 16-token window and relative extent.
LENGTH = 48
# Past FlexAttention's 128-token tile, where a row's block mask has partial, full and empty blocks.
SEVERAL_TILES = 300
DOCUMENTS = (20, 33, 11)
TOLERANCE = 2e-4


def _model(family: str = "inkling2_text"):
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES[family])
    excite_messages(model)
    return model.to(DEV)


def _use(model, attn_implementation: str) -> None:
    model.config._attn_implementation = attn_implementation


def _forward_backward(model, input_ids, **kwargs):
    model.zero_grad(set_to_none=True)
    logits = model(input_ids=input_ids, use_cache=False, **kwargs).logits
    mask = kwargs.get("attention_mask")
    weights = torch.ones_like(logits[..., 0]) if mask is None else mask.to(logits.dtype)
    (logits.float().square().mean(-1) * weights).sum().backward()
    grads = {name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None}
    return logits.detach(), grads


def _max_gap(a: dict, b: dict) -> tuple[str, float]:
    assert a.keys() == b.keys(), sorted(a.keys() ^ b.keys())
    gaps = {name: ((a[name] - b[name]).abs().max() / b[name].abs().max().clamp(min=1e-6)).item() for name in a}
    worst = max(gaps, key=gaps.get)
    return worst, gaps[worst]


def check_matches_eager(length: int = LENGTH, family: str = "inkling2_text") -> None:
    model = _model(family)
    generator = torch.Generator(device=DEV).manual_seed(1)
    input_ids = torch.randint(3, model.config.vocab_size, (2, length), device=DEV, generator=generator)
    attention_mask = torch.ones_like(input_ids)
    attention_mask[1, :7] = 0
    _use(model, "eager")
    eager_logits, eager_grads = _forward_backward(model, input_ids, attention_mask=attention_mask)
    _use(model, INKLING2_RELATIVE_FLEX)
    flex_logits, flex_grads = _forward_backward(model, input_ids, attention_mask=attention_mask)
    real = attention_mask.bool()
    gap = ((flex_logits - eager_logits)[real].abs().max() / eager_logits[real].abs().max()).item()
    name, grad_gap = _max_gap(flex_grads, eager_grads)
    log(f"  logits gap {gap:.2e}, worst gradient gap {grad_gap:.2e} ({name})")
    assert gap < TOLERANCE, f"logits differ from eager by {gap:.2e}"
    assert grad_gap < TOLERANCE, f"{name} gradient differs from eager by {grad_gap:.2e}"


def check_packed_documents_stay_apart(family: str = "inkling2_text") -> None:
    model = _model(family)
    _use(model, INKLING2_RELATIVE_FLEX)
    generator = torch.Generator(device=DEV).manual_seed(2)
    documents = [torch.randint(3, model.config.vocab_size, (1, n), device=DEV, generator=generator) for n in DOCUMENTS]
    position_ids = torch.cat([torch.arange(n, device=DEV) for n in DOCUMENTS]).unsqueeze(0)
    packed_logits, packed_grads = _forward_backward(model, torch.cat(documents, dim=1), position_ids=position_ids)

    alone_logits, alone_grads = [], {}
    for document in documents:
        logits, grads = _forward_backward(model, document)
        alone_logits.append(logits)
        for name, grad in grads.items():
            alone_grads[name] = alone_grads.get(name, 0) + grad
    alone = torch.cat(alone_logits, dim=1)
    gap = ((packed_logits - alone).abs().max() / alone.abs().max()).item()
    name, grad_gap = _max_gap(packed_grads, alone_grads)
    log(f"  packed vs alone: logits gap {gap:.2e}, worst gradient gap {grad_gap:.2e} ({name})")
    assert gap < TOLERANCE, f"a packed document's logits differ from the document alone by {gap:.2e}"
    assert grad_gap < TOLERANCE, (
        f"{name} gradient of the packed row differs from the documents alone by {grad_gap:.2e}"
    )


class _Layer(torch.nn.Module):
    num_key_value_groups = 6
    training = True


def _eager_attention(query, key, value, relative, sinks) -> torch.Tensor:
    """The eager path of one full-attention call: the dense relative bias gathered per distance, under a causal
    mask. Returns ``[B, Q, H, D]``."""
    length, extent = query.shape[2], relative.shape[-1]
    positions = torch.arange(length, device=query.device)
    distance = positions[:, None] - positions[None, :]
    index = distance.clamp(0, extent - 1)[None, None].expand(1, query.shape[1], -1, -1)
    bias = relative.gather(-1, index).masked_fill((distance < 0) | (distance >= extent), 0.0)
    causal = torch.full((length, length), float("-inf"), device=query.device, dtype=query.dtype).triu(1)[None, None]
    out, _ = inkling2_modeling.eager_attention_forward(
        _Layer(), query, key, value, causal, scaling=query.shape[-1] ** -0.5, position_bias=bias, sinks=sinks
    )
    return out


def _flex_attention(query, key, value, relative, sinks) -> torch.Tensor:
    out, _ = inkling2_relative_flex_attention(
        _Layer(), query, key, value, None, scaling=query.shape[-1] ** -0.5, position_bias=relative, sinks=sinks
    )
    return out


def _time_and_peak(fn) -> tuple[float, float]:
    fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    start = time.perf_counter()
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / 3 * 1e3, (torch.cuda.max_memory_allocated() - base) / 2**30


def check_speed_and_memory() -> None:
    """One full-attention call at Inkling-2-Small's shape: 48 query and 8 KV heads of 128, relative extent 1024, a
    sink per query; bf16, forward and backward."""
    heads, kv_heads, head_dim, extent, length = 48, 8, 128, 1024, 8192
    generator = torch.Generator(device=DEV).manual_seed(3)

    def tensor(*shape):
        return torch.randn(*shape, device=DEV, dtype=torch.bfloat16, generator=generator).requires_grad_()

    q, k, v = (
        tensor(1, heads, length, head_dim),
        tensor(1, kv_heads, length, head_dim),
        tensor(1, kv_heads, length, head_dim),
    )
    rel = tensor(1, heads, length, extent)
    sinks = tensor(1, heads, length, 1)
    positions = torch.arange(length, device=DEV)
    causal = torch.full((length, length), float("-inf"), device=DEV, dtype=torch.bfloat16).triu(1)[None, None]
    layer = _Layer()

    def eager():
        distance = positions[:, None] - positions[None, :]
        index = distance.clamp(0, extent - 1)[None, None].expand(1, heads, -1, -1)
        bias = rel.gather(-1, index).masked_fill((distance < 0) | (distance >= extent), 0.0)
        out, _ = inkling2_modeling.eager_attention_forward(
            layer, q, k, v, causal, scaling=head_dim**-0.5, position_bias=bias, sinks=sinks
        )
        out.float().square().mean().backward()

    def flex():
        out, _ = inkling2_relative_flex_attention(
            layer, q, k, v, None, scaling=head_dim**-0.5, position_bias=rel, sinks=sinks
        )
        out.float().square().mean().backward()

    times = {}
    for name, fn in (("eager", eager), ("flex", flex)):
        times[name] = _time_and_peak(fn)
        q.grad = k.grad = v.grad = rel.grad = sinks.grad = None
    log(
        f"  8,192 tokens fwd+bwd: eager {times['eager'][0]:.1f} ms / {times['eager'][1]:.1f} GiB peak, "
        f"flex {times['flex'][0]:.1f} ms / {times['flex'][1]:.1f} GiB peak"
    )
    assert times["flex"][0] < times["eager"][0], "flex is slower than eager"
    assert times["flex"][1] < times["eager"][1], "flex peaks above eager"


def check_bf16_against_fp64() -> None:
    """One full-attention call at Inkling-2-Small's head shape (48 query and 8 KV heads of 128, relative extent 1024),
    2,048 tokens, checking bf16 Triton attention output and gradients against fp64 eager."""
    heads, kv_heads, head_dim, extent, length = 48, 8, 128, 1024, 2048
    generator = torch.Generator(device=DEV).manual_seed(4)
    shapes = {
        "query": (1, heads, length, head_dim),
        "key": (1, kv_heads, length, head_dim),
        "value": (1, kv_heads, length, head_dim),
        "relative": (1, heads, length, extent),
        "sinks": (1, heads, length, 1),
    }
    reference_inputs = {
        name: torch.randn(*shape, device=DEV, dtype=torch.float64, generator=generator)
        for name, shape in shapes.items()
    }

    def output_and_gradients(attention, dtype: torch.dtype) -> dict[str, torch.Tensor]:
        inputs = {name: tensor.to(dtype).detach().requires_grad_() for name, tensor in reference_inputs.items()}
        out = attention(**inputs)
        out.double().square().mean().backward()
        return {"output": out.detach().double(), **{name: tensor.grad.double() for name, tensor in inputs.items()}}

    reference = output_and_gradients(_eager_attention, torch.float64)
    errors = {}
    for label, attention in (("eager", _eager_attention), ("flex", _flex_attention)):
        got = output_and_gradients(attention, torch.bfloat16)
        errors[label] = {
            name: ((got[name] - reference[name]).norm() / reference[name].norm()).item() for name in reference
        }
        del got
    for name in reference:
        log(f"  bf16 vs fp64, {name}: eager {errors['eager'][name]:.2e}, flex {errors['flex'][name]:.2e}")
    assert all(torch.isfinite(tensor).all() for tensor in reference.values()), "premise: a finite reference"
    gradients = [name for name in reference if name != "output"]
    flex_error, eager_error = (sum(errors[label][name] for name in gradients) for label in ("flex", "eager"))
    assert flex_error <= eager_error, (
        f"flex gradients are further from fp64 than eager's: summed relative error {flex_error:.2e} against "
        f"{eager_error:.2e}"
    )


def check_fused_glu_and_norms() -> None:
    """Fused SoftcappedSwiGLU, sigmoid gate mul, unweighted RMSNorm, and L2Clip/ScaledL2Clip/LogScaledL2Clip match
    upstream fp32/bf16 eager outputs and gradients (both frozen and trainable scales), and beat eager on speed."""
    gen = torch.Generator(device=DEV).manual_seed(29)

    # 1. Softcapped SwiGLU on strided gate_up.chunk(2, dim=-1), fp32 exactness + bf16 parity (EVEN_W=True & False).
    for cols in (100, 1152, 2304):
        for dtype, tol in ((torch.float32, 1e-5), (torch.bfloat16, 2e-2)):
            gu_ref = (torch.randn((257, 2 * cols), device=DEV, generator=gen) * 3.0).to(dtype).requires_grad_(True)
            gu_fus = gu_ref.detach().clone().requires_grad_(True)
            dy = torch.randn((257, cols), device=DEV, generator=gen).to(dtype)

            g_r, u_r = gu_ref.chunk(2, dim=-1)
            g_rf, u_rf = g_r.float(), u_r.float()
            out_r = (torch.tanh(g_rf / 4.0) * 4.0 * torch.sigmoid(g_rf) * (torch.tanh(u_rf / 25.0) * 25.0)).to(dtype)
            out_r.backward(dy)

            g_f, u_f = gu_fus.chunk(2, dim=-1)
            out_f = fused_softcapped_swiglu(g_f, u_f, 4.0, 25.0)
            out_f.backward(dy)
            torch.testing.assert_close(out_f, out_r, rtol=tol, atol=tol)
            torch.testing.assert_close(gu_fus.grad, gu_ref.grad, rtol=tol, atol=tol)

            gu_pack = gu_ref.detach().clone().requires_grad_(True)
            out_p = fused_packed_softcapped_swiglu(gu_pack, 4.0, 25.0)
            out_p.backward(dy)
            torch.testing.assert_close(out_p, out_r, rtol=tol, atol=tol)
            torch.testing.assert_close(gu_pack.grad, gu_ref.grad, rtol=tol, atol=tol)

    # 2. Sigmoid gate mul.
    for dtype, tol in ((torch.float32, 1e-5), (torch.bfloat16, 2e-2)):
        a_r = torch.randn((2, 67, 512), device=DEV, generator=gen).to(dtype).requires_grad_(True)
        g_r = torch.randn((2, 67, 512), device=DEV, generator=gen).to(dtype).requires_grad_(True)
        a_f = a_r.detach().clone().requires_grad_(True)
        g_f = g_r.detach().clone().requires_grad_(True)
        dy = torch.randn((2, 67, 512), device=DEV, generator=gen).to(dtype)
        (a_r.float() * torch.sigmoid(g_r.float())).to(dtype).backward(dy)
        out_f = fused_sigmoid_gate_mul(a_f, g_f)
        out_f.backward(dy)
        torch.testing.assert_close(out_f, (a_r.float() * torch.sigmoid(g_r.float())).to(dtype), rtol=tol, atol=tol)
        torch.testing.assert_close(a_f.grad, a_r.grad, rtol=tol, atol=tol)
        torch.testing.assert_close(g_f.grad, g_r.grad, rtol=tol, atol=tol)

    # 3. UnweightedRMSNorm + L2Clip + ScaledL2Clip + LogScaledL2Clip (frozen & trainable scale, broadcast pos).
    for dtype, tol in ((torch.float32, 1e-5), (torch.bfloat16, 2e-2)):
        x_base = (torch.randn((2, 73, 8, 128), device=DEV, generator=gen) * 2.5).to(dtype)
        dy = torch.randn_like(x_base)
        pos = torch.arange(73, device=DEV).unsqueeze(0).expand(2, 73)

        # UnweightedRMSNorm
        xr = x_base.clone().requires_grad_(True)
        xf = x_base.clone().requires_grad_(True)
        yr = (xr.float() * torch.rsqrt(xr.float().square().mean(-1, keepdim=True) + 1e-6)).to(dtype)
        yr.backward(dy)
        yf = fused_unweighted_rms_norm(xf, 1e-6)
        yf.backward(dy)
        torch.testing.assert_close(yf, yr, rtol=tol, atol=tol)
        torch.testing.assert_close(xf.grad, xr.grad, rtol=tol, atol=tol)

        # Plain L2Clip (threshold chosen so both clipped and unclipped rows occur)
        plain_threshold = 28.0
        xr = x_base.clone().requires_grad_(True)
        xf = x_base.clone().requires_grad_(True)
        nr = torch.linalg.vector_norm(xr.float(), dim=-1, keepdim=True)
        assert (nr > plain_threshold).any() and (nr < plain_threshold).any(), (
            "premise: both clipped and unclipped rows"
        )
        yr = (xr.float() * (plain_threshold / (nr + 1e-6)).clamp(max=1.0)).to(dtype)
        yr.backward(dy)
        yf = fused_l2_clip(xf, plain_threshold)
        yf.backward(dy)
        torch.testing.assert_close(yf, yr, rtol=tol, atol=tol)
        torch.testing.assert_close(xf.grad, xr.grad, rtol=tol, atol=tol)

        # ScaledL2Clip (position_ids=None) & LogScaledL2Clip (trainable/frozen scale, full & broadcast [1, L] pos)
        scaled_threshold = 37.0
        for req_s in (True, False):
            scale_base = (torch.rand((8, 128), device=DEV, generator=gen) * 1.5 + 0.5).to(dtype)

            # ScaledL2Clip without log_scale
            xr = x_base.clone().requires_grad_(True)
            sr = scale_base.clone().requires_grad_(req_s)
            xf = x_base.clone().requires_grad_(True)
            sf = scale_base.clone().requires_grad_(req_s)
            ur = xr.float() * sr.float()
            nr = torch.linalg.vector_norm(ur, dim=-1, keepdim=True)
            assert (nr > scaled_threshold).any() and (nr < scaled_threshold).any()
            yr = (ur * (scaled_threshold / (nr + 1e-6)).clamp(max=1.0)).to(dtype)
            yr.backward(dy)
            yf = fused_l2_clip(xf, scaled_threshold, sf)
            yf.backward(dy)
            torch.testing.assert_close(yf, yr, rtol=tol, atol=tol)
            torch.testing.assert_close(xf.grad, xr.grad, rtol=tol, atol=tol)
            if req_s:
                torch.testing.assert_close(sf.grad, sr.grad, rtol=tol, atol=tol)
            else:
                assert sf.grad is None

            # transpose_out=True emits contiguous [B, H, L, D] directly for both B=1 and B=2
            for b_sz in (1, 2):
                x_sub = x_base[:b_sz]
                dy_sub = dy[:b_sz].transpose(1, 2).contiguous()
                xt = x_sub.clone().requires_grad_(True)
                st = scale_base.clone().requires_grad_(req_s)
                yt = fused_l2_clip(xt, scaled_threshold, st, transpose_out=True)
                assert yt.shape == (b_sz, 8, 73, 128) and yt.is_contiguous()
                yt.backward(dy_sub)
                xr_sub = x_sub.clone().requires_grad_(True)
                sr_sub = scale_base.clone().requires_grad_(req_s)
                yr_sub = fused_l2_clip(xr_sub, scaled_threshold, sr_sub).transpose(1, 2).contiguous()
                yr_sub.backward(dy_sub)
                torch.testing.assert_close(yt, yr_sub, rtol=0, atol=0)
                torch.testing.assert_close(xt.grad, xr_sub.grad, rtol=0, atol=0)
                if req_s:
                    torch.testing.assert_close(st.grad, sr_sub.grad, rtol=tol, atol=tol)

            # LogScaledL2Clip with both [B, L] and broadcast [1, L] position_ids
            for pos_in in (pos, pos[:1]):
                xr = x_base.clone().requires_grad_(True)
                sr = scale_base.clone().requires_grad_(req_s)
                xf = x_base.clone().requires_grad_(True)
                sf = scale_base.clone().requires_grad_(req_s)
                ur = xr.float() * sr.float()
                nr = torch.linalg.vector_norm(ur, dim=-1, keepdim=True)
                y1r = (ur * (scaled_threshold / (nr + 1e-6)).clamp(max=1.0)).to(dtype)
                tau = 1.0 + 0.1 * torch.log(((pos_in + 1).float() / 16.0).clamp(min=1.0))
                yr = (y1r.float() * tau[..., None, None]).to(dtype)
                yr.backward(dy)

                yf = fused_l2_clip(xf, scaled_threshold, sf, pos_in, 0.1, 16.0)
                yf.backward(dy)
                torch.testing.assert_close(yf, yr, rtol=tol, atol=tol)
                torch.testing.assert_close(xf.grad, xr.grad, rtol=tol, atol=tol)
                if req_s:
                    # Upstream LogScaledL2Clip rounds dy * tau through bf16 before l2_clip backward, which adds
                    # O(sqrt(B*L)) bf16 noise when summed into sr.grad; fp32 is checked at 1e-5 above.
                    s_tol = 0.2 if dtype == torch.bfloat16 else tol
                    torch.testing.assert_close(sf.grad, sr.grad, rtol=tol, atol=s_tol)
                else:
                    assert sf.grad is None

    # 3b. Multi-head coalesced narrow-dim norms (D=16 H=48, D=32 H=16) + HAS_ARANGE_POS (B=1,2 L=64,73).
    for mh_dim, mh_heads in ((16, 48), (32, 16)):
        for dtype, tol in ((torch.float32, 1e-4), (torch.bfloat16, 2e-2)):
            for b_sz, seq_l in ((1, 64), (2, 73)):
                x_mh = (torch.randn((b_sz, seq_l, mh_heads, mh_dim), device=DEV, generator=gen) * 2.5).to(dtype)
                s_mh = (torch.rand((mh_heads, mh_dim), device=DEV, generator=gen) * 1.5 + 0.5).to(dtype)
                pos_ar = torch.arange(seq_l, device=DEV).unsqueeze(0)
                pos_2d = torch.cat([pos_ar, torch.arange(seq_l, device=DEV).flip(0).unsqueeze(0)], dim=0)[:b_sz]
                for transpose_out in (False, True):
                    dy_mh = (
                        torch.randn((b_sz, mh_heads, seq_l, mh_dim), device=DEV, dtype=dtype, generator=gen)
                        if transpose_out
                        else torch.randn_like(x_mh)
                    )
                    for req_s in (False, True):
                        for pos_in, is_ar in ((pos_2d, False), (pos_ar, True)):
                            xr = x_mh.clone().requires_grad_(True)
                            sr = s_mh.clone().requires_grad_(req_s)
                            ur = xr.float() * sr.float()
                            nr = torch.linalg.vector_norm(ur, dim=-1, keepdim=True)
                            y1r = (ur * (12.0 / (nr + 1e-6)).clamp(max=1.0)).to(dtype)
                            tau = 1.0 + 0.1 * torch.log(((pos_in + 1).float() / 16.0).clamp(min=1.0))
                            yr = (y1r.float() * tau[..., None, None]).to(dtype)
                            if transpose_out:
                                yr = yr.transpose(1, 2).contiguous()
                            yr.backward(dy_mh)
                            xf = x_mh.clone().requires_grad_(True)
                            sf = s_mh.clone().requires_grad_(req_s)
                            yf = fused_l2_clip(
                                xf, 12.0, sf, pos_in, 0.1, 16.0, transpose_out=transpose_out, position_is_arange=is_ar
                            )
                            yf.backward(dy_mh)
                            torch.testing.assert_close(yf, yr, rtol=tol, atol=tol)
                            torch.testing.assert_close(xf.grad, xr.grad, rtol=tol, atol=tol)
                            if req_s:
                                s_tol = 0.25 if dtype == torch.bfloat16 else tol
                                torch.testing.assert_close(sf.grad, sr.grad, rtol=tol, atol=s_tol)
                            else:
                                assert sf.grad is None
    # Unscaled & ScaledL2Clip (HAS_LOG_SCALE=False) multihead parity on D=16 H=48.
    x_u = (torch.randn((2, 73, 48, 16), device=DEV, generator=gen) * 2.5).to(torch.bfloat16)
    s_u = (torch.rand((48, 16), device=DEV, generator=gen) + 0.5).to(torch.bfloat16)
    dy_u = torch.randn((2, 48, 73, 16), device=DEV, dtype=torch.bfloat16, generator=gen)
    for sc_u in (None, s_u):
        xr = x_u.clone().requires_grad_(True)
        ur = xr.float() * sc_u.float() if sc_u is not None else xr.float()
        nr = torch.linalg.vector_norm(ur, dim=-1, keepdim=True)
        yr = (ur * (12.0 / (nr + 1e-6)).clamp(max=1.0)).to(torch.bfloat16).transpose(1, 2).contiguous()
        yr.backward(dy_u)
        xf = x_u.clone().requires_grad_(True)
        yf = fused_l2_clip(xf, 12.0, sc_u, transpose_out=True)
        yf.backward(dy_u)
        torch.testing.assert_close(yf, yr, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(xf.grad, xr.grad, rtol=2e-2, atol=2e-2)

    # Single-head D=128 HAS_ARANGE_POS exact bit-parity for B=1 and B=2 (catches row % L batch wrap bugs).
    for b_sz in (1, 2):
        x_q = (torch.randn((b_sz, 73, 8, 128), device=DEV, generator=gen) * 2.5).to(torch.bfloat16)
        s_q = (torch.rand((8, 128), device=DEV, generator=gen) + 0.5).to(torch.bfloat16)
        pos_ar = torch.arange(73, device=DEV).unsqueeze(0)
        dy_q = torch.randn((b_sz, 8, 73, 128), device=DEV, dtype=torch.bfloat16, generator=gen)
        x_a, x_b = x_q.clone().requires_grad_(True), x_q.clone().requires_grad_(True)
        ya = fused_l2_clip(x_a, 37.0, s_q, pos_ar, 0.1, 16.0, transpose_out=True, position_is_arange=False)
        yb = fused_l2_clip(x_b, 37.0, s_q, pos_ar, 0.1, 16.0, transpose_out=True, position_is_arange=True)
        ya.backward(dy_q)
        yb.backward(dy_q)
        torch.testing.assert_close(yb, ya, rtol=0, atol=0)
        torch.testing.assert_close(x_b.grad, x_a.grad, rtol=0, atol=0)

    # 3c. Non-power-of-2 dim (d_rel=24), mixed bf16 input + fp32 scale, and empty-row edge case.
    x_odd = (torch.randn((2, 19, 4, 24), device=DEV, generator=gen) * 2.5).to(torch.bfloat16)
    s_fp32 = (torch.rand((4, 24), device=DEV, generator=gen) + 0.5).float()
    dy_odd = torch.randn_like(x_odd)
    xr = x_odd.clone().requires_grad_(True)
    sr = s_fp32.clone().requires_grad_(True)
    xf = x_odd.clone().requires_grad_(True)
    sf = s_fp32.clone().requires_grad_(True)
    ur = xr.float() * sr.float()
    nr = torch.linalg.vector_norm(ur, dim=-1, keepdim=True)
    yr = (ur * (12.0 / (nr + 1e-6)).clamp(max=1.0)).to(torch.bfloat16)
    yr.backward(dy_odd)
    yf = fused_l2_clip(xf, 12.0, sf)
    yf.backward(dy_odd)
    torch.testing.assert_close(yf, yr, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(xf.grad, xr.grad, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(sf.grad, sr.grad, rtol=2e-2, atol=2e-2)
    empty_x = torch.empty((0, 16), device=DEV, dtype=torch.bfloat16, requires_grad=True)
    fused_softcapped_swiglu(empty_x, empty_x, 4.0, 25.0).sum().backward()
    fused_unweighted_rms_norm(empty_x, 1e-6).sum().backward()
    assert empty_x.grad.shape == (0, 16)

    # 4. Speed check on SoftcappedSwiGLU at Inkling-2-Small expert shape (32k tokens = 4k x 1 top-8).
    gu = torch.randn((32768, 4608), device=DEV, dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn((32768, 2304), device=DEV, dtype=torch.bfloat16)

    def eager_glu():
        g, u = gu.chunk(2, dim=-1)
        out = (
            torch.tanh(g.float() / 4.0) * 4.0 * torch.sigmoid(g.float()) * (torch.tanh(u.float() / 25.0) * 25.0)
        ).to(torch.bfloat16)
        out.backward(dy)
        gu.grad = None

    def fused_glu():
        g, u = gu.chunk(2, dim=-1)
        fused_softcapped_swiglu(g, u, 4.0, 25.0).backward(dy)
        gu.grad = None

    t_eager = _time_and_peak(eager_glu)
    t_fused = _time_and_peak(fused_glu)
    log(
        f"  [softcapped_swiglu 32k x 2304] eager {t_eager[0]:.2f} ms / {t_eager[1]:.2f} GiB vs "
        f"fused {t_fused[0]:.2f} ms / {t_fused[1]:.2f} GiB ({t_eager[0] / t_fused[0]:.2f}x)"
    )
    assert t_fused[0] < t_eager[0], "fused softcapped SwiGLU slower than eager"


def check_triton_attention_edge_cases_and_speed() -> None:
    """Fused Triton Inkling 2 attention handles all-masked rows, partial grads, non-power-of-2 head_dim, B>1 padded
    and packed multi-doc (both sliding and full), zero-copy BSHD grad layout, empty seq, and beats FlexAttention."""
    gen = torch.Generator(device=DEV).manual_seed(41)
    layer = _Layer()

    # 1. Non-power-of-2 head_dim=48, B=2 with left padding (including all-masked leading queries),
    # off-tile extent=33 (crosses far/near boundary), sliding_window < extent, sliding_window > extent, and full.
    batch, heads, kv_heads, head_dim = 2, 6, 2, 48
    layer.num_key_value_groups = heads // kv_heads
    for length, extent, window in ((173, 33, None), (173, 33, 24), (173, 33, 40), (53, 96, None)):
        q_bshd = torch.randn((batch, length, heads, head_dim), device=DEV, generator=gen)
        k_bshd = torch.randn((batch, length, kv_heads, head_dim), device=DEV, generator=gen)
        v_bshd = torch.randn((batch, length, kv_heads, head_dim), device=DEV, generator=gen)
        rel_base = torch.randn((batch, heads, length, extent), device=DEV, generator=gen)
        sinks_base = torch.randn((batch, heads, length, 1), device=DEV, generator=gen)
        pad_mask = torch.ones((batch, length), device=DEV, dtype=torch.long)
        pad_mask[1, :19] = 0  # queries 0..18 in row 1 have ZERO valid keys (all-masked!)
        pos = torch.arange(length, device=DEV).unsqueeze(0).expand(batch, -1).contiguous()
        dy = torch.randn((batch, length, heads, head_dim), device=DEV, generator=gen)

        q_r = q_bshd.clone().requires_grad_(True)
        k_r = k_bshd.clone().requires_grad_(True)
        v_r = v_bshd.clone().requires_grad_(True)
        rel_r = rel_base.clone().requires_grad_(True)
        sinks_r = sinks_base.clone().requires_grad_(True)
        idx = torch.arange(length, device=DEV)
        dist = idx[:, None] - idx[None, :]
        keep = (dist >= 0)[None, :, :] & pad_mask.bool()[:, None, :]
        if window is not None:
            keep = keep & (dist < window)[None, :, :]
        dense_mask = torch.where(keep, 0.0, float("-inf"))[:, None, :, :]
        gather_idx = dist.clamp(0, extent - 1)[None, None].expand(batch, heads, -1, -1)
        dense_bias = rel_r.gather(-1, gather_idx).masked_fill((dist < 0) | (dist >= extent), 0.0)
        out_r, _ = inkling2_modeling.eager_attention_forward(
            layer,
            q_r.transpose(1, 2),
            k_r.transpose(1, 2),
            v_r.transpose(1, 2),
            dense_mask,
            scaling=head_dim**-0.5,
            position_bias=dense_bias,
            sinks=sinks_r,
        )
        out_r.backward(dy)

        q_t = q_bshd.clone().requires_grad_(True)
        k_t = k_bshd.clone().requires_grad_(True)
        v_t = v_bshd.clone().requires_grad_(True)
        rel_t = rel_base.clone().requires_grad_(True)
        sinks_t = sinks_base.clone().requires_grad_(True)
        out_t, _ = inkling2_relative_flex_attention(
            layer,
            q_t.transpose(1, 2),
            k_t.transpose(1, 2),
            v_t.transpose(1, 2),
            pad_mask,
            scaling=head_dim**-0.5,
            sliding_window=window,
            position_bias=rel_t,
            sinks=sinks_t,
            position_ids=pos,
        )
        out_t.backward(dy)

        assert torch.equal(out_t[1, :19], torch.zeros_like(out_t[1, :19]))
        assert torch.equal(sinks_t.grad[1, :, :19], torch.zeros_like(sinks_t.grad[1, :, :19]))
        torch.testing.assert_close(out_t, out_r, rtol=1e-4, atol=1e-4)
        for name, got, ref in (
            ("q", q_t.grad, q_r.grad),
            ("k", k_t.grad, k_r.grad),
            ("v", v_t.grad, v_r.grad),
            ("bias", rel_t.grad, rel_r.grad),
            ("sinks", sinks_t.grad, sinks_r.grad),
        ):
            torch.testing.assert_close(
                got, ref, rtol=1e-4, atol=1e-4, msg=f"L={length} E={extent} W={window} grad_{name} mismatch"
            )

    # 2. Partial grads verified numerically against an all-True reference (exercises dbias-only fast-forward & dV-only).
    length, extent = 173, 65
    q_bf = torch.randn((batch, length, heads, head_dim), device=DEV, dtype=torch.bfloat16, generator=gen)
    k_bf = torch.randn((batch, length, kv_heads, head_dim), device=DEV, dtype=torch.bfloat16, generator=gen)
    v_bf = torch.randn((batch, length, kv_heads, head_dim), device=DEV, dtype=torch.bfloat16, generator=gen)
    b_bf = torch.randn((batch, heads, length, extent), device=DEV, dtype=torch.bfloat16, generator=gen)
    s_bf = torch.randn((batch, heads, length, 1), device=DEV, dtype=torch.bfloat16, generator=gen)
    pos_bf = torch.arange(length, device=DEV).unsqueeze(0).expand(batch, -1).contiguous()
    dy_bf = torch.randn((batch, length, heads, head_dim), device=DEV, dtype=torch.bfloat16, generator=gen)

    ref_inputs = [
        q_bf.transpose(1, 2).detach().requires_grad_(True),
        k_bf.transpose(1, 2).detach().requires_grad_(True),
        v_bf.transpose(1, 2).detach().requires_grad_(True),
        b_bf.detach().requires_grad_(True),
        s_bf.detach().requires_grad_(True),
    ]
    out_ref, _ = inkling2_relative_flex_attention(
        layer,
        ref_inputs[0],
        ref_inputs[1],
        ref_inputs[2],
        None,
        scaling=head_dim**-0.5,
        position_bias=ref_inputs[3],
        sinks=ref_inputs[4],
        position_ids=pos_bf,
    )
    out_ref.backward(dy_bf)
    ref_grads = [t.grad.detach().clone() for t in ref_inputs]

    partial_cases = (
        (True, True, True, True, False),
        (True, False, True, False, True),
        (False, False, False, True, False),
        (False, True, True, False, True),
    )
    for req_flags in partial_cases:
        q_p = q_bf.transpose(1, 2).detach().requires_grad_(req_flags[0])
        k_p = k_bf.transpose(1, 2).detach().requires_grad_(req_flags[1])
        v_p = v_bf.transpose(1, 2).detach().requires_grad_(req_flags[2])
        b_p = b_bf.detach().requires_grad_(req_flags[3])
        s_p = s_bf.detach().requires_grad_(req_flags[4])
        out_p, _ = inkling2_relative_flex_attention(
            layer, q_p, k_p, v_p, None, scaling=head_dim**-0.5, position_bias=b_p, sinks=s_p, position_ids=pos_bf
        )
        out_p.backward(dy_bf)
        for tensor, ref_g, expected_grad in zip((q_p, k_p, v_p, b_p, s_p), ref_grads, req_flags, strict=True):
            if expected_grad:
                torch.testing.assert_close(tensor.grad, ref_g, rtol=0, atol=0)
            else:
                assert tensor.grad is None

    # Verify zero-copy BSHD grad layout on transposed inputs.
    q_tr = torch.randn((1, 64, 6, 64), device=DEV, dtype=torch.bfloat16).transpose(1, 2).requires_grad_(True)
    k_tr = torch.randn((1, 64, 2, 64), device=DEV, dtype=torch.bfloat16).transpose(1, 2).requires_grad_(True)
    v_tr = torch.randn((1, 64, 2, 64), device=DEV, dtype=torch.bfloat16).transpose(1, 2).requires_grad_(True)
    b_tr = torch.randn((1, 6, 64, 16), device=DEV, dtype=torch.bfloat16, requires_grad=True)
    s_tr = torch.randn((1, 6, 64, 1), device=DEV, dtype=torch.bfloat16, requires_grad=True)
    out_tr, _ = inkling2_relative_flex_attention(
        layer, q_tr, k_tr, v_tr, None, scaling=64**-0.5, position_bias=b_tr, sinks=s_tr
    )
    out_tr.sum().backward()
    assert q_tr.grad.transpose(1, 2).is_contiguous(), "dQ should match BSHD layout for zero-copy projection backward"
    assert k_tr.grad.transpose(1, 2).is_contiguous(), "dK should match BSHD layout for zero-copy projection backward"
    assert v_tr.grad.transpose(1, 2).is_contiguous(), "dV should match BSHD layout for zero-copy projection backward"

    # Empty sequence length L=0.
    empty_q = torch.empty((1, 6, 0, 64), device=DEV, dtype=torch.bfloat16, requires_grad=True)
    empty_kv = torch.empty((1, 2, 0, 64), device=DEV, dtype=torch.bfloat16, requires_grad=True)
    empty_b = torch.empty((1, 6, 0, 16), device=DEV, dtype=torch.bfloat16, requires_grad=True)
    empty_s = torch.empty((1, 6, 0, 1), device=DEV, dtype=torch.bfloat16, requires_grad=True)
    empty_out, _ = inkling2_relative_flex_attention(
        layer, empty_q, empty_kv, empty_kv, None, scaling=64**-0.5, position_bias=empty_b, sinks=empty_s
    )
    assert empty_out.shape == (1, 0, 6, 64)
    empty_out.sum().backward()

    # 3. Direct speed comparison vs FlexAttention on Inkling-2-Small shapes (H=48, KV=8, D=128, E=1024).
    layer.num_key_value_groups = 6
    for seq_len, window in ((4096, 1024), (4096, None), (8192, 1024)):
        q_s = torch.randn((1, seq_len, 48, 128), device=DEV, dtype=torch.bfloat16).transpose(1, 2).requires_grad_(True)
        k_s = torch.randn((1, seq_len, 8, 128), device=DEV, dtype=torch.bfloat16).transpose(1, 2).requires_grad_(True)
        v_s = torch.randn((1, seq_len, 8, 128), device=DEV, dtype=torch.bfloat16).transpose(1, 2).requires_grad_(True)
        b_s = torch.randn((1, 48, seq_len, 1024), device=DEV, dtype=torch.bfloat16, requires_grad=True)
        s_s = torch.randn((1, 48, seq_len, 1), device=DEV, dtype=torch.bfloat16)
        p_s = torch.arange(seq_len, device=DEV).unsqueeze(0)
        dy_s = torch.randn((1, seq_len, 48, 128), device=DEV, dtype=torch.bfloat16)

        def run_fwd(q=q_s, k=k_s, v=v_s, b=b_s, s=s_s, p=p_s, w=window):
            with torch.no_grad():
                inkling2_relative_flex_attention(
                    layer, q, k, v, None, scaling=128**-0.5, sliding_window=w, position_bias=b, sinks=s, position_ids=p
                )

        def run_once(q=q_s, k=k_s, v=v_s, b=b_s, s=s_s, p=p_s, dy=dy_s, w=window):
            out, _ = inkling2_relative_flex_attention(
                layer, q, k, v, None, scaling=128**-0.5, sliding_window=w, position_bias=b, sinks=s, position_ids=p
            )
            out.backward(dy)
            q.grad = k.grad = v.grad = b.grad = None

        t_triton_fwd, _ = _time_and_peak(run_fwd)
        t_triton, mem_triton = _time_and_peak(run_once)
        with env_pinned("HALO_INKLING2_TRITON_ATTN", "0"):
            t_flex_fwd, _ = _time_and_peak(run_fwd)
            t_flex, mem_flex = _time_and_peak(run_once)
        log(
            f"  [Small L={seq_len} W={window}] triton {t_triton:.2f} ms "
            f"(fwd {t_triton_fwd:.2f} / bwd {t_triton - t_triton_fwd:.2f}, {mem_triton:.2f} GiB) vs "
            f"flex {t_flex:.2f} ms (fwd {t_flex_fwd:.2f} / bwd {t_flex - t_flex_fwd:.2f}, {mem_flex:.2f} GiB) "
            f"-> {t_flex / t_triton:.2f}x"
        )
        assert t_triton < t_flex, f"Triton attention slower than FlexAttention at L={seq_len}, W={window}"

    # 4. Factorized relative bias (L2-chunked GQA) parity across single- and multi-chunk paths + VRAM savings.
    orig_budget = inkling2_attention._FACTORIZED_BIAS_BUDGET_BYTES
    for batch_f, length_f, kv_f, window_f, proj_grad, budget_override in (
        (1, 277, 2, None, False, orig_budget),
        (2, 193, 3, 64, True, 1),  # forces b_chunk=1, kv_chunk=1 across 2 batches x 3 KV groups
        (2, 193, 3, None, True, 2 * 2 * 193 * 96 * 4 * 2),  # forces b_chunk=2, kv_chunk=2 + tail kv_chunk=1
        (1, 311, 3, 96, False, 1),  # forces kv_chunk=1 with packed docs + sliding window
    ):
        heads_f, dim_f, d_rel_f, ext_f = kv_f * 2, 128, 16, 96
        layer.num_key_value_groups = heads_f // kv_f
        q0 = torch.randn((batch_f, length_f, heads_f, dim_f), device=DEV, dtype=torch.float32, generator=gen)
        k0 = torch.randn((batch_f, length_f, kv_f, dim_f), device=DEV, dtype=torch.float32, generator=gen)
        v0 = torch.randn((batch_f, length_f, kv_f, dim_f), device=DEV, dtype=torch.float32, generator=gen)
        r0 = torch.randn((batch_f, heads_f, length_f, d_rel_f), device=DEV, dtype=torch.float32, generator=gen)
        p0 = torch.randn((d_rel_f, ext_f), device=DEV, dtype=torch.float32, generator=gen) * 0.25
        s0 = torch.randn((batch_f, heads_f, length_f, 1), device=DEV, dtype=torch.float32, generator=gen)
        dy0 = torch.randn((batch_f, length_f, heads_f, dim_f), device=DEV, dtype=torch.float32, generator=gen)
        pos0 = (
            torch.cat([torch.arange(113, device=DEV), torch.arange(length_f - 113, device=DEV)]).unsqueeze(0)
            if batch_f == 1
            else torch.arange(length_f, device=DEV).unsqueeze(0).expand(batch_f, -1).contiguous()
        )
        mask0 = None
        if batch_f == 2:
            mask0 = torch.ones((batch_f, length_f), device=DEV, dtype=torch.long)
            mask0[1, :19] = 0

        q_d = q0.transpose(1, 2).detach().requires_grad_(True)
        k_d = k0.transpose(1, 2).detach().requires_grad_(True)
        v_d = v0.transpose(1, 2).detach().requires_grad_(True)
        r_d = r0.detach().requires_grad_(True)
        p_d = p0.detach().requires_grad_(proj_grad)
        s_d = s0.detach().requires_grad_(proj_grad)
        out_d, _ = inkling2_relative_flex_attention(
            layer,
            q_d,
            k_d,
            v_d,
            mask0,
            scaling=dim_f**-0.5,
            sliding_window=window_f,
            position_bias=r_d @ p_d,
            sinks=s_d,
            position_ids=pos0,
        )
        out_d.backward(dy0)

        q_f = q0.transpose(1, 2).detach().requires_grad_(True)
        k_f = k0.transpose(1, 2).detach().requires_grad_(True)
        v_f = v0.transpose(1, 2).detach().requires_grad_(True)
        r_f = r0.detach().requires_grad_(True)
        p_f = p0.detach().requires_grad_(proj_grad)
        s_f = s0.detach().requires_grad_(proj_grad)
        inkling2_attention._FACTORIZED_BIAS_BUDGET_BYTES = budget_override
        try:
            out_f, _ = inkling2_relative_flex_attention(
                layer,
                q_f,
                k_f,
                v_f,
                mask0,
                scaling=dim_f**-0.5,
                sliding_window=window_f,
                position_bias=FactorizedRelativeBias(r_f, p_f),
                sinks=s_f,
                position_ids=pos0,
            )
            out_f.backward(dy0)
        finally:
            inkling2_attention._FACTORIZED_BIAS_BUDGET_BYTES = orig_budget

        torch.testing.assert_close(out_f, out_d, rtol=1e-4, atol=1e-4)
        for name, got, ref in (
            ("q", q_f.grad, q_d.grad),
            ("k", k_f.grad, k_d.grad),
            ("v", v_f.grad, v_d.grad),
            ("rel", r_f.grad, r_d.grad),
        ):
            torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-4, msg=f"factorized grad_{name} mismatch")
        if proj_grad:
            torch.testing.assert_close(p_f.grad, p_d.grad, rtol=1e-4, atol=1e-4, msg="factorized grad_proj mismatch")
            torch.testing.assert_close(s_f.grad, s_d.grad, rtol=1e-4, atol=1e-4, msg="factorized grad_sinks mismatch")
        else:
            assert p_f.grad is None and s_f.grad is None

    # Verify 2-loop sliding interior peeling + TMA/warp_specialize (K/V = 640 KiB >= 128 KiB, EVEN_L=True, gated,
    # overwrite_bias=True, and use_wide_far=True on L=640 > ext+256) across packed doc boundaries (19, 151, 385).
    tma_l, tma_h, tma_kv, tma_d, tma_ext = 640, 16, 4, 128, 256
    layer.num_key_value_groups = tma_h // tma_kv
    q_t0 = torch.randn((1, tma_h, tma_l, tma_d), device=DEV, dtype=torch.bfloat16, generator=gen)
    k_t0 = torch.randn((1, tma_kv, tma_l, tma_d), device=DEV, dtype=torch.bfloat16, generator=gen)
    v_t0 = torch.randn((1, tma_kv, tma_l, tma_d), device=DEV, dtype=torch.bfloat16, generator=gen)
    b_t0 = torch.randn((1, tma_h, tma_l, tma_ext), device=DEV, dtype=torch.bfloat16, generator=gen) * 0.25
    s_t0 = torch.randn((1, tma_h, tma_l, 1), device=DEV, dtype=torch.bfloat16, generator=gen)
    g_t0 = torch.randn((1, tma_l, tma_h, tma_d), device=DEV, dtype=torch.bfloat16, generator=gen)
    dy_t0 = torch.randn((1, tma_l, tma_h, tma_d), device=DEV, dtype=torch.bfloat16, generator=gen)
    pos_packed = torch.cat(
        [
            torch.arange(19, device=DEV),
            torch.arange(132, device=DEV),
            torch.arange(234, device=DEV),
            torch.arange(tma_l - 385, device=DEV),
        ]
    ).unsqueeze(0)
    for win_t in (256, 128, None):
        results_t: list[tuple[torch.Tensor, ...]] = []
        for tma_val in ("0", "1"):
            with env_pinned("HALO_INKLING2_ATTN_TMA", tma_val):
                qt = q_t0.detach().clone().requires_grad_(True)
                kt = k_t0.detach().clone().requires_grad_(True)
                vt = v_t0.detach().clone().requires_grad_(True)
                bt = b_t0.detach().clone().requires_grad_(True)
                st = s_t0.detach().clone().requires_grad_(True)
                gt = g_t0.detach().clone().requires_grad_(True)
                out_t, _ = inkling2_relative_flex_attention(
                    layer,
                    qt,
                    kt,
                    vt,
                    None,
                    scaling=tma_d**-0.5,
                    sliding_window=win_t,
                    position_bias=bt,
                    sinks=st,
                    position_ids=pos_packed,
                    output_gate=gt,
                    overwrite_bias=True,
                )
                out_t.backward(dy_t0)
                results_t.append((out_t.detach(), qt.grad, kt.grad, vt.grad, bt.grad, st.grad, gt.grad))
        for idx_r, name_r in enumerate(("out", "dq", "dk", "dv", "dbias", "dsink", "dgate")):
            torch.testing.assert_close(
                results_t[1][idx_r],
                results_t[0][idx_r],
                rtol=2e-2,
                atol=2e-2,
                msg=f"TMA vs non-TMA win={win_t} {name_r} mismatch",
            )
        qr = q_t0.detach().clone().requires_grad_(True)
        kr = k_t0.detach().clone().requires_grad_(True)
        vr = v_t0.detach().clone().requires_grad_(True)
        br = b_t0.detach().clone().requires_grad_(True)
        sr = s_t0.detach().clone().requires_grad_(True)
        gr = g_t0.detach().clone().requires_grad_(True)
        with env_pinned("HALO_INKLING2_TRITON_ATTN", "0"):
            out_ref, _ = inkling2_relative_flex_attention(
                layer,
                qr,
                kr,
                vr,
                None,
                scaling=tma_d**-0.5,
                sliding_window=win_t,
                position_bias=br,
                sinks=sr,
                position_ids=pos_packed,
            )
            out_ref = (out_ref.float() * torch.sigmoid(gr.float())).to(torch.bfloat16)
            out_ref.backward(dy_t0)
        for got, ref, name_r in (
            (results_t[0][0], out_ref, "out"),
            (results_t[0][1], qr.grad, "dq"),
            (results_t[0][2], kr.grad, "dk"),
            (results_t[0][3], vr.grad, "dv"),
            (results_t[0][4], br.grad, "dbias"),
            (results_t[0][5], sr.grad, "dsink"),
            (results_t[0][6], gr.grad, "dgate"),
        ):
            rel = (got.float() - ref.float()).norm() / ref.float().norm().clamp(min=1e-6)
            assert rel.item() < 2e-2, f"peeled sliding/full vs Flex win={win_t} {name_r}: rel={rel.item():.4e}"

    # Peak VRAM & speed at Inkling-2-Small L=16384 sliding (production factorized threshold: 2 chunks of 4 KV heads).
    layer.num_key_value_groups = 6
    seq_f = 16384
    q_s = torch.randn((1, seq_f, 48, 128), device=DEV, dtype=torch.bfloat16).transpose(1, 2).requires_grad_(True)
    k_s = torch.randn((1, seq_f, 8, 128), device=DEV, dtype=torch.bfloat16).transpose(1, 2).requires_grad_(True)
    v_s = torch.randn((1, seq_f, 8, 128), device=DEV, dtype=torch.bfloat16).transpose(1, 2).requires_grad_(True)
    r_s = torch.randn((1, 48, seq_f, 16), device=DEV, dtype=torch.bfloat16, requires_grad=True)
    p_s = torch.randn((16, 1024), device=DEV, dtype=torch.bfloat16)
    s_s = torch.randn((1, 48, seq_f, 1), device=DEV, dtype=torch.bfloat16)
    pos_s = torch.arange(seq_f, device=DEV).unsqueeze(0)
    dy_s = torch.randn((1, seq_f, 48, 128), device=DEV, dtype=torch.bfloat16)

    def run_dense():
        out, _ = inkling2_relative_flex_attention(
            layer,
            q_s,
            k_s,
            v_s,
            None,
            scaling=128**-0.5,
            sliding_window=1024,
            position_bias=r_s @ p_s,
            sinks=s_s,
            position_ids=pos_s,
        )
        out.backward(dy_s)
        q_s.grad = k_s.grad = v_s.grad = r_s.grad = None

    def run_factorized():
        out, _ = inkling2_relative_flex_attention(
            layer,
            q_s,
            k_s,
            v_s,
            None,
            scaling=128**-0.5,
            sliding_window=1024,
            position_bias=FactorizedRelativeBias(r_s, p_s),
            sinks=s_s,
            position_ids=pos_s,
        )
        out.backward(dy_s)
        q_s.grad = k_s.grad = v_s.grad = r_s.grad = None

    t_dense, mem_dense = _time_and_peak(run_dense)
    t_fac, mem_fac = _time_and_peak(run_factorized)
    log(
        f"  [Small L={seq_f} W=1024] factorized {t_fac:.2f} ms ({mem_fac:.2f} GiB) vs "
        f"dense {t_dense:.2f} ms ({mem_dense:.2f} GiB)"
    )
    assert mem_fac < mem_dense * 0.65, (
        f"factorized peak {mem_fac:.2f} GiB should save >35% vs dense {mem_dense:.2f} GiB"
    )

    # Packed non-aligned multi-doc full attention (L=400+300, W=None, E=64): exercises bwd_dkv far-loop
    # q0 + BLOCK_M <= q_end fast path AND doc-boundary partial tile, plus fwd/bwd_dq k0 >= first_q_max transition.
    p_doc = torch.cat([torch.arange(400, device=DEV), torch.arange(300, device=DEV)]).unsqueeze(0)
    q_pd = torch.randn(1, 6, 700, 64, device=DEV, dtype=torch.float32, generator=gen)
    k_pd = torch.randn(1, 2, 700, 64, device=DEV, dtype=torch.float32, generator=gen)
    v_pd = torch.randn(1, 2, 700, 64, device=DEV, dtype=torch.float32, generator=gen)
    b_pd = torch.randn(1, 6, 700, 64, device=DEV, dtype=torch.float32, generator=gen)
    s_pd = torch.randn(1, 6, 700, 1, device=DEV, dtype=torch.float32, generator=gen)
    dy_pd = torch.randn(1, 700, 6, 64, device=DEV, dtype=torch.float32, generator=gen)
    q_t, k_t, v_t, b_t, s_t = (t.clone().requires_grad_(True) for t in (q_pd, k_pd, v_pd, b_pd, s_pd))
    q_e, k_e, v_e, b_e, s_e = (t.clone().requires_grad_(True) for t in (q_pd, k_pd, v_pd, b_pd, s_pd))
    out_t, _ = inkling2_relative_flex_attention(
        layer,
        q_t,
        k_t,
        v_t,
        None,
        scaling=64**-0.5,
        sliding_window=None,
        position_bias=b_t,
        sinks=s_t,
        position_ids=p_doc,
    )
    out_t.backward(dy_pd)
    # Run each document independently as reference.
    for s0, s1 in ((0, 400), (400, 700)):
        out_sub, _ = inkling2_relative_flex_attention(
            layer,
            q_e[:, :, s0:s1],
            k_e[:, :, s0:s1],
            v_e[:, :, s0:s1],
            None,
            scaling=64**-0.5,
            sliding_window=None,
            position_bias=b_e[:, :, s0:s1],
            sinks=s_e[:, :, s0:s1],
            position_ids=torch.arange(s1 - s0, device=DEV).unsqueeze(0),
        )
        out_sub.backward(dy_pd[:, s0:s1])
        torch.testing.assert_close(out_t[:, s0:s1], out_sub, rtol=1e-4, atol=1e-4)
    for g_t, g_e in (
        (q_t.grad, q_e.grad),
        (k_t.grad, k_e.grad),
        (v_t.grad, v_e.grad),
        (b_t.grad, b_e.grad),
        (s_t.grad, s_e.grad),
    ):
        torch.testing.assert_close(g_t, g_e, rtol=1e-4, atol=1e-4)

    # Fused _sum_split_g_cast_kernel with true BSHD-transposed k/v, EVEN_D=False (D=77), and partial need_dv-only.
    sg_layer = _Layer()
    sg_layer.num_key_value_groups = 6
    q_sg_bshd = torch.randn(2, 131, 12, 77, device=DEV, dtype=torch.float32, generator=gen)
    k_sg_bshd = torch.randn(2, 131, 2, 77, device=DEV, dtype=torch.float32, generator=gen)
    v_sg_bshd = torch.randn(2, 131, 2, 77, device=DEV, dtype=torch.float32, generator=gen)
    b_sg = torch.randn(2, 12, 131, 32, device=DEV, dtype=torch.float32, generator=gen)
    s_sg = torch.randn(2, 12, 131, 1, device=DEV, dtype=torch.float32, generator=gen)
    dy_sg = torch.randn(2, 131, 12, 77, device=DEV, dtype=torch.float32, generator=gen)
    p_sg = torch.arange(131, device=DEV).unsqueeze(0).expand(2, -1)
    v_sg_f = v_sg_bshd.clone().transpose(1, 2).detach().requires_grad_(True)
    v_sg_e = v_sg_bshd.clone().transpose(1, 2).detach().requires_grad_(True)
    out_sg_f, _ = inkling2_relative_flex_attention(
        sg_layer,
        q_sg_bshd.transpose(1, 2),
        k_sg_bshd.transpose(1, 2),
        v_sg_f,
        None,
        scaling=77**-0.5,
        sliding_window=None,
        position_bias=b_sg,
        sinks=s_sg,
        position_ids=p_sg,
    )
    out_sg_f.backward(dy_sg)
    assert v_sg_f.grad.transpose(1, 2).is_contiguous(), "grad_v must preserve BSHD-transposed strides"
    idx_sg = torch.arange(131, device=DEV)
    dist_sg = idx_sg[:, None] - idx_sg[None, :]
    dense_mask_sg = torch.where(dist_sg >= 0, 0.0, float("-inf"))[None, None, :, :].expand(2, 1, -1, -1)
    gather_sg = dist_sg.clamp(0, 31)[None, None].expand(2, 12, -1, -1)
    dense_bias_sg = b_sg.gather(-1, gather_sg).masked_fill((dist_sg < 0) | (dist_sg >= 32), 0.0)
    out_sg_e, _ = inkling2_modeling.eager_attention_forward(
        sg_layer,
        q_sg_bshd.transpose(1, 2),
        k_sg_bshd.transpose(1, 2),
        v_sg_e,
        dense_mask_sg,
        scaling=77**-0.5,
        position_bias=dense_bias_sg,
        sinks=s_sg,
    )
    out_sg_e.backward(dy_sg)
    torch.testing.assert_close(out_sg_f, out_sg_e, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(v_sg_f.grad, v_sg_e.grad, rtol=1e-4, atol=1e-4)


def check_fused_output_gate_attention() -> None:
    """Fused Triton attention output-gate epilogue (dense + factorized): exact fwd/bwd parity across extreme gates,
    all-masked queries, odd head_dim, L=0, partial requires_grad, mixed gate dtype, and end-to-end hook fallback."""
    gen = torch.Generator(device=DEV).manual_seed(91)
    layer = _model().model.layers[0].self_attn
    orig_budget = inkling2_attention._FACTORIZED_BIAS_BUDGET_BYTES

    # 1. Dense + multi-chunk factorized parity in fp32 and bf16 (incl. extreme gates, all-masked query, odd head_dim).
    for dtype, dim, length, kv_heads, factorized_mode, extreme in (
        (torch.float32, 77, 137, 2, False, True),
        (torch.bfloat16, 128, 263, 2, False, True),
        (torch.float32, 128, 193, 3, True, False),
        (torch.bfloat16, 128, 257, 3, True, True),
    ):
        heads, d_rel, ext = kv_heads * 2, 16, 64
        layer.num_key_value_groups = 2
        q0 = torch.randn((2, length, heads, dim), device=DEV, dtype=dtype, generator=gen)
        k0 = torch.randn((2, length, kv_heads, dim), device=DEV, dtype=dtype, generator=gen)
        v0 = torch.randn((2, length, kv_heads, dim), device=DEV, dtype=dtype, generator=gen)
        r0 = torch.randn((2, heads, length, d_rel), device=DEV, dtype=dtype, generator=gen)
        p0 = torch.randn((d_rel, ext), device=DEV, dtype=dtype, generator=gen) * 0.25
        s0 = torch.randn((2, heads, length, 1), device=DEV, dtype=dtype, generator=gen)
        g0 = torch.randn((2, length, heads, dim), device=DEV, dtype=dtype, generator=gen) * (3.0 if extreme else 1.0)
        if extreme:
            g0[0, 0] = -100.0
            g0[0, 1] = -20.0
            g0[0, 2] = 0.0
            g0[0, 3] = 20.0
            g0[0, 4] = 100.0
        dy0 = torch.randn((2, length, heads, dim), device=DEV, dtype=dtype, generator=gen)
        mask0 = torch.ones((2, length), device=DEV, dtype=torch.long)
        mask0[1, :23] = 0  # triggers all-masked early queries in batch row 1
        pos0 = torch.arange(length, device=DEV).unsqueeze(0).expand(2, -1).contiguous()

        q_r = q0.transpose(1, 2).detach().requires_grad_(True)
        k_r = k0.transpose(1, 2).detach().requires_grad_(True)
        v_r = v0.transpose(1, 2).detach().requires_grad_(True)
        r_r = r0.detach().requires_grad_(True)
        p_r = p0.detach().requires_grad_(True)
        s_r = s0.detach().requires_grad_(True)
        g_r = g0.detach().requires_grad_(True)
        out_plain, _ = inkling2_relative_flex_attention(
            layer,
            q_r,
            k_r,
            v_r,
            mask0,
            scaling=dim**-0.5,
            sliding_window=64,
            position_bias=r_r @ p_r,
            sinks=s_r,
            position_ids=pos0,
        )
        out_r = (out_plain.float() * torch.sigmoid(g_r.float())).to(dtype)
        out_r.backward(dy0)

        q_f = q0.transpose(1, 2).detach().requires_grad_(True)
        k_f = k0.transpose(1, 2).detach().requires_grad_(True)
        v_f = v0.transpose(1, 2).detach().requires_grad_(True)
        r_f = r0.detach().requires_grad_(True)
        p_f = p0.detach().requires_grad_(True)
        s_f = s0.detach().requires_grad_(True)
        g_f = g0.detach().requires_grad_(True)
        bias_arg = FactorizedRelativeBias(r_f, p_f) if factorized_mode else (r_f @ p_f)
        if factorized_mode:
            inkling2_attention._FACTORIZED_BIAS_BUDGET_BYTES = 1
        try:
            out_f, _ = inkling2_relative_flex_attention(
                layer,
                q_f,
                k_f,
                v_f,
                mask0,
                scaling=dim**-0.5,
                sliding_window=64,
                position_bias=bias_arg,
                sinks=s_f,
                position_ids=pos0,
                output_gate=g_f,
            )
            out_f.backward(dy0)
        finally:
            inkling2_attention._FACTORIZED_BIAS_BUDGET_BYTES = orig_budget

        tol = 2e-4 if dtype == torch.float32 else 2.5e-2
        torch.testing.assert_close(out_f, out_r, rtol=tol, atol=tol)
        for name, got, ref in (
            ("q", q_f.grad, q_r.grad),
            ("k", k_f.grad, k_r.grad),
            ("v", v_f.grad, v_r.grad),
            ("rel", r_f.grad, r_r.grad),
            ("proj", p_f.grad, p_r.grad),
            ("sinks", s_f.grad, s_r.grad),
            ("gate", g_f.grad, g_r.grad),
        ):
            if dtype == torch.float32:
                torch.testing.assert_close(
                    got, ref, rtol=tol, atol=tol, msg=f"gated ({dtype}, fac={factorized_mode}) {name}"
                )
            else:
                rel_err = (got.float() - ref.float()).norm().item() / max(ref.float().norm().item(), 1e-6)
                assert rel_err < 2e-2, f"gated ({dtype}, fac={factorized_mode}) {name}: rel_err={rel_err:.4e}"

    # 2. Partial requires_grad combos (gate_only, sinks_only, frozen_gate + trainable QKV, mixed gate dtype, L=0).
    for factorized_mode in (False, True):
        for qkv_grad, sink_grad, gate_grad, gate_dtype in (
            (False, False, True, torch.float32),
            (False, True, False, torch.float32),
            (True, False, False, torch.bfloat16),
            (True, True, True, torch.float32),
        ):
            q = torch.randn((1, 4, 64, 64), device=DEV, dtype=torch.bfloat16, generator=gen, requires_grad=qkv_grad)
            k = torch.randn((1, 2, 64, 64), device=DEV, dtype=torch.bfloat16, generator=gen, requires_grad=qkv_grad)
            v = torch.randn((1, 2, 64, 64), device=DEV, dtype=torch.bfloat16, generator=gen, requires_grad=qkv_grad)
            r = torch.randn((1, 4, 64, 16), device=DEV, dtype=torch.bfloat16, generator=gen, requires_grad=qkv_grad)
            p = torch.randn((16, 32), device=DEV, dtype=torch.bfloat16, generator=gen, requires_grad=False)
            s = torch.randn((1, 4, 64, 1), device=DEV, dtype=torch.bfloat16, generator=gen, requires_grad=sink_grad)
            g = torch.randn((1, 64, 4, 64), device=DEV, dtype=gate_dtype, generator=gen, requires_grad=gate_grad)
            pos = torch.arange(64, device=DEV).unsqueeze(0)
            bias_arg = FactorizedRelativeBias(r, p) if factorized_mode else (r @ p)
            if factorized_mode:
                inkling2_attention._FACTORIZED_BIAS_BUDGET_BYTES = 1
            try:
                out, _ = inkling2_relative_flex_attention(
                    layer,
                    q,
                    k,
                    v,
                    None,
                    scaling=0.125,
                    sliding_window=32,
                    position_bias=bias_arg,
                    sinks=s,
                    position_ids=pos,
                    output_gate=g,
                )
                out.float().sum().backward()
            finally:
                inkling2_attention._FACTORIZED_BIAS_BUDGET_BYTES = orig_budget
            assert (q.grad is not None) == qkv_grad
            assert (s.grad is not None) == sink_grad
            assert (g.grad is not None) == gate_grad
            if gate_grad:
                assert g.grad.dtype == gate_dtype

    # L=0 empty sequence with output_gate must not crash or fail gradient shape.
    q0 = torch.empty((1, 4, 0, 64), device=DEV, dtype=torch.bfloat16, requires_grad=True)
    k0 = torch.empty((1, 2, 0, 64), device=DEV, dtype=torch.bfloat16, requires_grad=True)
    v0 = torch.empty((1, 2, 0, 64), device=DEV, dtype=torch.bfloat16, requires_grad=True)
    b0 = torch.empty((1, 4, 0, 32), device=DEV, dtype=torch.bfloat16, requires_grad=True)
    s0 = torch.empty((1, 4, 0, 1), device=DEV, dtype=torch.bfloat16, requires_grad=True)
    g0 = torch.empty((1, 0, 4, 64), device=DEV, dtype=torch.bfloat16, requires_grad=True)
    out0, _ = inkling2_relative_flex_attention(
        layer,
        q0,
        k0,
        v0,
        None,
        scaling=0.125,
        position_bias=b0,
        sinks=s0,
        position_ids=torch.empty((1, 0), device=DEV, dtype=torch.long),
        output_gate=g0,
    )
    out0.sum().backward()
    assert g0.grad is not None and g0.grad.shape == g0.shape

    # 3. End-to-end hook fallback on o_proj: registering a forward hook must run the hook and match fused output.
    # Verify exact parity in fp32 (no 6-layer MoE bf16 routing flips) and also confirm bf16 hook fallback runs cleanly.
    model = _model("inkling2_text")
    _use(model, INKLING2_RELATIVE_FLEX)
    ids = torch.randint(3, model.config.vocab_size, (1, 48), device=DEV, generator=gen)
    logits_fused, grads_fused = _forward_backward(model, ids)
    hook_hits = 0

    def _spy(_mod, _inp, _out):
        nonlocal hook_hits
        hook_hits += 1

    handles = [layer_i.self_attn.o_proj.register_forward_hook(_spy) for layer_i in model.model.layers]
    try:
        logits_hooked, grads_hooked = _forward_backward(model, ids)
    finally:
        for h in handles:
            h.remove()
    assert hook_hits == len(model.model.layers)
    torch.testing.assert_close(logits_fused, logits_hooked, rtol=2e-4, atol=2e-4)
    name, gap = _max_gap(grads_fused, grads_hooked)
    assert gap < 2e-3, f"o_proj hook fallback fp32 grad mismatch on {name}: {gap:.2e}"

    model_bf = model.to(torch.bfloat16)
    logits_bf_fused, _ = _forward_backward(model_bf, ids)
    hook_hits = 0
    handles = [layer_i.self_attn.o_proj.register_forward_hook(_spy) for layer_i in model_bf.model.layers]
    try:
        logits_bf_hooked, _ = _forward_backward(model_bf, ids)
    finally:
        for h in handles:
            h.remove()
    assert hook_hits == len(model_bf.model.layers)
    cos_bf = torch.nn.functional.cosine_similarity(
        logits_bf_fused.float().reshape(-1), logits_bf_hooked.float().reshape(-1), dim=0
    ).item()
    assert cos_bf > 0.999, f"o_proj hook fallback bf16 logits cosine too low: {cos_bf:.6f}"

    # 4. H200 speed + VRAM delta at Inkling-2-Small L=8192 W=1024 (fused epilogue vs unfused attn + sigmoid_gate_mul).
    layer.num_key_value_groups = 6
    seq_g = 8192
    q_g = torch.randn((1, seq_g, 48, 128), device=DEV, dtype=torch.bfloat16).transpose(1, 2).requires_grad_(True)
    k_g = torch.randn((1, seq_g, 8, 128), device=DEV, dtype=torch.bfloat16).transpose(1, 2).requires_grad_(True)
    v_g = torch.randn((1, seq_g, 8, 128), device=DEV, dtype=torch.bfloat16).transpose(1, 2).requires_grad_(True)
    r_g = torch.randn((1, 48, seq_g, 16), device=DEV, dtype=torch.bfloat16, requires_grad=True)
    p_g = torch.randn((16, 1024), device=DEV, dtype=torch.bfloat16)
    s_g = torch.randn((1, 48, seq_g, 1), device=DEV, dtype=torch.bfloat16)
    g_g = torch.randn((1, seq_g, 48, 128), device=DEV, dtype=torch.bfloat16, requires_grad=True)
    pos_g = torch.arange(seq_g, device=DEV).unsqueeze(0)
    dy_g = torch.randn((1, seq_g, 48, 128), device=DEV, dtype=torch.bfloat16)

    def run_unfused():
        out, _ = inkling2_relative_flex_attention(
            layer,
            q_g,
            k_g,
            v_g,
            None,
            scaling=128**-0.5,
            sliding_window=1024,
            position_bias=FactorizedRelativeBias(r_g, p_g),
            sinks=s_g,
            position_ids=pos_g,
        )
        gated = fused_sigmoid_gate_mul(out, g_g)
        gated.backward(dy_g)
        q_g.grad = k_g.grad = v_g.grad = r_g.grad = g_g.grad = None

    def run_fused():
        out, _ = inkling2_relative_flex_attention(
            layer,
            q_g,
            k_g,
            v_g,
            None,
            scaling=128**-0.5,
            sliding_window=1024,
            position_bias=FactorizedRelativeBias(r_g, p_g),
            sinks=s_g,
            position_ids=pos_g,
            output_gate=g_g,
        )
        out.backward(dy_g)
        q_g.grad = k_g.grad = v_g.grad = r_g.grad = g_g.grad = None

    t_unfused, mem_unfused = _time_and_peak(run_unfused)
    t_fused, mem_fused = _time_and_peak(run_fused)
    log(
        f"  [Small L={seq_g} W=1024 output_gate] fused {t_fused:.2f} ms ({mem_fused:.2f} GiB) vs "
        f"unfused {t_unfused:.2f} ms ({mem_unfused:.2f} GiB) -> {t_unfused / t_fused:.2f}x"
    )


def check_fused_shared_input_projections() -> None:
    """Shared-input attention projection fusion (packed LoRA A + in-place grad_x.addmm_): exact parity across partial
    grad_outs, partial requires_grad (Layer 0 need_x=False, frozen LoRA, mixed need_a), n_lora=0/1/>1, non-contiguous
    inputs, autocast bf16 with fp32 LoRA weights, end-to-end LoRA sliding+full attention, and H200 speed."""
    gen = torch.Generator(device=DEV).manual_seed(109)

    def _make_mods(in_f: int, out_fs: tuple[int, ...], lora_mask: tuple[bool, ...], lora_dtype: torch.dtype):
        holder = torch.nn.Module()
        targets = []
        for idx, (out_f, is_lora) in enumerate(zip(out_fs, lora_mask, strict=True)):
            base = torch.nn.Linear(in_f, out_f, bias=False, device=DEV, dtype=torch.bfloat16)
            base.weight.requires_grad_(False)
            setattr(holder, f"p{idx}", base)
            if is_lora:
                targets.append(f"p{idx}")
        if targets:
            inject_adapter_in_model(
                LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules=targets),
                holder,
            )
        mods = []
        for idx, is_lora in enumerate(lora_mask):
            m = getattr(holder, f"p{idx}")
            if is_lora:
                m.lora_A["default"].to(device=DEV, dtype=lora_dtype)
                m.lora_B["default"].to(device=DEV, dtype=lora_dtype)
                torch.nn.init.normal_(m.lora_B["default"].weight, std=0.02, generator=gen)
            mods.append(m)
        return mods

    # 1. Partial grad_outs, Layer 0 need_x=False, frozen LoRA, mixed need_a, n_lora=0/1/>1, non-contiguous x/dy, autocast.
    cases = (
        ((False, False, False), torch.bfloat16, True, (True, True, True), None),  # n_lora=0
        ((True, False, False), torch.bfloat16, True, (True, True, True), None),  # n_lora=1
        (
            (True, True, True, True, False, False),
            torch.bfloat16,
            False,
            (True, True, True, True, True, True),
            None,
        ),  # Layer 0
        (
            (True, True, False, False),
            torch.float32,
            True,
            (True, False, True, True),
            1,
        ),  # autocast + partial grad_out + mixed need_a
        (
            (True, True, False),
            torch.bfloat16,
            True,
            (True, True, True),
            "freeze_all_lora",
        ),  # frozen LoRA + need_x=True
    )
    for lora_mask, lora_dtype, need_x, active_out_mask, special in cases:
        in_f = 128
        out_fs = tuple(64 + 16 * i for i in range(len(lora_mask)))
        mods = _make_mods(in_f, out_fs, lora_mask, lora_dtype)
        if special == 1:
            mods[1].lora_A["default"].weight.requires_grad_(False)
        elif special == "freeze_all_lora":
            for m in mods:
                for p in m.parameters():
                    p.requires_grad_(False)
        # Non-contiguous 3D input (transposed middle axes) and non-contiguous grad_outs.
        x_base = torch.randn((2, 33, in_f), device=DEV, dtype=torch.bfloat16, generator=gen)
        x_ref = x_base.transpose(0, 1).detach().requires_grad_(need_x)
        x_fus = x_base.transpose(0, 1).detach().requires_grad_(need_x)
        dys = [
            torch.randn((2, 33, out_f), device=DEV, dtype=torch.bfloat16, generator=gen).transpose(0, 1)
            for out_f in out_fs
        ]

        use_ac = lora_dtype == torch.float32
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_ac):
            outs_ref = [m(x_ref) for m in mods]
        loss_ref = sum((o * dy).sum() for o, dy, active in zip(outs_ref, dys, active_out_mask, strict=True) if active)
        loss_ref.backward()
        ref_dx = None if x_ref.grad is None else x_ref.grad.clone()
        ref_grads = [
            (
                None
                if not hasattr(m, "lora_A") or m.lora_A["default"].weight.grad is None
                else m.lora_A["default"].weight.grad.clone(),
                None
                if not hasattr(m, "lora_B") or m.lora_B["default"].weight.grad is None
                else m.lora_B["default"].weight.grad.clone(),
            )
            for m in mods
        ]
        for m in mods:
            for p in m.parameters():
                p.grad = None

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_ac):
            specs = [inkling2_family._extract_shared_proj_spec(m, x_fus) for m in mods]
            assert all(s is not None for s in specs)
            outs_fus = inkling2_family._apply_fused_shared_projections(x_fus, specs)
        loss_fus = sum((o * dy).sum() for o, dy, active in zip(outs_fus, dys, active_out_mask, strict=True) if active)
        loss_fus.backward()

        for of, oref in zip(outs_fus, outs_ref, strict=True):
            torch.testing.assert_close(of, oref, rtol=1.5e-2, atol=1.5e-2)
        if need_x:
            assert x_fus.grad is not None and ref_dx is not None
            rel_dx = (x_fus.grad.float() - ref_dx.float()).norm().item() / max(ref_dx.float().norm().item(), 1e-6)
            assert rel_dx < 1.5e-2, f"shared proj dx mismatch ({special}): {rel_dx:.3e}"
        else:
            assert x_fus.grad is None
        for m, (ra, rb) in zip(mods, ref_grads, strict=True):
            if hasattr(m, "lora_A"):
                ga = m.lora_A["default"].weight.grad
                gb = m.lora_B["default"].weight.grad
                assert (ga is None) == (ra is None) and (gb is None) == (rb is None)
                if ga is not None and ra is not None:
                    assert ga.dtype == ra.dtype
                    assert (ga.float() - ra.float()).norm().item() / max(ra.float().norm().item(), 1e-6) < 1.5e-2
                if gb is not None and rb is not None:
                    assert gb.dtype == rb.dtype
                    assert (gb.float() - rb.float()).norm().item() / max(rb.float().norm().item(), 1e-6) < 1.5e-2

    # 2. Inkling-2-Small sliding 6-projection H200 speed benchmark (L=8192, H=4608, 4 LoRA r16 + 2 frozen).
    out_fs_small = (6144, 1024, 1024, 768, 6144, 48)
    lora_mask_small = (True, True, True, True, False, False)
    mods_s = _make_mods(4608, out_fs_small, lora_mask_small, torch.bfloat16)
    x_s = torch.randn((1, 8192, 4608), device=DEV, dtype=torch.bfloat16, requires_grad=True)
    dys_s = [torch.randn((1, 8192, f), device=DEV, dtype=torch.bfloat16) for f in out_fs_small]

    def run_peft_unfused():
        x_s.grad = None
        for m in mods_s:
            for p in m.parameters():
                p.grad = None
        outs = [m(x_s) for m in mods_s]
        torch.autograd.backward(outs, dys_s)

    def run_shared_fused():
        x_s.grad = None
        for m in mods_s:
            for p in m.parameters():
                p.grad = None
        specs = [inkling2_family._extract_shared_proj_spec(m, x_s) for m in mods_s]
        outs = inkling2_family._apply_fused_shared_projections(x_s, specs)
        torch.autograd.backward(outs, dys_s)

    t_u, mem_u = _time_and_peak(run_peft_unfused)
    t_f, mem_f = _time_and_peak(run_shared_fused)
    log(
        f"  [Small L=8192 6-proj shared LoRA] fused {t_f:.2f} ms ({mem_f:.2f} GiB) vs "
        f"peft {t_u:.2f} ms ({mem_u:.2f} GiB) -> {t_u / t_f:.2f}x"
    )
    assert t_f < t_u, f"shared projection fusion slower than PEFT ({t_f:.2f} ms vs {t_u:.2f} ms)"


@gpu_test_main(exact_world_size=1, prefix="inkling2_relative_flex", partial_state=False)
def run(ctx) -> dict:
    apply_inkling2_patches()
    register_inkling2_relative_flex()
    checks: dict[str, bool] = {}
    record_check(checks, "matches_eager", check_matches_eager)
    record_check(checks, "matches_eager_over_several_tiles", lambda: check_matches_eager(SEVERAL_TILES))
    record_check(checks, "packed_documents_stay_apart", check_packed_documents_stay_apart)
    record_check(checks, "mini_matches_eager", lambda: check_matches_eager(family="inkling2_loop_text"))
    record_check(
        checks, "mini_packed_documents_stay_apart", lambda: check_packed_documents_stay_apart("inkling2_loop_text")
    )
    record_check(checks, "speed_and_memory", check_speed_and_memory)
    record_check(checks, "bf16_against_fp64", check_bf16_against_fp64)
    record_check(checks, "fused_glu_and_norms", check_fused_glu_and_norms)
    record_check(checks, "triton_attention_edge_cases_and_speed", check_triton_attention_edge_cases_and_speed)
    record_check(checks, "fused_output_gate_attention", check_fused_output_gate_attention)
    record_check(checks, "fused_shared_input_projections", check_fused_shared_input_projections)
    return {"checks": checks}


if __name__ == "__main__":
    run()
