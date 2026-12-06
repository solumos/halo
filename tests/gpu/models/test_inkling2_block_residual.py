#!/usr/bin/env python
"""Inkling 2's block attention residual, dual-norm-cat, and short-convolution Triton kernels: parity against upstream
eager math across partial-grad/zero-block/single-pass/multi-pass/packed-doc edge cases and peak memory/speed."""

import math
import time
from types import SimpleNamespace
from unittest import mock

import torch
import torch.nn.functional as F
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
from transformers.models.inkling2.modeling_inkling2 import Inkling2BlockAttentionResidual

from halo.kernels.inkling2_conv import (
    fused_dynamic_short_conv,
    fused_dynamic_short_conv_l2_clip,
    fused_static_short_conv,
)
from halo.kernels.inkling2_norm import fused_l2_clip
from halo.kernels.inkling2_residual import (
    fused_attention_residual,
    fused_attention_residual_blocks,
    fused_attention_residual_blocks_rms_norm,
    fused_dual_norm_cat,
)
from halo.kernels.rms_norm import fused_rms_norm
from halo.models.families import inkling2 as inkling2_family
from halo.models.families.inkling2 import (
    UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD,
    UPSTREAM_TEXT_MODEL_FORWARD,
    _block_attention_residual_forward,
    apply_inkling2_patches,
)
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

DEV = "cuda"
HIDDEN, BLOCKS, TOKENS = 4608, 8, 8192


def _scored(forward, module, block_states, partial, probe):
    """``(outputs, input gradients, seconds, peak GiB above the inputs)`` of one forward and backward."""
    block_states.grad = partial.grad = None
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    start = time.perf_counter()
    outputs = torch.stack(forward(module, block_states, partial))
    (outputs * probe).sum().backward()
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    peak = (torch.cuda.max_memory_allocated() - base) / 2**30
    return outputs.detach(), (block_states.grad.float(), partial.grad.clone()), seconds, peak


def check_matches_upstream_in_no_more_memory(num_queries: int) -> None:
    config = SimpleNamespace(hidden_size=HIDDEN, _attn_implementation="eager")
    module = Inkling2BlockAttentionResidual(config, num_queries=num_queries).to(DEV)
    generator = torch.Generator(device=DEV).manual_seed(num_queries)
    torch.nn.init.normal_(module.query, std=1.0, generator=generator)
    # The decoder hands the finished blocks in the run dtype and the partial block in fp32.
    block_states = torch.randn(
        1, TOKENS, BLOCKS, HIDDEN, device=DEV, dtype=torch.bfloat16, generator=generator
    ).requires_grad_()
    partial = torch.randn(1, TOKENS, HIDDEN, device=DEV, generator=generator).requires_grad_()
    probe = torch.randn(num_queries, 1, TOKENS, HIDDEN, device=DEV, generator=generator)
    runs = {}
    for name, forward in (
        ("upstream", UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD),
        ("toolkit", _block_attention_residual_forward),
    ):
        _scored(forward, module, block_states, partial, probe)
        runs[name] = _scored(forward, module, block_states, partial, probe)
    upstream, toolkit = runs["upstream"], runs["toolkit"]
    log(
        f"  {num_queries} queries, {TOKENS:,} tokens fwd+bwd: upstream {upstream[2] * 1e3:.1f} ms / {upstream[3]:.2f} "
        f"GiB peak, toolkit {toolkit[2] * 1e3:.1f} ms / {toolkit[3]:.2f} GiB peak"
    )
    torch.testing.assert_close(toolkit[0], upstream[0], rtol=1e-4, atol=1e-4)
    # The block states' gradient is bf16: the two fp32 sums round to neighbouring values.
    torch.testing.assert_close(toolkit[1][0], upstream[1][0], rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(toolkit[1][1], upstream[1][1], rtol=1e-4, atol=1e-4)
    assert toolkit[3] <= upstream[3], f"the toolkit residual peaks at {toolkit[3]:.2f} GiB, upstream {upstream[3]:.2f}"


def check_residual_edge_cases_and_dual_norm() -> None:
    """Zero-block residual, partial-grad flags (LoRA WRITE_DA=False & query-only WRITE_DX=False), and both
    single-pass (H=2304) and multi-pass (H=4608) ``fused_dual_norm_cat`` match fp32 eager references."""
    gen = torch.Generator(device=DEV).manual_seed(17)
    eps = 1e-6

    # 1. Attention residual: num_blocks=0 and 4, num_q=1 and 3, all grad combinations.
    for num_blocks in (0, 4):
        for num_q in (1, 3):
            b0 = torch.randn(1, 37, num_blocks, 1536, device=DEV, dtype=torch.bfloat16, generator=gen)
            p0 = torch.randn(1, 37, 1536, device=DEV, dtype=torch.float32, generator=gen)
            q0 = torch.randn(num_q, 1536, device=DEV, dtype=torch.bfloat16, generator=gen)
            dy = torch.randn(1, 37, num_q, 1536, device=DEV, dtype=torch.float32, generator=gen)

            for req_x, req_q in ((True, True), (True, False), (False, True)):
                b_ref = b0.clone().requires_grad_(req_x)
                p_ref = p0.clone().requires_grad_(req_x)
                q_ref = q0.clone().requires_grad_(req_q)
                stacked = torch.cat([b_ref.float(), p_ref.unsqueeze(-2).float()], dim=-2)
                normed = stacked * torch.rsqrt(stacked.square().mean(-1, keepdim=True) + eps)
                w = (normed @ q_ref.float().T * (1536**-0.5)).softmax(dim=-2)
                y_ref = w.transpose(-1, -2) @ normed
                y_ref.backward(dy)

                b_f = b0.clone().requires_grad_(req_x)
                p_f = p0.clone().requires_grad_(req_x)
                q_f = q0.clone().requires_grad_(req_q)
                y_f = fused_attention_residual(b_f, p_f, q_f, eps)
                y_f.backward(dy)

                torch.testing.assert_close(y_f, y_ref, rtol=1e-4, atol=1e-4)
                if req_x:
                    if num_blocks > 0:
                        torch.testing.assert_close(b_f.grad, b_ref.grad, rtol=2e-2, atol=2e-2)
                    torch.testing.assert_close(p_f.grad, p_ref.grad, rtol=1e-4, atol=1e-4)
                else:
                    assert b_f.grad is None and p_f.grad is None
                if req_q:
                    torch.testing.assert_close(q_f.grad, q_ref.grad, rtol=2e-2, atol=2e-2)
                else:
                    assert q_f.grad is None

    # 2. DualNormCat: single-pass (2304 <= 4096) and multi-pass (4608 > 4096).
    for hidden in (2304, 4608):
        a0 = torch.randn(1, 53, hidden, device=DEV, dtype=torch.float32, generator=gen)
        b0 = torch.randn(1, 53, hidden, device=DEV, dtype=torch.bfloat16, generator=gen)
        dy = torch.randn(1, 53, 2 * hidden, device=DEV, dtype=torch.bfloat16, generator=gen)
        a_ref = a0.clone().requires_grad_(True)
        b_ref = b0.clone().requires_grad_(True)
        na = a_ref.float() * torch.rsqrt(a_ref.float().square().mean(-1, keepdim=True) + eps)
        nb = b_ref.float() * torch.rsqrt(b_ref.float().square().mean(-1, keepdim=True) + eps)
        y_ref = torch.cat([na, nb], dim=-1).to(torch.bfloat16)
        y_ref.backward(dy)

        a_f = a0.clone().requires_grad_(True)
        b_f = b0.clone().requires_grad_(True)
        y_f = fused_dual_norm_cat(a_f, b_f, eps, torch.bfloat16)
        y_f.backward(dy)
        torch.testing.assert_close(y_f, y_ref, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(a_f.grad, a_ref.grad, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(b_f.grad, b_ref.grad, rtol=2e-2, atol=2e-2)


def check_short_conv_parity() -> None:
    """Static and dynamic short-conv kernels match eager fp32 reference on packed-doc restarts, masks, and
    non-tile-aligned sequence lengths."""
    gen = torch.Generator(device=DEV).manual_seed(23)
    seq_len, k = 73, 4
    # Packed sequence with 3 documents starting at 0, 29, 55.
    pos = torch.cat([torch.arange(29, device=DEV), torch.arange(26, device=DEV), torch.arange(18, device=DEV)])
    pos = pos.unsqueeze(0)
    mask = torch.ones((1, seq_len), device=DEV, dtype=torch.bool)
    mask[0, 11] = False
    mask[0, 41] = False

    # 1. Static short conv (hidden=2304, lag=0 reuse, mask + packed pos + bias).
    hidden = 2304
    x0 = torch.randn(1, seq_len, hidden, device=DEV, dtype=torch.float32, generator=gen)
    w0 = torch.randn(hidden, k, device=DEV, dtype=torch.float32, generator=gen)
    b0 = torch.randn(hidden, device=DEV, dtype=torch.float32, generator=gen)
    dy = torch.randn_like(x0)

    for use_mask in (False, True):
        m = mask if use_mask else None
        xr = x0.clone().requires_grad_(True)
        wr = w0.clone().requires_grad_(True)
        br = b0.clone().requires_grad_(True)
        xm = xr * m.unsqueeze(-1).float() if m is not None else xr
        acc = xr + br
        for lag in range(k):
            shifted = F.pad(xm[:, : seq_len - lag], (0, 0, lag, 0)) if lag > 0 else xm
            valid = (pos >= lag).unsqueeze(-1).float()
            acc = acc + shifted * valid * wr[:, k - 1 - lag]
        yr = acc / math.sqrt(k + 1)
        yr.backward(dy)

        xf = x0.clone().requires_grad_(True)
        wf = w0.clone().requires_grad_(True)
        bf = b0.clone().requires_grad_(True)
        yf = fused_static_short_conv(xf, wf, bf, m, pos)
        yf.backward(dy)
        torch.testing.assert_close(yf, yr, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(xf.grad, xr.grad, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(wf.grad, wr.grad, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(bf.grad, br.grad, rtol=1e-4, atol=1e-4)

    # 1b. Fused static short conv + residual add + output cast (post-attn & post-mlp patterns).
    xb0 = torch.randn(1, seq_len, hidden, device=DEV, dtype=torch.bfloat16, generator=gen)
    wb0 = torch.randn(hidden, k, device=DEV, dtype=torch.float32, generator=gen)
    res_bf0 = torch.randn(1, seq_len, hidden, device=DEV, dtype=torch.bfloat16, generator=gen)
    res_fp0 = torch.randn(1, seq_len, hidden, device=DEV, dtype=torch.float32, generator=gen)
    for add_res0, out_dt, dy_dt, tol in (
        (None, torch.float32, torch.float32, 2e-2),
        (res_bf0, torch.float32, torch.float32, 2e-2),
        (res_fp0, torch.bfloat16, torch.bfloat16, 2e-2),
    ):
        dy_c = torch.randn(1, seq_len, hidden, device=DEV, dtype=dy_dt, generator=gen)
        xr = xb0.clone().requires_grad_(True)
        wr = wb0.clone().requires_grad_(True)
        rr = None if add_res0 is None else add_res0.clone().requires_grad_(True)
        conv_ref = fused_static_short_conv(xr, wr, None, mask, pos)
        yr = conv_ref.to(out_dt) if rr is None else (rr.float() + conv_ref.float()).to(out_dt)
        yr.backward(dy_c)

        xf = xb0.clone().requires_grad_(True)
        wf = wb0.clone().requires_grad_(True)
        rf = None if add_res0 is None else add_res0.clone().requires_grad_(True)
        yf = fused_static_short_conv(xf, wf, None, mask, pos, add_residual=rf, out_dtype=out_dt)
        yf.backward(dy_c)
        assert yf.dtype == out_dt
        torch.testing.assert_close(yf, yr, rtol=tol, atol=tol)
        torch.testing.assert_close(xf.grad, xr.grad, rtol=tol, atol=tol)
        torch.testing.assert_close(wf.grad, wr.grad, rtol=tol, atol=tol)
        if rf is not None:
            torch.testing.assert_close(rf.grad, rr.grad, rtol=tol, atol=tol)
    # Also cover need_x=False, need_add_res=True and empty seq_len=0 with add_residual.
    rf_only = res_fp0.clone().requires_grad_(True)
    dy_only = torch.randn(1, seq_len, hidden, device=DEV, dtype=torch.bfloat16, generator=gen)
    yf_only = fused_static_short_conv(
        xb0.detach(), wb0.detach(), None, mask, pos, add_residual=rf_only, out_dtype=torch.bfloat16
    )
    yf_only.backward(dy_only)
    torch.testing.assert_close(rf_only.grad, dy_only.float(), rtol=0, atol=0)
    empty_x = torch.empty((1, 0, hidden), device=DEV, dtype=torch.bfloat16, requires_grad=True)
    empty_r = torch.empty((1, 0, hidden), device=DEV, dtype=torch.float32, requires_grad=True)
    empty_y = fused_static_short_conv(
        empty_x, wb0.detach(), None, None, None, add_residual=empty_r, out_dtype=torch.bfloat16
    )
    assert empty_y.shape == (1, 0, hidden) and empty_y.dtype == torch.bfloat16
    empty_y.sum().backward()

    # 1c. Fused RMSNorm with direct bf16 output from fp32 input (Inkling2RMSNorm(...).to(bf16)).
    x_fp = torch.randn(1, seq_len, 4608, device=DEV, dtype=torch.float32, generator=gen)
    w_bf = torch.randn(4608, device=DEV, dtype=torch.bfloat16, generator=gen)
    dy_bf = torch.randn(1, seq_len, 4608, device=DEV, dtype=torch.bfloat16, generator=gen)
    xr = x_fp.clone().requires_grad_(True)
    wr = w_bf.clone().requires_grad_(True)
    yr = (xr * torch.rsqrt(xr.square().mean(-1, keepdim=True) + 1e-6) * wr.float()).to(torch.bfloat16)
    yr.backward(dy_bf)
    xf = x_fp.clone().requires_grad_(True)
    wf = w_bf.clone().requires_grad_(True)
    yf = fused_rms_norm(xf, wf, 1e-6, casting_mode="gemma", out_dtype=torch.bfloat16)
    yf.backward(dy_bf)
    assert yf.dtype == torch.bfloat16
    torch.testing.assert_close(yf, yr, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(xf.grad, xr.grad, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(wf.grad, wr.grad, rtol=2e-2, atol=2e-2)

    # 2. Dynamic short conv (kv_heads=8, head_dim=128, BLOCK_T=16 tiled, packed pos + mask).
    kv_heads, head_dim = 8, 128
    kv_hidden = kv_heads * head_dim
    xk0 = torch.randn(1, seq_len, kv_hidden, device=DEV, dtype=torch.float32, generator=gen)
    sw0 = torch.randn(k, kv_hidden, device=DEV, dtype=torch.float32, generator=gen)
    dw0 = torch.randn(1, seq_len, kv_heads * k, device=DEV, dtype=torch.float32, generator=gen)
    dyk = torch.randn_like(xk0)

    for use_mask in (False, True):
        m = mask if use_mask else None
        xr = xk0.clone().requires_grad_(True)
        swr = sw0.clone().requires_grad_(True)
        dwr = dw0.clone().requires_grad_(True)
        xm = xr * m.unsqueeze(-1).float() if m is not None else xr
        dw_view = dwr.view(1, seq_len, kv_heads, 1, k)
        sw_view = swr.T.view(1, 1, kv_heads, head_dim, k)
        w_tot = sw_view + dw_view
        acc = xr.view(1, seq_len, kv_heads, head_dim)
        for lag in range(k):
            shifted = (F.pad(xm[:, : seq_len - lag], (0, 0, lag, 0)) if lag > 0 else xm).view(
                1, seq_len, kv_heads, head_dim
            )
            valid = (pos >= lag)[..., None, None].float()
            acc = acc + shifted * valid * w_tot[..., lag]
        yr = acc.reshape(1, seq_len, kv_hidden) / math.sqrt(2 * k + 1)
        yr.backward(dyk)

        xf = xk0.clone().requires_grad_(True)
        swf = sw0.clone().requires_grad_(True)
        dwf = dw0.clone().requires_grad_(True)
        yf = fused_dynamic_short_conv(xf, swf, dwf, m, pos, kv_heads)
        yf.backward(dyk)
        torch.testing.assert_close(yf, yr, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(xf.grad, xr.grad, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(swf.grad, swr.grad, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(dwf.grad, dwr.grad, rtol=1e-4, atol=1e-4)

    # 3. Fused dynamic short conv + ScaledL2Clip/L2Clip + transpose_out (strided dw, B=1/2, bf16/fp32, partial grads,
    #    no_grad, and fail-loud guards).
    scale0 = torch.randn(kv_heads, head_dim, device=DEV, dtype=torch.float32, generator=gen)
    dy_clip = torch.randn(1, kv_heads, seq_len, head_dim, device=DEV, dtype=torch.float32, generator=gen)
    packed_dw = torch.randn(1, seq_len, kv_heads * k + 64, device=DEV, dtype=torch.float32, generator=gen)
    for use_scale in (True, False):
        for use_mask in (False, True):
            for req_x, req_dw in ((True, True), (False, True), (True, False)):
                m = mask if use_mask else None
                sc = scale0 if use_scale else None
                xr = xk0.clone().requires_grad_(req_x)
                dwr_base = packed_dw.clone().requires_grad_(req_dw)
                dwr = dwr_base[:, :, 16 : 16 + kv_heads * k].contiguous()
                yr = fused_dynamic_short_conv(xr, sw0, dwr, m, pos, kv_heads).view(1, seq_len, kv_heads, head_dim)
                yr = fused_l2_clip(yr, 1.5, sc, transpose_out=True)
                yr.backward(dy_clip)

                xf = xk0.clone().requires_grad_(req_x)
                dwf_base = packed_dw.clone().requires_grad_(req_dw)
                dwf = dwf_base[:, :, 16 : 16 + kv_heads * k]
                yf = fused_dynamic_short_conv_l2_clip(xf, sw0, dwf, sc, 1.5, m, pos, kv_heads)
                yf.backward(dy_clip)
                torch.testing.assert_close(yf, yr, rtol=1e-4, atol=1e-4)
                if req_x:
                    torch.testing.assert_close(xf.grad, xr.grad, rtol=1e-4, atol=1e-4)
                else:
                    assert xf.grad is None
                if req_dw:
                    torch.testing.assert_close(dwf_base.grad, dwr_base.grad, rtol=1e-4, atol=1e-4)
                else:
                    assert dwf_base.grad is None

    # Multi-batch B=2 bf16 parity with position_ids=None (verifies in-register bf16 rounding + nonzero batch offsets).
    x_b2 = torch.randn(2, seq_len, kv_hidden, device=DEV, dtype=torch.bfloat16, generator=gen)
    packed_dw_b2 = torch.randn(2, seq_len, kv_heads * k + 48, device=DEV, dtype=torch.bfloat16, generator=gen)
    dy_b2 = torch.randn(2, kv_heads, seq_len, head_dim, device=DEV, dtype=torch.bfloat16, generator=gen)
    sw_bf = sw0.to(torch.bfloat16)
    sc_bf = scale0.to(torch.bfloat16)
    xr2 = x_b2.clone().requires_grad_(True)
    dwr2_base = packed_dw_b2.clone().requires_grad_(True)
    yr2 = fused_l2_clip(
        fused_dynamic_short_conv(
            xr2, sw_bf, dwr2_base[:, :, 8 : 8 + kv_heads * k].contiguous(), None, None, kv_heads
        ).view(2, seq_len, kv_heads, head_dim),
        1.5,
        sc_bf,
        transpose_out=True,
    )
    yr2.backward(dy_b2)
    xf2 = x_b2.clone().requires_grad_(True)
    dwf2_base = packed_dw_b2.clone().requires_grad_(True)
    yf2 = fused_dynamic_short_conv_l2_clip(
        xf2, sw_bf, dwf2_base[:, :, 8 : 8 + kv_heads * k], sc_bf, 1.5, None, None, kv_heads
    )
    yf2.backward(dy_b2)
    torch.testing.assert_close(yf2, yr2, rtol=0, atol=0)
    torch.testing.assert_close(xf2.grad, xr2.grad, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(dwf2_base.grad, dwr2_base.grad, rtol=2e-2, atol=2e-2)

    with torch.no_grad():
        yf_ng = fused_dynamic_short_conv_l2_clip(
            xk0, sw0, packed_dw[:, :, 16 : 16 + kv_heads * k], scale0, 1.5, mask, pos, kv_heads
        )
        yr_ng = fused_l2_clip(
            fused_dynamic_short_conv(
                xk0, sw0, packed_dw[:, :, 16 : 16 + kv_heads * k].contiguous(), mask, pos, kv_heads
            ).view(1, seq_len, kv_heads, head_dim),
            1.5,
            scale0,
            transpose_out=True,
        )
        torch.testing.assert_close(yf_ng, yr_ng, rtol=1e-4, atol=1e-4)

    # Edge-case parity for K==4 1D shift-register kernels: EVEN_C=False, EVEN_D=False, tiny seq_len (1..4),
    # masked tokens directly on a BLOCK_T=32 halo boundary (t=31, 32), and position_ids=None.
    for edge_len in (1, 2, 3, 4, 37):
        xe = torch.randn(2, edge_len, 300, device=DEV, dtype=torch.float32, generator=gen)
        we = torch.randn(300, 4, device=DEV, dtype=torch.float32, generator=gen)
        be = torch.randn(300, device=DEV, dtype=torch.float32, generator=gen)
        re = torch.randn(2, edge_len, 300, device=DEV, dtype=torch.float32, generator=gen)
        dye = torch.randn(2, edge_len, 300, device=DEV, dtype=torch.float32, generator=gen)
        me = torch.ones(2, edge_len, device=DEV, dtype=torch.bool)
        if edge_len > 32:
            me[0, 31] = False
            me[1, 32] = False
        elif edge_len > 1:
            me[0, 0] = False
        xr_e, wr_e, br_e, rr_e = (t.clone().requires_grad_(True) for t in (xe, we, be, re))
        ctx_e = xr_e * me.unsqueeze(-1).float()
        conv_e = F.conv1d(ctx_e.transpose(1, 2), wr_e.unsqueeze(1), br_e, padding=3, groups=300)[:, :, :edge_len]
        yr_e = rr_e + (conv_e.transpose(1, 2) + xr_e) / math.sqrt(5)
        yr_e.backward(dye)
        xf_e, wf_e, bf_e, rf_e = (t.clone().requires_grad_(True) for t in (xe, we, be, re))
        yf_e = fused_static_short_conv(xf_e, wf_e, bf_e, me, None, add_residual=rf_e, out_dtype=torch.float32)
        yf_e.backward(dye)
        torch.testing.assert_close(yf_e, yr_e, rtol=1e-4, atol=1e-4)
        for g_f, g_r in (
            (xf_e.grad, xr_e.grad),
            (wf_e.grad, wr_e.grad),
            (bf_e.grad, br_e.grad),
            (rf_e.grad, rr_e.grad),
        ):
            torch.testing.assert_close(g_f, g_r, rtol=1e-4, atol=1e-4)

        # EVEN_D=False (head_dim=48) dynamic short conv + L2Clip with halo-boundary mask and tiny seq_len.
        eh, ed = 4, 48
        xde = torch.randn(2, edge_len, eh * ed, device=DEV, dtype=torch.float32, generator=gen)
        swe = torch.randn(4, eh * ed, device=DEV, dtype=torch.float32, generator=gen)
        dwe = torch.randn(2, edge_len, eh * 4, device=DEV, dtype=torch.float32, generator=gen)
        sce = torch.randn(eh, ed, device=DEV, dtype=torch.float32, generator=gen)
        dyde = torch.randn(2, eh, edge_len, ed, device=DEV, dtype=torch.float32, generator=gen)
        xr_d, dw_r_d = xde.clone().requires_grad_(True), dwe.clone().requires_grad_(True)
        yr_d = fused_l2_clip(
            fused_dynamic_short_conv(xr_d, swe, dw_r_d, me, None, eh).view(2, edge_len, eh, ed),
            1.5,
            sce,
            transpose_out=True,
        )
        yr_d.backward(dyde)
        xf_d, dw_f_d = xde.clone().requires_grad_(True), dwe.clone().requires_grad_(True)
        yf_d = fused_dynamic_short_conv_l2_clip(xf_d, swe, dw_f_d, sce, 1.5, me, None, eh)
        yf_d.backward(dyde)
        torch.testing.assert_close(yf_d, yr_d, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(xf_d.grad, xr_d.grad, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(dw_f_d.grad, dw_r_d.grad, rtol=1e-4, atol=1e-4)

    # Narrow-dtype (bf16 add_residual, fp32 out) skip_add_res_grad_box deferral (post_attention_convolution path).
    x_pa = torch.randn(1, 37, 256, device=DEV, dtype=torch.bfloat16, generator=gen)
    w_pa = torch.randn(256, 4, device=DEV, dtype=torch.bfloat16, generator=gen)
    r_pa = torch.randn(1, 37, 256, device=DEV, dtype=torch.bfloat16, generator=gen)
    dy_pa = torch.randn(1, 37, 256, device=DEV, dtype=torch.float32, generator=gen)
    xr_pa, rr_pa = x_pa.clone().requires_grad_(True), r_pa.clone().requires_grad_(True)
    yr_pa = fused_static_short_conv(xr_pa, w_pa, None, None, None, add_residual=rr_pa, out_dtype=torch.float32)
    yr_pa.backward(dy_pa)
    xf_pa, rf_pa = x_pa.clone().requires_grad_(True), r_pa.clone().requires_grad_(True)
    pa_box: list[torch.Tensor | None] = [None]
    yf_pa = fused_static_short_conv(
        xf_pa,
        w_pa,
        None,
        None,
        None,
        add_residual=rf_pa.detach(),
        out_dtype=torch.float32,
        skip_add_res_grad_box=pa_box,
    )
    yf_pa.backward(dy_pa)
    torch.testing.assert_close(yf_pa, yr_pa, rtol=0, atol=0)
    torch.testing.assert_close(xf_pa.grad, xr_pa.grad, rtol=0, atol=0)
    assert pa_box[0] is not None and pa_box[0].dtype == torch.bfloat16
    torch.testing.assert_close(pa_box[0], rr_pa.grad, rtol=0, atol=0)

    # Fail-loud guards on trainable static_weight/scale and non-positive threshold.
    for bad_args in (
        (xk0, sw0.clone().requires_grad_(True), dw0, scale0, 1.5),
        (xk0, sw0, dw0, scale0.clone().requires_grad_(True), 1.5),
        (xk0, sw0, dw0, scale0, 0.0),
    ):
        try:
            fused_dynamic_short_conv_l2_clip(*bad_args, None, pos, kv_heads)
            raise AssertionError("expected ValueError")
        except ValueError:
            pass


def check_zero_copy_blocks_and_checkpoint_parity() -> None:
    """Zero-copy direct-pointer ``fused_attention_residual_blocks`` (incl. selective frozen blocks) and checkpointed
    ``Inkling2TextModel`` match upstream eager math on CUDA."""
    gen = torch.Generator(device=DEV).manual_seed(31)
    eps = 1e-6
    hidden = 4608

    # 1. Direct-pointer zero-copy residual parity across 0/1/4/8 blocks, 1/3 queries, and mixed frozen b0.
    for num_blocks in (0, 1, 4, 8):
        for num_q in (1, 3):
            b_list = [
                torch.randn(1, 37, hidden, device=DEV, dtype=torch.bfloat16, generator=gen) for _ in range(num_blocks)
            ]
            p0 = torch.randn(1, 37, hidden, device=DEV, dtype=torch.float32, generator=gen)
            q0 = torch.randn(num_q, hidden, device=DEV, dtype=torch.bfloat16, generator=gen)
            dy = torch.randn(1, 37, num_q, hidden, device=DEV, dtype=torch.float32, generator=gen)

            for req_b0, req_rest, req_q in ((True, True, True), (False, True, False), (False, False, True)):
                b_refs = [b.clone().requires_grad_(req_b0 if i == 0 else req_rest) for i, b in enumerate(b_list)]
                p_ref = p0.clone().requires_grad_(req_rest)
                q_ref = q0.clone().requires_grad_(req_q)
                stacked = (
                    p_ref.unsqueeze(-2).float()
                    if num_blocks == 0
                    else torch.stack([*(b.float() for b in b_refs), p_ref.float()], dim=-2)
                )
                normed = stacked * torch.rsqrt(stacked.square().mean(-1, keepdim=True) + eps)
                w = (normed @ q_ref.float().T * (hidden**-0.5)).softmax(dim=-2)
                y_ref = w.transpose(-1, -2) @ normed
                y_ref.backward(dy)

                b_f = [b.clone().requires_grad_(req_b0 if i == 0 else req_rest) for i, b in enumerate(b_list)]
                p_f = p0.clone().requires_grad_(req_rest)
                q_f = q0.clone().requires_grad_(req_q)
                y_f = fused_attention_residual_blocks(p_f, q_f, eps, *b_f)
                y_f.backward(dy)

                torch.testing.assert_close(y_f, y_ref, rtol=1e-4, atol=1e-4)
                for i, (got_b, ref_b) in enumerate(zip(b_f, b_refs, strict=True)):
                    if req_b0 if i == 0 else req_rest:
                        torch.testing.assert_close(got_b.grad, ref_b.grad, rtol=2e-2, atol=2e-2)
                    else:
                        assert got_b.grad is None
                if req_rest:
                    torch.testing.assert_close(p_f.grad, p_ref.grad, rtol=1e-4, atol=1e-4)
                else:
                    assert p_f.grad is None
                if req_q:
                    torch.testing.assert_close(q_f.grad, q_ref.grad, rtol=2e-2, atol=2e-2)
                else:
                    assert q_f.grad is None

    # 2. End-to-end checkpointed Inkling2ForCausalLM parity on CUDA (reentrant & non-reentrant).
    apply_inkling2_patches()
    for use_reentrant in (True, False):
        torch.manual_seed(0)
        model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_text"]).to(DEV).train()
        for module in model.modules():
            if isinstance(module, Inkling2BlockAttentionResidual):
                torch.nn.init.normal_(module.query, std=0.5)
        model.config._attn_implementation = "eager"
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": use_reentrant})
        input_ids = torch.randint(3, model.config.vocab_size, (2, 24), device=DEV, generator=gen)

        def run_pass():
            model.zero_grad(set_to_none=True)
            logits = model(input_ids=input_ids, use_cache=False).logits
            logits.float().square().mean().backward()
            return logits.detach().clone(), {
                n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None
            }

        patched_logits, patched_grads = run_pass()
        with mock.patch.object(inkling2_modeling.Inkling2TextModel, "forward", UPSTREAM_TEXT_MODEL_FORWARD):
            upstream_logits, upstream_grads = run_pass()
        torch.testing.assert_close(patched_logits, upstream_logits, rtol=1e-4, atol=1e-4)
        assert patched_grads.keys() == upstream_grads.keys()
        for name in upstream_grads:
            torch.testing.assert_close(patched_grads[name], upstream_grads[name], rtol=1e-3, atol=1e-3, msg=name)
    log("  zero-copy block residual + checkpointed Inkling2TextModel (reentrant & non-reentrant): PASS")


def check_fused_residual_rms_norm_and_multitile_fallback() -> None:
    """Fused residual+RMSNorm covers single-tile (H=2304, 4608), multi-tile fallback (H=9000), 1/3 queries,
    zero/nonzero blocks, SAVE_DNW, HAS_SKIP_DXP, and write_mask==0 against fp32 eager math."""
    gen = torch.Generator(device=DEV).manual_seed(41)
    eps, norm_eps = 1e-6, 1e-5
    cases = [
        (2304, 1, 0, True, False, False, False),
        (4608, 1, 4, True, False, False, True),
        (4608, 1, 4, True, True, True, False),
        (4608, 1, 4, False, True, True, False),
        (9000, 1, 2, True, True, True, True),
        (4608, 3, 4, True, False, False, False),
        (4608, 3, 4, True, True, True, False),
    ]
    for hidden, num_q, num_blocks, req_x, req_q, req_nw, use_skip in cases:
        b_list = [
            torch.randn(1, 29, hidden, device=DEV, dtype=torch.bfloat16, generator=gen) for _ in range(num_blocks)
        ]
        p0 = torch.randn(1, 29, hidden, device=DEV, dtype=torch.float32, generator=gen)
        q0 = torch.randn(num_q, hidden, device=DEV, dtype=torch.bfloat16, generator=gen)
        nw0 = torch.randn(num_q, hidden, device=DEV, dtype=torch.bfloat16, generator=gen)
        dy = torch.randn(num_q, 1, 29, hidden, device=DEV, dtype=torch.bfloat16, generator=gen)
        skip = (
            torch.randn(1, 29, hidden, device=DEV, dtype=torch.bfloat16, generator=gen)
            if (use_skip and req_x)
            else None
        )

        b_refs = [b.clone().requires_grad_(req_x) for b in b_list]
        p_ref = p0.clone().requires_grad_(req_x)
        q_ref = q0.clone().requires_grad_(req_q)
        nw_ref = nw0.clone().requires_grad_(req_nw)
        stacked = (
            p_ref.unsqueeze(-2).float()
            if num_blocks == 0
            else torch.stack([*(b.float() for b in b_refs), p_ref.float()], dim=-2)
        )
        normed = stacked * torch.rsqrt(stacked.square().mean(-1, keepdim=True) + eps)
        w = (normed @ q_ref.float().T * (hidden**-0.5)).softmax(dim=-2)
        res = (w.transpose(-1, -2) @ normed).permute(2, 0, 1, 3)
        y_ref = (
            res * torch.rsqrt(res.square().mean(-1, keepdim=True) + norm_eps) * nw_ref.float()[:, None, None, :]
        ).to(torch.bfloat16)
        y_ref.backward(dy)
        expected_p_grad = (p_ref.grad + skip.float()) if (req_x and skip is not None) else p_ref.grad

        b_f = [b.clone().requires_grad_(req_x) for b in b_list]
        p_f = p0.clone().requires_grad_(req_x)
        q_f = q0.clone().requires_grad_(req_q)
        nw_f = nw0.clone().requires_grad_(req_nw)
        skip_box: list[torch.Tensor | None] | None = [skip] if skip is not None else None
        y_f = fused_attention_residual_blocks_rms_norm(
            p_f, q_f, nw_f, eps, norm_eps, torch.bfloat16, *b_f, skip_dxp_box=skip_box
        )
        y_f.backward(dy)

        torch.testing.assert_close(y_f, y_ref, rtol=2e-2, atol=2e-2)
        if skip_box is not None:
            assert skip_box[0] is None
        for got_b, ref_b in zip(b_f, b_refs, strict=True):
            if req_x:
                torch.testing.assert_close(got_b.grad, ref_b.grad, rtol=3e-2, atol=3e-2)
            else:
                assert got_b.grad is None
        if req_x:
            torch.testing.assert_close(p_f.grad, expected_p_grad, rtol=2e-3, atol=2e-3)
        else:
            assert p_f.grad is None
        if req_q:
            torch.testing.assert_close(q_f.grad, q_ref.grad, rtol=3e-2, atol=3e-2)
        else:
            assert q_f.grad is None
        if req_nw:
            torch.testing.assert_close(nw_f.grad, nw_ref.grad, rtol=3e-2, atol=3e-2)
        else:
            assert nw_f.grad is None
    log("  fused residual+RMSNorm single-tile (2304/4608), multi-tile (9000), skip_dxp, write_mask==0: PASS")


def check_dx_blocks_accum_and_no_grad_stats() -> None:
    """In-place ``dx_blocks`` accumulation (``mlp_input`` -> ``attention_input``) across non-boundary and boundary
    layers (1q single-tile, 1q multi-tile H=9000, 3q full-attn, mixed frozen blocks) and ``no_grad`` ``SAVE_STATS=False``
    match unfused eager math."""
    gen = torch.Generator(device=DEV).manual_seed(53)
    eps, norm_eps = 1e-6, 1e-5
    for hidden, num_q, is_boundary, req_b0, req_p in (
        (4608, 1, False, True, True),
        (4608, 1, True, True, True),
        (4608, 1, True, False, True),
        (4608, 1, True, True, False),
        (4608, 3, False, True, True),
        (4608, 3, True, True, True),
        (9000, 1, True, True, True),
    ):
        num_blocks = 3
        b_list = [
            torch.randn(1, 23, hidden, device=DEV, dtype=torch.bfloat16, generator=gen) for _ in range(num_blocks)
        ]
        p_attn0 = torch.randn(1, 23, hidden, device=DEV, dtype=torch.bfloat16, generator=gen)
        q_attn0 = torch.randn(num_q, hidden, device=DEV, dtype=torch.bfloat16, generator=gen)
        nw_attn0 = torch.randn(num_q, hidden, device=DEV, dtype=torch.bfloat16, generator=gen)
        q_mlp0 = torch.randn(1, hidden, device=DEV, dtype=torch.bfloat16, generator=gen)
        nw_mlp0 = torch.randn(1, hidden, device=DEV, dtype=torch.bfloat16, generator=gen)
        dy_mlp = torch.randn(1, 1, 23, hidden, device=DEV, dtype=torch.bfloat16, generator=gen)

        def _eager_res_norm(blocks_in, partial_in, q_in, nw_in):
            stacked = torch.stack([*(b.float() for b in blocks_in), partial_in.float()], dim=-2)
            normed = stacked * torch.rsqrt(stacked.square().mean(-1, keepdim=True) + eps)
            w = (normed @ q_in.float().T * (hidden**-0.5)).softmax(dim=-2)
            res = (w.transpose(-1, -2) @ normed).permute(2, 0, 1, 3)
            return (
                res * torch.rsqrt(res.square().mean(-1, keepdim=True) + norm_eps) * nw_in.float()[:, None, None, :]
            ).to(torch.bfloat16)

        with torch.no_grad():
            y_ng = fused_attention_residual_blocks_rms_norm(
                p_attn0, q_attn0, nw_attn0, eps, norm_eps, torch.bfloat16, *b_list
            )
            y_ng_ref = _eager_res_norm(b_list, p_attn0, q_attn0, nw_attn0)
            torch.testing.assert_close(y_ng, y_ng_ref, rtol=2e-2, atol=2e-2)

        b_refs = [b.clone().requires_grad_(req_b0 if i == 0 else True) for i, b in enumerate(b_list)]
        p_ref = p_attn0.clone().requires_grad_(req_p)
        attn_ref = _eager_res_norm(b_refs, p_ref, q_attn0, nw_attn0)
        res_ref = attn_ref.float().mean(dim=0) + (0.0 if is_boundary else p_ref.float())
        mlp_blocks_ref = (*b_refs, p_ref) if is_boundary else tuple(b_refs)
        out_ref = _eager_res_norm(mlp_blocks_ref, res_ref, q_mlp0, nw_mlp0)
        out_ref.backward(dy_mlp)

        b_f = [b.clone().requires_grad_(req_b0 if i == 0 else True) for i, b in enumerate(b_list)]
        p_f = p_attn0.clone().requires_grad_(req_p)
        accum_box: list[list[torch.Tensor | None] | None] = [None]
        skip_box: list[torch.Tensor | None] | None = [None] if is_boundary else None
        attn_f = fused_attention_residual_blocks_rms_norm(
            p_f,
            q_attn0,
            nw_attn0,
            eps,
            norm_eps,
            torch.bfloat16,
            *b_f,
            skip_dxp_box=skip_box,
            accum_dx_blocks_box=accum_box,
        )
        res_f = attn_f.float().mean(dim=0) + (0.0 if is_boundary else p_f.float())
        mlp_blocks_full = (*b_f, p_f) if is_boundary else tuple(b_f)
        emit_mask = 0
        for idx, blk in enumerate(mlp_blocks_full):
            if blk.requires_grad:
                emit_mask |= 1 << idx
        mlp_blocks_det = tuple(blk.detach() if blk.requires_grad else blk for blk in mlp_blocks_full)
        out_f = fused_attention_residual_blocks_rms_norm(
            res_f,
            q_mlp0,
            nw_mlp0,
            eps,
            norm_eps,
            torch.bfloat16,
            *mlp_blocks_det,
            emit_dx_blocks_box=accum_box,
            emit_block_grad_mask=emit_mask,
            emit_last_skip_box=skip_box,
        )
        out_f.backward(dy_mlp)

        assert accum_box[0] is None
        if skip_box is not None:
            assert skip_box[0] is None
        torch.testing.assert_close(out_f, out_ref, rtol=2e-2, atol=2e-2)
        for i, (got_b, ref_b) in enumerate(zip(b_f, b_refs, strict=True)):
            if req_b0 if i == 0 else True:
                torch.testing.assert_close(got_b.grad, ref_b.grad, rtol=3e-2, atol=3e-2)
            else:
                assert got_b.grad is None
        if req_p:
            torch.testing.assert_close(p_f.grad, p_ref.grad, rtol=3e-2, atol=3e-2)
        else:
            assert p_f.grad is None
    log("  in-place dx_blocks accum (non-boundary & boundary, 1q/3q/9000, mixed frozen) + no_grad SAVE_STATS: PASS")


def check_cross_layer_dx_blocks_accum() -> None:
    """Cross-layer in-place ``dx_blocks`` accumulation (``final_input`` -> layers -> boundary layers) matches
    ``UPSTREAM_TEXT_MODEL_FORWARD`` across GC off/reentrant/non-reentrant, Full FT (active ``b_0``) and LoRA
    (frozen ``embed_tokens`` / ``b_0``), and ``retain_graph=True``."""
    apply_inkling2_patches()
    gen = torch.Generator(device=DEV).manual_seed(71)
    model_overrides = {
        "num_hidden_layers": 9,
        "block_size": 3,
        "layer_types": ["full_attention" if (i + 1) % 3 == 0 else "sliding_attention" for i in range(9)],
    }

    cases = [
        ("full_ft", torch.float32, None, True),
        ("full_ft", torch.float32, True, False),
        ("full_ft", torch.float32, False, False),
        ("lora_frozen_embed_leaf", torch.float32, None, False),
        ("lora_frozen_embed_leaf", torch.float32, True, False),
        ("lora_frozen_embed_leaf", torch.float32, False, False),
        ("lora_frozen_embed_leaf", torch.bfloat16, True, False),
        ("partial_frozen_prefix", torch.float32, True, False),
    ]
    for mode_name, run_dtype, gc_mode, retain in cases:
        torch.manual_seed(17)
        model = (
            tiny_family_model(TINY_MOE_FAMILIES["inkling2_text"], overrides=model_overrides)
            .to(device=DEV, dtype=run_dtype)
            .train()
        )
        for module in model.modules():
            if isinstance(module, Inkling2BlockAttentionResidual):
                torch.nn.init.normal_(module.query, std=0.4)
        model.config._attn_implementation = "eager"
        if mode_name in ("lora_frozen_embed_leaf", "partial_frozen_prefix"):
            for p in model.parameters():
                p.requires_grad_(False)
            start_layer = 3 if mode_name == "partial_frozen_prefix" else 0
            for layer in model.model.layers[start_layer:]:
                for proj_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    getattr(layer.self_attn, proj_name).linear.weight.requires_grad_(True)
                layer.self_attn.relative_position_bias.linear.weight.requires_grad_(True)
            model.lm_head.weight.requires_grad_(False)
            if mode_name == "lora_frozen_embed_leaf":
                # Matches PEFT/TRL LoRA+GC training so frozen_embed_leaf=True activates on Layer 0 and blocks[0].
                model.enable_input_require_grads()
        if gc_mode is not None:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": gc_mode})

        input_ids = torch.randint(3, model.config.vocab_size, (2, 20), device=DEV, generator=gen)
        probe_embeds = model.model.embed_tokens(input_ids)
        assert inkling2_family._can_use_cross_layer_dx_accum(model.model, probe_embeds, {})

        def _run():
            model.zero_grad(set_to_none=True)
            logits = model(input_ids=input_ids, use_cache=False).logits
            loss = logits.float().square().mean()
            loss.backward(retain_graph=retain)
            if retain:
                loss.backward()
            return logits.detach().clone(), {
                n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None
            }

        patched_logits, patched_grads = _run()
        with mock.patch.object(inkling2_modeling.Inkling2TextModel, "forward", UPSTREAM_TEXT_MODEL_FORWARD):
            upstream_logits, upstream_grads = _run()
        tol = 2e-2 if run_dtype == torch.bfloat16 else 1e-3
        l_tol = 1e-2 if run_dtype == torch.bfloat16 else 1e-4
        torch.testing.assert_close(patched_logits, upstream_logits, rtol=l_tol, atol=l_tol)
        assert patched_grads.keys() == upstream_grads.keys()
        for name in upstream_grads:
            if run_dtype == torch.bfloat16:
                g_p, g_u = patched_grads[name].float(), upstream_grads[name].float()
                rel = (g_p - g_u).norm() / g_u.norm().clamp(min=1e-6)
                assert rel.item() < tol, f"{mode_name} bf16 {name}: rel_err={rel.item():.4e}"
            else:
                torch.testing.assert_close(patched_grads[name], upstream_grads[name], rtol=tol, atol=tol, msg=name)
    log(
        "  cross-layer in-place dx_blocks accum (fp32+bf16, GC off/reentrant/non-reentrant, Full FT/LoRA/partial): PASS"
    )

    # Verify all MAX_BLOCKS buckets (0, 1, 2, 3, 4, 5, 8) on 1q & 3q SPLIT_TILE (hidden=4608, FUSE_RMS_NORM=True,
    # frozen q/nw) and static K=4 2-row unrolled interior conv (seq_len=96, hidden=4608, pos=None & packed, masked).
    eps = 1e-6
    for num_q in (1, 3):
        q = torch.randn(num_q, HIDDEN, device=DEV, dtype=torch.float32, generator=gen)
        nw = torch.randn(num_q, HIDDEN, device=DEV, dtype=torch.float32, generator=gen)
        part_dtypes = (torch.float32, torch.bfloat16) if num_q == 3 else (torch.float32,)
        for part_dt in part_dtypes:
            for n_blk in (0, 1, 2, 3, 4, 5, 8):
                blks = [
                    torch.randn(1, 24, HIDDEN, device=DEV, dtype=torch.bfloat16, generator=gen) for _ in range(n_blk)
                ]
                part = torch.randn(1, 24, HIDDEN, device=DEV, dtype=part_dt, generator=gen)
                go = torch.randn(num_q, 1, 24, HIDDEN, device=DEV, dtype=torch.bfloat16, generator=gen)
                blks_r = [b.clone().requires_grad_(True) for b in blks]
                part_r = part.clone().requires_grad_(True)
                stacked = (
                    torch.cat([*(b.float().unsqueeze(-2) for b in blks_r), part_r.float().unsqueeze(-2)], dim=-2)
                    if n_blk > 0
                    else part_r.float().unsqueeze(-2)
                )
                normed = stacked * torch.rsqrt(stacked.square().mean(-1, keepdim=True) + eps)
                w = (normed @ q.T * (HIDDEN**-0.5)).softmax(dim=-2)
                y_ref = (w.transpose(-1, -2) @ normed).permute(2, 0, 1, 3)
                y_ref = (y_ref * torch.rsqrt(y_ref.square().mean(-1, keepdim=True) + eps) * nw[:, None, None, :]).to(
                    torch.bfloat16
                )
                y_ref.backward(go)

                blks_f = [b.clone().requires_grad_(True) for b in blks]
                part_f = part.clone().requires_grad_(True)
                use_boxes = n_blk in (1, 2, 3, 8)
                skip_val = (
                    torch.randn(1, 24, HIDDEN, device=DEV, dtype=torch.bfloat16, generator=gen) if use_boxes else None
                )
                acc_vals = (
                    [torch.randn(1, 24, HIDDEN, device=DEV, dtype=torch.bfloat16, generator=gen) for _ in range(n_blk)]
                    if use_boxes
                    else None
                )
                y_f = fused_attention_residual_blocks_rms_norm(
                    part_f,
                    q,
                    nw,
                    eps,
                    eps,
                    torch.bfloat16,
                    *blks_f,
                    skip_dxp_box=[skip_val] if use_boxes else None,
                    accum_dx_blocks_box=[[a.clone() for a in acc_vals]] if use_boxes else None,
                )
                y_f.backward(go)
                torch.testing.assert_close(y_f.float(), y_ref.float(), rtol=2e-2, atol=2e-2)
                exp_part_g = part_r.grad.float() + skip_val.float() if skip_val is not None else part_r.grad.float()
                torch.testing.assert_close(part_f.grad.float(), exp_part_g, rtol=3e-2, atol=3e-2)
                for idx_b, (bf, br) in enumerate(zip(blks_f, blks_r, strict=True)):
                    exp_bg = br.grad.float() + acc_vals[idx_b].float() if acc_vals is not None else br.grad.float()
                    torch.testing.assert_close(bf.grad.float(), exp_bg, rtol=3e-2, atol=3e-2)

    inv_scale_k4 = 1.0 / math.sqrt(5.0)
    for has_mask, has_pos, has_add in ((False, False, True), (False, True, True), (True, False, False)):
        x0 = torch.randn(1, 96, HIDDEN, device=DEV, dtype=torch.bfloat16, generator=gen)
        w0 = torch.randn(HIDDEN, 4, device=DEV, dtype=torch.bfloat16, generator=gen)
        add0 = torch.randn(1, 96, HIDDEN, device=DEV, dtype=torch.float32, generator=gen) if has_add else None
        mask0 = (torch.rand(1, 96, device=DEV, generator=gen) > 0.25).to(torch.bfloat16) if has_mask else None
        pos0 = (
            torch.cat([torch.arange(48, device=DEV), torch.arange(48, device=DEV)]).unsqueeze(0) if has_pos else None
        )
        dy0 = torch.randn(1, 96, HIDDEN, device=DEV, dtype=torch.float32, generator=gen)

        xr = x0.clone().requires_grad_(True)
        ar = None if add0 is None else add0.clone().requires_grad_(True)
        xm = xr.float() * mask0.float().unsqueeze(-1) if mask0 is not None else xr.float()
        conv_ref = torch.zeros_like(xm)
        for lag in range(4):
            src = torch.zeros_like(xm)
            src[:, lag:, :] = xm[:, : 96 - lag, :]
            if pos0 is not None:
                src = torch.where((pos0 >= lag).unsqueeze(-1), src, 0.0)
            conv_ref = conv_ref + src * w0[:, 3 - lag].float()
        conv_ref = ((xr.float() + conv_ref) * inv_scale_k4).to(torch.bfloat16).float()
        yr = conv_ref + ar if ar is not None else conv_ref
        yr.backward(dy0)

        xf = x0.clone().requires_grad_(True)
        af = None if add0 is None else add0.clone().requires_grad_(True)
        yf = fused_static_short_conv(xf, w0, None, mask0, pos0, add_residual=af, out_dtype=torch.float32)
        yf.backward(dy0)
        # conv_ref rounds to bf16 before adding ar, so 1e-7 fp32 weight-scale differences can flip 1 bf16 ULP (0.0078).
        torch.testing.assert_close(yf, yr, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(xf.grad.float(), xr.grad.float(), rtol=2e-2, atol=2e-2)
        if af is not None:
            torch.testing.assert_close(af.grad, ar.grad, rtol=1e-4, atol=1e-4)
    log("  MAX_BLOCKS buckets (0..8, 1q/3q, H=4608) + static K=4 2-row interior conv parity: PASS")


@gpu_test_main(exact_world_size=1, prefix="inkling2_block_residual", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "one_query", lambda: check_matches_upstream_in_no_more_memory(1))
    record_check(checks, "three_queries", lambda: check_matches_upstream_in_no_more_memory(3))
    record_check(checks, "residual_edge_cases_and_dual_norm", check_residual_edge_cases_and_dual_norm)
    record_check(checks, "short_conv_parity", check_short_conv_parity)
    record_check(checks, "zero_copy_blocks_and_checkpoint_parity", check_zero_copy_blocks_and_checkpoint_parity)
    record_check(
        checks,
        "fused_residual_rms_norm_and_multitile_fallback",
        check_fused_residual_rms_norm_and_multitile_fallback,
    )
    record_check(checks, "dx_blocks_accum_and_no_grad_stats", check_dx_blocks_accum_and_no_grad_stats)
    record_check(checks, "cross_layer_dx_blocks_accum", check_cross_layer_dx_blocks_accum)
    return {"checks": checks}


if __name__ == "__main__":
    run()
