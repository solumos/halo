"""Fused Triton MoE routing kernel (sigmoid or full-E softmax, optional selection-only bias, top-k, optional
renormalization and scaling) for single-group ``EPGroupLimitedMoELayerBase`` families."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.kernels.triton_launch import launch_triton_kernel, try_direct_launch

MAX_FUSED_ROUTING_EXPERTS = 512
MAX_FUSED_ROUTING_TOP_K = 16
# 4 rows/CTA at 4 warps/CTA (1 warp/row for E<=128) lifts B300 occupancy from 32 to 64 warps/SM, cuts CTA count and
# bias reloads 4x, and coalesces topk_idx/raw_scores/topk_weights into full cache-line transfers.
_ROUTING_2D_BLOCK_M = 4
_ROUTING_2D_MAX_E_PAD = 128
_ROUTING_2D_MIN_TOKENS = 256


def _routing_num_warps(e_pad: int) -> int:
    """1 warp for ``e_pad <= 128`` (zero ``bar.sync``, zero shared memory, full 128-bit ``.v4.b32`` vectorization)."""
    if e_pad <= 128:
        return 1
    if e_pad <= 256:
        return 2
    return 4


@triton.jit
def _moe_routing_fwd_kernel(
    logits_ptr,
    bias_ptr,
    topk_idx_ptr,
    raw_scores_ptr,
    topk_weights_ptr,
    norm_eps,
    routed_scaling_factor,
    NUM_EXPERTS: tl.constexpr,
    TOP_K: tl.constexpr,
    K_PAD: tl.constexpr,
    E_PAD: tl.constexpr,
    EVEN_E: tl.constexpr,
    USE_SOFTMAX: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    NORM_TOPK_PROB: tl.constexpr,
    SAVE_FOR_BWD: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    row_stride: tl.constexpr = E_PAD if EVEN_E else NUM_EXPERTS
    cols = tl.arange(0, E_PAD)
    if EVEN_E:
        logits = tl.load(logits_ptr + row * row_stride + cols, eviction_policy="evict_first").to(tl.float32)
    else:
        col_mask = cols < NUM_EXPERTS
        logits = tl.load(
            logits_ptr + row * row_stride + cols,
            mask=col_mask,
            other=float("-inf"),
            eviction_policy="evict_first",
        ).to(tl.float32)

    if USE_SOFTMAX:
        max_l = tl.max(logits, axis=0)
        exp_l = tl.exp(logits - max_l)
        if not EVEN_E:
            exp_l = tl.where(col_mask, exp_l, 0.0)
        scores = exp_l / tl.sum(exp_l, axis=0)
    else:
        scores = tl.sigmoid(logits)
        if not EVEN_E:
            scores = tl.where(col_mask, scores, 0.0)

    if HAS_BIAS:
        if EVEN_E:
            bias = tl.load(bias_ptr + cols).to(tl.float32)
            sel = scores + bias
        else:
            bias = tl.load(bias_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
            sel = tl.where(col_mask, scores + bias, float("-inf"))
    else:
        sel = scores if EVEN_E else tl.where(col_mask, scores, float("-inf"))

    k_offs = tl.arange(0, K_PAD)
    k_mask = k_offs < TOP_K
    idx_vec = tl.zeros([K_PAD], dtype=tl.int64)
    raw_vec = tl.zeros([K_PAD], dtype=tl.float32)

    for k in tl.static_range(TOP_K):
        best_idx = tl.argmax(sel, axis=0, tie_break_left=True).to(tl.int64)
        is_best = cols == best_idx
        w_k = tl.sum(tl.where(is_best, scores, 0.0), axis=0)
        idx_vec = tl.where(k_offs == k, best_idx, idx_vec)
        raw_vec = tl.where(k_offs == k, w_k, raw_vec)
        sel = tl.where(is_best, float("-inf"), sel)

    if NORM_TOPK_PROB:
        denom = tl.sum(tl.where(k_mask, raw_vec, 0.0), axis=0) + norm_eps
        out_w = (raw_vec / denom) * routed_scaling_factor
    else:
        out_w = raw_vec * routed_scaling_factor

    base_k = row * TOP_K + k_offs
    tl.store(topk_idx_ptr + base_k, idx_vec, mask=k_mask)
    if SAVE_FOR_BWD:
        tl.store(raw_scores_ptr + base_k, raw_vec, mask=k_mask)
    tl.store(topk_weights_ptr + base_k, out_w, mask=k_mask)


@triton.jit
def _moe_routing_bwd_kernel(
    grad_weights_ptr,
    topk_idx_ptr,
    raw_scores_ptr,
    logits_ptr,
    grad_logits_ptr,
    norm_eps,
    routed_scaling_factor,
    NUM_EXPERTS: tl.constexpr,
    TOP_K: tl.constexpr,
    E_PAD: tl.constexpr,
    EVEN_E: tl.constexpr,
    USE_SOFTMAX: tl.constexpr,
    NORM_TOPK_PROB: tl.constexpr,
    HAS_LOGITS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    row_stride: tl.constexpr = E_PAD if EVEN_E else NUM_EXPERTS
    cols = tl.arange(0, E_PAD)
    if not EVEN_E:
        col_mask = cols < NUM_EXPERTS

    base_k = row * TOP_K
    sum_r = 0.0
    weighted_dot = 0.0
    if NORM_TOPK_PROB:
        for k in tl.static_range(TOP_K):
            gw_k = tl.load(grad_weights_ptr + base_k + k).to(tl.float32) * routed_scaling_factor
            r_k = tl.load(raw_scores_ptr + base_k + k).to(tl.float32)
            sum_r += r_k
            weighted_dot += gw_k * r_k
    denom = sum_r + norm_eps
    inv_denom = 1.0 / denom if NORM_TOPK_PROB else 1.0
    dot_term = weighted_dot * inv_denom if NORM_TOPK_PROB else 0.0

    if USE_SOFTMAX:
        # Under normalized top-k softmax, dot = sum_k r_k * d_raw_k = dot_term * (denom - sum_r) / denom.
        # Whenever HAS_LOGITS is False (norm_eps == 0.0) or denom == sum_r in fp32 (all finite rows with
        # sum_r >= ~1.7e-13 at eps=1e-20), dot == 0 identically and we never read logits_ptr (including on NaN rows).
        if NORM_TOPK_PROB and ((not HAS_LOGITS) or (denom == sum_r)):
            d_logits = tl.zeros([E_PAD], dtype=tl.float32)
            for k in tl.static_range(TOP_K):
                idx_k = tl.load(topk_idx_ptr + base_k + k)
                gw_k = tl.load(grad_weights_ptr + base_k + k).to(tl.float32) * routed_scaling_factor
                r_k = tl.load(raw_scores_ptr + base_k + k).to(tl.float32)
                dr_k = (gw_k - dot_term) * inv_denom
                d_logits = tl.where(cols == idx_k, r_k * dr_k, d_logits)
        else:
            if EVEN_E:
                logits = tl.load(logits_ptr + row * row_stride + cols, eviction_policy="evict_first").to(tl.float32)
                max_l = tl.max(logits, axis=0)
                exp_l = tl.exp(logits - max_l)
            else:
                logits = tl.load(
                    logits_ptr + row * row_stride + cols,
                    mask=col_mask,
                    other=float("-inf"),
                    eviction_policy="evict_first",
                ).to(tl.float32)
                max_l = tl.max(logits, axis=0)
                exp_l = tl.where(col_mask, tl.exp(logits - max_l), 0.0)
            scores = exp_l / tl.sum(exp_l, axis=0)
            dot = 0.0
            d_scores = tl.zeros([E_PAD], dtype=tl.float32)
            for k in tl.static_range(TOP_K):
                idx_k = tl.load(topk_idx_ptr + base_k + k)
                gw_k = tl.load(grad_weights_ptr + base_k + k).to(tl.float32) * routed_scaling_factor
                r_k = tl.load(raw_scores_ptr + base_k + k).to(tl.float32)
                dr_k = (gw_k - dot_term) * inv_denom if NORM_TOPK_PROB else gw_k
                dot += r_k * dr_k
                d_scores = tl.where(cols == idx_k, dr_k, d_scores)
            d_logits = scores * (d_scores - dot)
    else:
        d_logits = tl.zeros([E_PAD], dtype=tl.float32)
        for k in tl.static_range(TOP_K):
            idx_k = tl.load(topk_idx_ptr + base_k + k)
            gw_k = tl.load(grad_weights_ptr + base_k + k).to(tl.float32) * routed_scaling_factor
            r_k = tl.load(raw_scores_ptr + base_k + k).to(tl.float32)
            dr_k = (gw_k - dot_term) * inv_denom if NORM_TOPK_PROB else gw_k
            d_logits = tl.where(cols == idx_k, dr_k * r_k * (1.0 - r_k), d_logits)

    if EVEN_E:
        tl.store(grad_logits_ptr + row * row_stride + cols, d_logits)
    else:
        tl.store(grad_logits_ptr + row * row_stride + cols, d_logits, mask=col_mask)


@triton.jit(do_not_specialize=["n_tokens"])
def _moe_routing_fwd_2d_kernel(
    logits_ptr,
    bias_ptr,
    topk_idx_ptr,
    raw_scores_ptr,
    topk_weights_ptr,
    n_tokens,
    norm_eps,
    routed_scaling_factor,
    BLOCK_M: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    TOP_K: tl.constexpr,
    K_PAD: tl.constexpr,
    E_PAD: tl.constexpr,
    EVEN_E: tl.constexpr,
    USE_SOFTMAX: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    NORM_TOPK_PROB: tl.constexpr,
    SAVE_FOR_BWD: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = rows < n_tokens
    row_stride: tl.constexpr = E_PAD if EVEN_E else NUM_EXPERTS
    cols = tl.arange(0, E_PAD)
    if EVEN_E:
        load_mask = row_mask[:, None]
    else:
        col_mask = cols < NUM_EXPERTS
        load_mask = row_mask[:, None] & col_mask[None, :]
    logits = tl.load(
        logits_ptr + rows[:, None] * row_stride + cols[None, :],
        mask=load_mask,
        other=float("-inf"),
        eviction_policy="evict_first",
    ).to(tl.float32)

    if USE_SOFTMAX:
        max_l = tl.max(logits, axis=1)[:, None]
        exp_l = tl.exp(logits - max_l)
        if not EVEN_E:
            exp_l = tl.where(col_mask[None, :], exp_l, 0.0)
        scores = exp_l / tl.sum(exp_l, axis=1)[:, None]
    else:
        scores = tl.sigmoid(logits)
        if not EVEN_E:
            scores = tl.where(col_mask[None, :], scores, 0.0)

    if HAS_BIAS:
        if EVEN_E:
            bias = tl.load(bias_ptr + cols).to(tl.float32)
            sel = scores + bias[None, :]
        else:
            bias = tl.load(bias_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
            sel = tl.where(col_mask[None, :], scores + bias[None, :], float("-inf"))
    else:
        sel = scores if EVEN_E else tl.where(col_mask[None, :], scores, float("-inf"))

    k_offs = tl.arange(0, K_PAD)
    k_mask = k_offs < TOP_K
    idx_vec = tl.zeros([BLOCK_M, K_PAD], dtype=tl.int64)
    raw_vec = tl.zeros([BLOCK_M, K_PAD], dtype=tl.float32)

    for k in tl.static_range(TOP_K):
        best_idx = tl.argmax(sel, axis=1, tie_break_left=True).to(tl.int64)
        is_best = cols[None, :] == best_idx[:, None]
        w_k = tl.sum(tl.where(is_best, scores, 0.0), axis=1)
        idx_vec = tl.where(k_offs[None, :] == k, best_idx[:, None], idx_vec)
        raw_vec = tl.where(k_offs[None, :] == k, w_k[:, None], raw_vec)
        sel = tl.where(is_best, float("-inf"), sel)

    if NORM_TOPK_PROB:
        denom = tl.sum(tl.where(k_mask[None, :], raw_vec, 0.0), axis=1)[:, None] + norm_eps
        out_w = (raw_vec / denom) * routed_scaling_factor
    else:
        out_w = raw_vec * routed_scaling_factor

    base_k = rows[:, None] * TOP_K + k_offs[None, :]
    store_k_mask = row_mask[:, None] & k_mask[None, :]
    tl.store(topk_idx_ptr + base_k, idx_vec, mask=store_k_mask)
    if SAVE_FOR_BWD:
        tl.store(raw_scores_ptr + base_k, raw_vec, mask=store_k_mask)
    tl.store(topk_weights_ptr + base_k, out_w, mask=store_k_mask)


@triton.jit(do_not_specialize=["n_tokens"])
def _moe_routing_bwd_2d_kernel(
    grad_weights_ptr,
    topk_idx_ptr,
    raw_scores_ptr,
    logits_ptr,
    grad_logits_ptr,
    n_tokens,
    norm_eps,
    routed_scaling_factor,
    BLOCK_M: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    TOP_K: tl.constexpr,
    K_PAD: tl.constexpr,
    E_PAD: tl.constexpr,
    EVEN_E: tl.constexpr,
    USE_SOFTMAX: tl.constexpr,
    NORM_TOPK_PROB: tl.constexpr,
    HAS_LOGITS: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = rows < n_tokens
    row_stride: tl.constexpr = E_PAD if EVEN_E else NUM_EXPERTS
    cols = tl.arange(0, E_PAD)
    if EVEN_E:
        store_mask = row_mask[:, None]
    else:
        col_mask = cols < NUM_EXPERTS
        store_mask = row_mask[:, None] & col_mask[None, :]

    k_offs = tl.arange(0, K_PAD)
    k_mask = k_offs < TOP_K
    rk_mask = row_mask[:, None] & k_mask[None, :]
    base_k = rows[:, None] * TOP_K + k_offs[None, :]
    gw = tl.load(grad_weights_ptr + base_k, mask=rk_mask, other=0.0).to(tl.float32) * routed_scaling_factor
    r = tl.load(raw_scores_ptr + base_k, mask=rk_mask, other=0.0).to(tl.float32)
    idx = tl.load(topk_idx_ptr + base_k, mask=rk_mask, other=-1).to(tl.int32)

    if NORM_TOPK_PROB:
        sum_r = tl.sum(r, axis=1)
        weighted_dot = tl.sum(gw * r, axis=1)
        denom = sum_r + norm_eps
        inv_denom = 1.0 / denom
        dot_term = weighted_dot * inv_denom
        dr = (gw - dot_term[:, None]) * inv_denom[:, None]
    else:
        sum_r = tl.zeros([BLOCK_M], dtype=tl.float32)
        denom = sum_r + norm_eps
        dr = gw

    if USE_SOFTMAX:
        fast_softmax = NORM_TOPK_PROB and (
            (not HAS_LOGITS) or (tl.min(tl.where(row_mask, (denom == sum_r).to(tl.int32), 1), axis=0) != 0)
        )
        if fast_softmax:
            scatter_vals = r * dr
            d_logits = tl.zeros([BLOCK_M, E_PAD], dtype=tl.float32)
            for k in tl.static_range(TOP_K):
                k_sel = k_offs[None, :] == k
                idx_k = tl.sum(tl.where(k_sel, idx, 0), axis=1)
                val_k = tl.sum(tl.where(k_sel, scatter_vals, 0.0), axis=1)
                d_logits = tl.where(cols[None, :] == idx_k[:, None], val_k[:, None], d_logits)
        else:
            logits = tl.load(
                logits_ptr + rows[:, None] * row_stride + cols[None, :],
                mask=store_mask,
                other=float("-inf"),
                eviction_policy="evict_first",
            ).to(tl.float32)
            max_l = tl.max(logits, axis=1)[:, None]
            exp_l = tl.exp(logits - max_l)
            if not EVEN_E:
                exp_l = tl.where(col_mask[None, :], exp_l, 0.0)
            scores = exp_l / tl.sum(exp_l, axis=1)[:, None]
            dot = tl.sum(tl.where(k_mask[None, :], r * dr, 0.0), axis=1)[:, None]
            d_scores = tl.zeros([BLOCK_M, E_PAD], dtype=tl.float32)
            for k in tl.static_range(TOP_K):
                k_sel = k_offs[None, :] == k
                idx_k = tl.sum(tl.where(k_sel, idx, 0), axis=1)
                val_k = tl.sum(tl.where(k_sel, dr, 0.0), axis=1)
                d_scores = tl.where(cols[None, :] == idx_k[:, None], val_k[:, None], d_scores)
            d_logits = scores * (d_scores - dot)
    else:
        scatter_vals = dr * r * (1.0 - r)
        d_logits = tl.zeros([BLOCK_M, E_PAD], dtype=tl.float32)
        for k in tl.static_range(TOP_K):
            k_sel = k_offs[None, :] == k
            idx_k = tl.sum(tl.where(k_sel, idx, 0), axis=1)
            val_k = tl.sum(tl.where(k_sel, scatter_vals, 0.0), axis=1)
            d_logits = tl.where(cols[None, :] == idx_k[:, None], val_k[:, None], d_logits)

    tl.store(grad_logits_ptr + rows[:, None] * row_stride + cols[None, :], d_logits, mask=store_mask)


def _launch_moe_routing_fwd(
    router_logits: torch.Tensor,
    bias: torch.Tensor | None,
    top_k: int,
    use_softmax: bool,
    norm_topk_prob: bool,
    norm_eps: float,
    routed_scaling_factor: float,
    *,
    save_for_bwd: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
    logits_c = router_logits if router_logits.is_contiguous() else router_logits.contiguous()
    n_tokens, num_experts = logits_c.shape
    device = logits_c.device
    has_bias = bias is not None

    topk_idx = torch.empty((n_tokens, top_k), dtype=torch.long, device=device)
    topk_weights = torch.empty((n_tokens, top_k), dtype=torch.float32, device=device)
    raw_scores = torch.empty((n_tokens, top_k), dtype=torch.float32, device=device) if save_for_bwd else None

    if n_tokens > 0:
        bias_c = (bias if bias.is_contiguous() else bias.contiguous()) if has_bias else logits_c
        raw_buf = raw_scores if raw_scores is not None else topk_weights
        dev_idx = (device.index or 0) if device.type == "cuda" else -1
        align_or = (
            logits_c.data_ptr()
            | bias_c.data_ptr()
            | topk_idx.data_ptr()
            | raw_buf.data_ptr()
            | topk_weights.data_ptr()
        ) & 15
        e_pad = max(16, triton.next_power_of_2(num_experts))
        use_2d = e_pad <= _ROUTING_2D_MAX_E_PAD and n_tokens >= _ROUTING_2D_MIN_TOKENS
        if use_2d:
            n_ctas = triton.cdiv(n_tokens, _ROUTING_2D_BLOCK_M)
            cache_key = (
                _moe_routing_fwd_2d_kernel,
                dev_idx,
                logits_c.dtype,
                bias_c.dtype,
                num_experts,
                top_k,
                use_softmax,
                has_bias,
                norm_topk_prob,
                save_for_bwd,
            )
            runtime_args = (
                logits_c,
                bias_c,
                topk_idx,
                raw_buf,
                topk_weights,
                n_tokens,
                float(norm_eps),
                float(routed_scaling_factor),
            )
            if not try_direct_launch(
                _moe_routing_fwd_2d_kernel, n_ctas, 1, 1, cache_key, dev_idx, align_or, runtime_args
            ):
                k_pad = max(4, triton.next_power_of_2(top_k))
                launch_triton_kernel(
                    _moe_routing_fwd_2d_kernel,
                    (n_ctas,),
                    cache_key,
                    dev_idx,
                    align_or,
                    runtime_args,
                    {
                        "BLOCK_M": _ROUTING_2D_BLOCK_M,
                        "NUM_EXPERTS": num_experts,
                        "TOP_K": top_k,
                        "K_PAD": k_pad,
                        "E_PAD": e_pad,
                        "EVEN_E": num_experts == e_pad,
                        "USE_SOFTMAX": use_softmax,
                        "HAS_BIAS": has_bias,
                        "NORM_TOPK_PROB": norm_topk_prob,
                        "SAVE_FOR_BWD": save_for_bwd,
                        "num_warps": _ROUTING_2D_BLOCK_M,
                    },
                )
        else:
            cache_key = (
                _moe_routing_fwd_kernel,
                dev_idx,
                logits_c.dtype,
                bias_c.dtype,
                num_experts,
                top_k,
                use_softmax,
                has_bias,
                norm_topk_prob,
                save_for_bwd,
            )
            runtime_args = (
                logits_c,
                bias_c,
                topk_idx,
                raw_buf,
                topk_weights,
                float(norm_eps),
                float(routed_scaling_factor),
            )
            if not try_direct_launch(
                _moe_routing_fwd_kernel, n_tokens, 1, 1, cache_key, dev_idx, align_or, runtime_args
            ):
                k_pad = max(4, triton.next_power_of_2(top_k))
                launch_triton_kernel(
                    _moe_routing_fwd_kernel,
                    (n_tokens,),
                    cache_key,
                    dev_idx,
                    align_or,
                    runtime_args,
                    {
                        "NUM_EXPERTS": num_experts,
                        "TOP_K": top_k,
                        "K_PAD": k_pad,
                        "E_PAD": e_pad,
                        "EVEN_E": num_experts == e_pad,
                        "USE_SOFTMAX": use_softmax,
                        "HAS_BIAS": has_bias,
                        "NORM_TOPK_PROB": norm_topk_prob,
                        "SAVE_FOR_BWD": save_for_bwd,
                        "num_warps": _routing_num_warps(e_pad),
                    },
                )
    return topk_idx, topk_weights, raw_scores, logits_c


class _FusedMoERouting(torch.autograd.Function):
    """Fused single-group routing with exact sigmoid or full-E softmax backward."""

    @staticmethod
    def forward(
        ctx,
        router_logits: torch.Tensor,
        bias: torch.Tensor | None,
        top_k: int,
        use_softmax: bool,
        norm_topk_prob: bool,
        norm_eps: float,
        routed_scaling_factor: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        topk_idx, topk_weights, raw_scores, logits_c = _launch_moe_routing_fwd(
            router_logits,
            bias,
            top_k,
            use_softmax,
            norm_topk_prob,
            norm_eps,
            routed_scaling_factor,
            save_for_bwd=True,
        )
        # Save logits_c (already allocated by router linear) only when softmax backward may need exact recompute.
        need_logits = use_softmax and not (norm_topk_prob and norm_eps == 0.0)
        ctx.save_for_backward(topk_idx, raw_scores, logits_c if need_logits else None)
        ctx.num_experts = logits_c.shape[1]
        ctx.top_k = top_k
        ctx.use_softmax = use_softmax
        ctx.norm_topk_prob = norm_topk_prob
        ctx.norm_eps = float(norm_eps)
        ctx.routed_scaling_factor = float(routed_scaling_factor)
        ctx.logits_dtype = router_logits.dtype
        ctx.mark_non_differentiable(topk_idx)
        ctx.set_materialize_grads(False)
        return topk_idx, topk_weights

    @staticmethod
    @once_differentiable
    def backward(ctx, _idx_grad, grad_weights):
        if grad_weights is None or not ctx.needs_input_grad[0]:
            return None, None, None, None, None, None, None
        topk_idx, raw_scores, saved_logits = ctx.saved_tensors
        grad_w_c = grad_weights if grad_weights.is_contiguous() else grad_weights.contiguous()
        n_tokens = grad_w_c.shape[0]
        num_experts = ctx.num_experts
        grad_logits = torch.empty((n_tokens, num_experts), dtype=ctx.logits_dtype, device=grad_w_c.device)

        if n_tokens > 0:
            has_logits = saved_logits is not None
            logits_buf = saved_logits if has_logits else grad_logits
            dev_idx = (grad_w_c.device.index or 0) if grad_w_c.device.type == "cuda" else -1
            align_or = (
                grad_w_c.data_ptr()
                | topk_idx.data_ptr()
                | raw_scores.data_ptr()
                | logits_buf.data_ptr()
                | grad_logits.data_ptr()
            ) & 15
            e_pad = max(16, triton.next_power_of_2(num_experts))
            use_2d = e_pad <= _ROUTING_2D_MAX_E_PAD and n_tokens >= _ROUTING_2D_MIN_TOKENS
            if use_2d:
                n_ctas = triton.cdiv(n_tokens, _ROUTING_2D_BLOCK_M)
                cache_key = (
                    _moe_routing_bwd_2d_kernel,
                    dev_idx,
                    grad_w_c.dtype,
                    logits_buf.dtype,
                    grad_logits.dtype,
                    num_experts,
                    ctx.top_k,
                    ctx.use_softmax,
                    ctx.norm_topk_prob,
                    has_logits,
                )
                runtime_args = (
                    grad_w_c,
                    topk_idx,
                    raw_scores,
                    logits_buf,
                    grad_logits,
                    n_tokens,
                    ctx.norm_eps,
                    ctx.routed_scaling_factor,
                )
                if not try_direct_launch(
                    _moe_routing_bwd_2d_kernel, n_ctas, 1, 1, cache_key, dev_idx, align_or, runtime_args
                ):
                    k_pad = max(4, triton.next_power_of_2(ctx.top_k))
                    launch_triton_kernel(
                        _moe_routing_bwd_2d_kernel,
                        (n_ctas,),
                        cache_key,
                        dev_idx,
                        align_or,
                        runtime_args,
                        {
                            "BLOCK_M": _ROUTING_2D_BLOCK_M,
                            "NUM_EXPERTS": num_experts,
                            "TOP_K": ctx.top_k,
                            "K_PAD": k_pad,
                            "E_PAD": e_pad,
                            "EVEN_E": num_experts == e_pad,
                            "USE_SOFTMAX": ctx.use_softmax,
                            "NORM_TOPK_PROB": ctx.norm_topk_prob,
                            "HAS_LOGITS": has_logits,
                            "num_warps": _ROUTING_2D_BLOCK_M,
                        },
                    )
            else:
                cache_key = (
                    _moe_routing_bwd_kernel,
                    dev_idx,
                    grad_w_c.dtype,
                    logits_buf.dtype,
                    grad_logits.dtype,
                    num_experts,
                    ctx.top_k,
                    ctx.use_softmax,
                    ctx.norm_topk_prob,
                    has_logits,
                )
                runtime_args = (
                    grad_w_c,
                    topk_idx,
                    raw_scores,
                    logits_buf,
                    grad_logits,
                    ctx.norm_eps,
                    ctx.routed_scaling_factor,
                )
                if not try_direct_launch(
                    _moe_routing_bwd_kernel, n_tokens, 1, 1, cache_key, dev_idx, align_or, runtime_args
                ):
                    launch_triton_kernel(
                        _moe_routing_bwd_kernel,
                        (n_tokens,),
                        cache_key,
                        dev_idx,
                        align_or,
                        runtime_args,
                        {
                            "NUM_EXPERTS": num_experts,
                            "TOP_K": ctx.top_k,
                            "E_PAD": e_pad,
                            "EVEN_E": num_experts == e_pad,
                            "USE_SOFTMAX": ctx.use_softmax,
                            "NORM_TOPK_PROB": ctx.norm_topk_prob,
                            "HAS_LOGITS": has_logits,
                            "num_warps": _routing_num_warps(e_pad),
                        },
                    )

        return grad_logits, None, None, None, None, None, None


def fused_moe_routing(
    router_logits: torch.Tensor,
    *,
    bias: torch.Tensor | None,
    top_k: int,
    use_softmax: bool,
    norm_topk_prob: bool,
    norm_eps: float,
    routed_scaling_factor: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused CUDA single-group routing: returns ``(topk_indices [N, K] int64, topk_weights [N, K] fp32)``."""
    if not torch.is_grad_enabled() or not router_logits.requires_grad:
        topk_idx, topk_weights, _, _ = _launch_moe_routing_fwd(
            router_logits,
            bias,
            top_k,
            use_softmax,
            norm_topk_prob,
            norm_eps,
            routed_scaling_factor,
            save_for_bwd=False,
        )
        return topk_idx, topk_weights
    return _FusedMoERouting.apply(
        router_logits, bias, top_k, use_softmax, norm_topk_prob, norm_eps, routed_scaling_factor
    )


def warm_moe_routing_kernels(
    num_experts: int,
    top_k: int,
    device: torch.device,
    *,
    use_softmax: bool,
    has_bias: bool,
    bias_dtype: torch.dtype = torch.float32,
    norm_topk_prob: bool,
    norm_eps: float,
    routed_scaling_factor: float,
) -> None:
    """Compile the fused routing forward (no-grad Pass 1 + grad Pass 2) and backward kernels before first dispatch."""
    if device.type != "cuda" or num_experts > MAX_FUSED_ROUTING_EXPERTS or top_k > MAX_FUSED_ROUTING_TOP_K:
        return
    e_pad = max(16, triton.next_power_of_2(num_experts))
    warm_rows = _ROUTING_2D_MIN_TOKENS if e_pad <= _ROUTING_2D_MAX_E_PAD else 1
    logits = torch.zeros((warm_rows, num_experts), dtype=torch.float32, device=device, requires_grad=True)
    bias = torch.zeros((num_experts,), dtype=bias_dtype, device=device) if has_bias else None
    with torch.no_grad():
        fused_moe_routing(
            logits,
            bias=bias,
            top_k=top_k,
            use_softmax=use_softmax,
            norm_topk_prob=norm_topk_prob,
            norm_eps=norm_eps,
            routed_scaling_factor=routed_scaling_factor,
        )
    _, weights = fused_moe_routing(
        logits,
        bias=bias,
        top_k=top_k,
        use_softmax=use_softmax,
        norm_topk_prob=norm_topk_prob,
        norm_eps=norm_eps,
        routed_scaling_factor=routed_scaling_factor,
    )
    torch.autograd.grad(weights.sum(), logits)
