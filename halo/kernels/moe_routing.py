"""Fused Triton MoE routing kernel (sigmoid or full-E softmax, optional selection-only bias, top-k, optional
renormalization and scaling) for single-group ``EPGroupLimitedMoELayerBase`` families."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

MAX_FUSED_ROUTING_EXPERTS = 512
MAX_FUSED_ROUTING_TOP_K = 16


def _routing_tile_config(e_pad: int) -> tuple[int, int]:
    """Return ``(rows_per_cta, num_warps)`` so 1 warp owns an entire row for ``e_pad <= 256`` (zero ``bar.sync``)."""
    if e_pad <= 64:
        return 8, 4
    if e_pad <= 256:
        return 4, 4
    return 2, 4


def _routing_num_warps(e_pad: int) -> int:
    return _routing_tile_config(e_pad)[1]


@triton.jit(do_not_specialize=["n_tokens", "stride_r", "stride_s"])
def _moe_routing_fwd_kernel(
    logits_ptr,
    bias_ptr,
    topk_idx_ptr,
    raw_scores_ptr,
    topk_weights_ptr,
    saved_scores_ptr,
    n_tokens,
    num_experts,
    stride_r,
    stride_s,
    norm_eps,
    routed_scaling_factor,
    ROWS_PER_CTA: tl.constexpr,
    TOP_K: tl.constexpr,
    K_PAD: tl.constexpr,
    E_PAD: tl.constexpr,
    EVEN_E: tl.constexpr,
    USE_SOFTMAX: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    NORM_TOPK_PROB: tl.constexpr,
    SAVE_FOR_BWD: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    rows = pid * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
    row_mask = rows < n_tokens
    cols = tl.arange(0, E_PAD)
    if EVEN_E:
        load_mask = row_mask[:, None]
    else:
        col_mask = cols < num_experts
        load_mask = row_mask[:, None] & col_mask[None, :]
    logits = tl.load(
        logits_ptr + rows[:, None] * stride_r + cols[None, :],
        mask=load_mask,
        other=float("-inf"),
        eviction_policy="evict_first",
    ).to(tl.float32)

    if USE_SOFTMAX:
        max_l = tl.max(logits, axis=1)
        exp_l = tl.exp(logits - max_l[:, None])
        if not EVEN_E:
            exp_l = tl.where(col_mask[None, :], exp_l, 0.0)
        scores = exp_l / tl.sum(exp_l, axis=1)[:, None]
        if SAVE_FOR_BWD:
            tl.store(
                saved_scores_ptr + rows[:, None] * stride_s + cols[None, :],
                scores,
                mask=load_mask,
                eviction_policy="evict_first",
            )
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
    idx_mat = tl.zeros([ROWS_PER_CTA, K_PAD], dtype=tl.int64)
    raw_mat = tl.zeros([ROWS_PER_CTA, K_PAD], dtype=tl.float32)

    for k in tl.static_range(TOP_K):
        best_idx = tl.argmax(sel, axis=1, tie_break_left=True).to(tl.int64)
        is_best = cols[None, :] == best_idx[:, None]
        w_k = tl.sum(tl.where(is_best, scores, 0.0), axis=1)
        idx_mat = tl.where(k_offs[None, :] == k, best_idx[:, None], idx_mat)
        raw_mat = tl.where(k_offs[None, :] == k, w_k[:, None], raw_mat)
        sel = tl.where(is_best, float("-inf"), sel)

    if NORM_TOPK_PROB:
        denom = tl.sum(tl.where(k_mask[None, :], raw_mat, 0.0), axis=1) + norm_eps
        out_w = (raw_mat / denom[:, None]) * routed_scaling_factor
    else:
        out_w = raw_mat * routed_scaling_factor

    rk_mask = row_mask[:, None] & k_mask[None, :]
    tl.store(topk_idx_ptr + rows[:, None] * TOP_K + k_offs[None, :], idx_mat, mask=rk_mask)
    if SAVE_FOR_BWD:
        tl.store(raw_scores_ptr + rows[:, None] * TOP_K + k_offs[None, :], raw_mat, mask=rk_mask)
    tl.store(topk_weights_ptr + rows[:, None] * TOP_K + k_offs[None, :], out_w, mask=rk_mask)


@triton.jit(do_not_specialize=["n_tokens", "stride_s", "stride_g"])
def _moe_routing_bwd_kernel(
    grad_weights_ptr,
    topk_idx_ptr,
    raw_scores_ptr,
    saved_scores_ptr,
    grad_logits_ptr,
    n_tokens,
    num_experts,
    stride_s,
    stride_g,
    norm_eps,
    routed_scaling_factor,
    ROWS_PER_CTA: tl.constexpr,
    TOP_K: tl.constexpr,
    K_PAD: tl.constexpr,
    E_PAD: tl.constexpr,
    EVEN_E: tl.constexpr,
    USE_SOFTMAX: tl.constexpr,
    NORM_TOPK_PROB: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    rows = pid * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
    row_mask = rows < n_tokens
    cols = tl.arange(0, E_PAD)
    if EVEN_E:
        e_mask = row_mask[:, None]
    else:
        col_mask = cols < num_experts
        e_mask = row_mask[:, None] & col_mask[None, :]
    k_offs = tl.arange(0, K_PAD)
    k_mask = k_offs < TOP_K
    rk_mask = row_mask[:, None] & k_mask[None, :]

    grad_w = tl.load(
        grad_weights_ptr + rows[:, None] * TOP_K + k_offs[None, :],
        mask=rk_mask,
        other=0.0,
        eviction_policy="evict_first",
    ).to(tl.float32)
    raw_vec = tl.load(
        raw_scores_ptr + rows[:, None] * TOP_K + k_offs[None, :],
        mask=rk_mask,
        other=0.0,
        eviction_policy="evict_first",
    ).to(tl.float32)

    scaled_gw = grad_w * routed_scaling_factor
    if NORM_TOPK_PROB:
        denom = tl.sum(tl.where(k_mask[None, :], raw_vec, 0.0), axis=1) + norm_eps
        inv_denom = 1.0 / denom
        weighted_dot = tl.sum(tl.where(k_mask[None, :], scaled_gw * raw_vec, 0.0), axis=1)
        d_raw_vec = tl.where(
            k_mask[None, :], (scaled_gw - weighted_dot[:, None] * inv_denom[:, None]) * inv_denom[:, None], 0.0
        )
    else:
        d_raw_vec = tl.where(k_mask[None, :], scaled_gw, 0.0)

    if USE_SOFTMAX:
        # Full-E softmax Jacobian: dL/d_logit_e = p_e * (dL/dp_e - sum_m p_m * dL/dp_m), so non-selected experts
        # receive -p_e * dot while selected experts receive p_e * (d_raw_k - dot).
        scores = tl.load(
            saved_scores_ptr + rows[:, None] * stride_s + cols[None, :],
            mask=e_mask,
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        dot = tl.sum(tl.where(k_mask[None, :], raw_vec * d_raw_vec, 0.0), axis=1)
        d_scores = tl.zeros([ROWS_PER_CTA, E_PAD], dtype=tl.float32)
        for k in tl.static_range(TOP_K):
            idx_k = tl.load(topk_idx_ptr + rows * TOP_K + k, mask=row_mask, other=-1, eviction_policy="evict_first")
            dr_k = tl.sum(tl.where(k_offs[None, :] == k, d_raw_vec, 0.0), axis=1)
            d_scores = tl.where(cols[None, :] == idx_k[:, None], dr_k[:, None], d_scores)
        d_logits = scores * (d_scores - dot[:, None])
    else:
        d_logits = tl.zeros([ROWS_PER_CTA, E_PAD], dtype=tl.float32)
        for k in tl.static_range(TOP_K):
            idx_k = tl.load(topk_idx_ptr + rows * TOP_K + k, mask=row_mask, other=-1, eviction_policy="evict_first")
            r_k = tl.sum(tl.where(k_offs[None, :] == k, raw_vec, 0.0), axis=1)
            dr_k = tl.sum(tl.where(k_offs[None, :] == k, d_raw_vec, 0.0), axis=1)
            d_logits = tl.where(cols[None, :] == idx_k[:, None], (dr_k * r_k * (1.0 - r_k))[:, None], d_logits)

    tl.store(grad_logits_ptr + rows[:, None] * stride_g + cols[None, :], d_logits, mask=e_mask)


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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    logits_c = router_logits.contiguous()
    n_tokens, num_experts = logits_c.shape
    device = logits_c.device

    topk_idx = torch.empty((n_tokens, top_k), dtype=torch.long, device=device)
    topk_weights = torch.empty((n_tokens, top_k), dtype=torch.float32, device=device)
    raw_scores = torch.empty((n_tokens, top_k), dtype=torch.float32, device=device) if save_for_bwd else None
    saved_scores = (
        torch.empty((n_tokens, num_experts), dtype=torch.float32, device=device)
        if (save_for_bwd and use_softmax)
        else None
    )

    if n_tokens > 0:
        e_pad = max(16, triton.next_power_of_2(num_experts))
        k_pad = max(4, triton.next_power_of_2(top_k))
        rows_per_cta, num_warps = _routing_tile_config(e_pad)
        bias_c = bias.contiguous() if bias is not None else logits_c
        raw_buf = raw_scores if raw_scores is not None else topk_weights
        saved_buf = saved_scores if saved_scores is not None else logits_c
        _moe_routing_fwd_kernel[(triton.cdiv(n_tokens, rows_per_cta),)](
            logits_c,
            bias_c,
            topk_idx,
            raw_buf,
            topk_weights,
            saved_buf,
            n_tokens,
            num_experts,
            logits_c.stride(0),
            saved_scores.stride(0) if saved_scores is not None else 0,
            float(norm_eps),
            float(routed_scaling_factor),
            ROWS_PER_CTA=rows_per_cta,
            TOP_K=top_k,
            K_PAD=k_pad,
            E_PAD=e_pad,
            EVEN_E=num_experts == e_pad,
            USE_SOFTMAX=use_softmax,
            HAS_BIAS=bias is not None,
            NORM_TOPK_PROB=norm_topk_prob,
            SAVE_FOR_BWD=save_for_bwd,
            num_warps=num_warps,
        )
    return topk_idx, topk_weights, raw_scores, saved_scores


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
        topk_idx, topk_weights, raw_scores, saved_scores = _launch_moe_routing_fwd(
            router_logits,
            bias,
            top_k,
            use_softmax,
            norm_topk_prob,
            norm_eps,
            routed_scaling_factor,
            save_for_bwd=True,
        )
        ctx.save_for_backward(topk_idx, raw_scores, saved_scores)
        ctx.num_experts = router_logits.shape[1]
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
    def backward(ctx, _idx_grad, grad_weights):
        if grad_weights is None or not ctx.needs_input_grad[0]:
            return None, None, None, None, None, None, None
        topk_idx, raw_scores, saved_scores = ctx.saved_tensors
        grad_w_c = grad_weights.contiguous()
        n_tokens = grad_w_c.shape[0]
        num_experts = ctx.num_experts
        grad_logits = torch.empty((n_tokens, num_experts), dtype=ctx.logits_dtype, device=grad_w_c.device)

        if n_tokens > 0:
            e_pad = max(16, triton.next_power_of_2(num_experts))
            k_pad = max(4, triton.next_power_of_2(ctx.top_k))
            rows_per_cta, num_warps = _routing_tile_config(e_pad)
            saved_buf = saved_scores if ctx.use_softmax else grad_w_c
            _moe_routing_bwd_kernel[(triton.cdiv(n_tokens, rows_per_cta),)](
                grad_w_c,
                topk_idx,
                raw_scores,
                saved_buf,
                grad_logits,
                n_tokens,
                num_experts,
                saved_buf.stride(0) if ctx.use_softmax else 0,
                grad_logits.stride(0),
                ctx.norm_eps,
                ctx.routed_scaling_factor,
                ROWS_PER_CTA=rows_per_cta,
                TOP_K=ctx.top_k,
                K_PAD=k_pad,
                E_PAD=e_pad,
                EVEN_E=num_experts == e_pad,
                USE_SOFTMAX=ctx.use_softmax,
                NORM_TOPK_PROB=ctx.norm_topk_prob,
                num_warps=num_warps,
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
    logits = torch.zeros((1, num_experts), dtype=torch.float32, device=device, requires_grad=True)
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
