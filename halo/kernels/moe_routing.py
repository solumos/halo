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


def _routing_num_warps(e_pad: int, *, use_softmax: bool = True) -> int:
    """1 warp for ``e_pad <= 128`` and sigmoid ``e_pad <= 512`` (zero ``bar.sync``, zero shared memory, full 128-bit
    ``.v4.b32`` vectorization), 2 warps for softmax ``<= 512``."""
    if e_pad <= 128 or (e_pad <= 512 and not use_softmax):
        return 1
    if e_pad <= 512:
        return 2
    return 4


@triton.jit
def _moe_routing_fwd_kernel(
    logits_ptr,
    bias_ptr,
    topk_idx_ptr,
    raw_scores_ptr,
    topk_weights_ptr,
    saved_scores_ptr,
    num_experts,
    norm_eps,
    routed_scaling_factor,
    TOP_K: tl.constexpr,
    K_PAD: tl.constexpr,
    E_PAD: tl.constexpr,
    EVEN_E: tl.constexpr,
    USE_SOFTMAX: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    NORM_TOPK_PROB: tl.constexpr,
    SAVE_FOR_BWD: tl.constexpr,
    SAVE_SCORES: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    row_stride = E_PAD if EVEN_E else num_experts
    cols = tl.arange(0, E_PAD)
    if EVEN_E:
        logits = tl.load(logits_ptr + row * row_stride + cols, eviction_policy="evict_first").to(tl.float32)
    else:
        col_mask = cols < num_experts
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
        if SAVE_SCORES:
            if EVEN_E:
                tl.store(saved_scores_ptr + row * row_stride + cols, scores, eviction_policy="evict_first")
            else:
                tl.store(
                    saved_scores_ptr + row * row_stride + cols,
                    scores,
                    mask=col_mask,
                    eviction_policy="evict_first",
                )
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
        if USE_SOFTMAX:
            w_k = tl.sum(tl.where(is_best, scores, 0.0), axis=0)
        else:
            # Masked read-only scalar load avoids cross-warp reduction per slot and stays in-bounds on NaN rows.
            w_k = tl.sigmoid(
                tl.load(logits_ptr + row * row_stride + best_idx, mask=best_idx < num_experts, other=float("-inf")).to(
                    tl.float32
                )
            )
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
    saved_scores_ptr,
    grad_logits_ptr,
    num_experts,
    norm_eps,
    routed_scaling_factor,
    TOP_K: tl.constexpr,
    E_PAD: tl.constexpr,
    EVEN_E: tl.constexpr,
    USE_SOFTMAX: tl.constexpr,
    HAS_SAVED_SCORES: tl.constexpr,
    NORM_TOPK_PROB: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    row_stride = E_PAD if EVEN_E else num_experts
    cols = tl.arange(0, E_PAD)
    if not EVEN_E:
        col_mask = cols < num_experts

    base_k = row * TOP_K
    denom = norm_eps
    weighted_dot = 0.0
    if NORM_TOPK_PROB:
        for k in tl.static_range(TOP_K):
            gw_k = tl.load(grad_weights_ptr + base_k + k).to(tl.float32) * routed_scaling_factor
            r_k = tl.load(raw_scores_ptr + base_k + k).to(tl.float32)
            denom += r_k
            weighted_dot += gw_k * r_k
    inv_denom = 1.0 / denom if NORM_TOPK_PROB else 1.0
    dot_term = weighted_dot * inv_denom if NORM_TOPK_PROB else 0.0

    if USE_SOFTMAX:
        if HAS_SAVED_SCORES:
            # Full-E softmax Jacobian: dL/d_logit_e = p_e * (dL/dp_e - sum_m p_m * dL/dp_m).
            if EVEN_E:
                scores = tl.load(saved_scores_ptr + row * row_stride + cols, eviction_policy="evict_first").to(
                    tl.float32
                )
            else:
                scores = tl.load(
                    saved_scores_ptr + row * row_stride + cols,
                    mask=col_mask,
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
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
            # Degree-0 homogeneous top-k normalized softmax (eps == 0 or no-bias eps <= 1e-12): dot == 0 identically.
            d_logits = tl.zeros([E_PAD], dtype=tl.float32)
            for k in tl.static_range(TOP_K):
                idx_k = tl.load(topk_idx_ptr + base_k + k)
                gw_k = tl.load(grad_weights_ptr + base_k + k).to(tl.float32) * routed_scaling_factor
                r_k = tl.load(raw_scores_ptr + base_k + k).to(tl.float32)
                dr_k = (gw_k - dot_term) * inv_denom
                d_logits = tl.where(cols == idx_k, r_k * dr_k, d_logits)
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


def _needs_saved_softmax_scores(use_softmax: bool, has_bias: bool, norm_topk_prob: bool, norm_eps: float) -> bool:
    """True when full-E softmax backward needs ``saved_scores`` (skip when ``dot == 0`` identically in fp32)."""
    return use_softmax and not (norm_topk_prob and (norm_eps == 0.0 or (not has_bias and norm_eps <= 1e-12)))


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
    has_bias = bias is not None
    save_scores = save_for_bwd and _needs_saved_softmax_scores(use_softmax, has_bias, norm_topk_prob, norm_eps)

    topk_idx = torch.empty((n_tokens, top_k), dtype=torch.long, device=device)
    topk_weights = torch.empty((n_tokens, top_k), dtype=torch.float32, device=device)
    raw_scores = torch.empty((n_tokens, top_k), dtype=torch.float32, device=device) if save_for_bwd else None
    saved_scores = torch.empty((n_tokens, num_experts), dtype=torch.float32, device=device) if save_scores else None

    if n_tokens > 0:
        e_pad = max(16, triton.next_power_of_2(num_experts))
        k_pad = max(4, triton.next_power_of_2(top_k))
        num_warps = _routing_num_warps(e_pad, use_softmax=use_softmax)
        bias_c = bias.contiguous() if has_bias else logits_c
        raw_buf = raw_scores if raw_scores is not None else topk_weights
        saved_buf = saved_scores if saved_scores is not None else logits_c
        dev_idx = (device.index or 0) if device.type == "cuda" else -1
        align_or = (
            logits_c.data_ptr()
            | bias_c.data_ptr()
            | topk_idx.data_ptr()
            | raw_buf.data_ptr()
            | topk_weights.data_ptr()
            | saved_buf.data_ptr()
        ) & 15
        fwd_key = (
            _moe_routing_fwd_kernel,
            dev_idx,
            logits_c.dtype,
            bias_c.dtype,
            saved_buf.dtype,
            num_experts,
            top_k,
            use_softmax,
            has_bias,
            norm_topk_prob,
            save_for_bwd,
            save_scores,
        )
        fwd_args = (
            logits_c,
            bias_c,
            topk_idx,
            raw_buf,
            topk_weights,
            saved_buf,
            num_experts,
            float(norm_eps),
            float(routed_scaling_factor),
        )
        if not try_direct_launch(_moe_routing_fwd_kernel, n_tokens, 1, 1, fwd_key, dev_idx, align_or, fwd_args):
            launch_triton_kernel(
                _moe_routing_fwd_kernel,
                (n_tokens,),
                fwd_key,
                dev_idx,
                align_or,
                fwd_args,
                {
                    "TOP_K": top_k,
                    "K_PAD": k_pad,
                    "E_PAD": e_pad,
                    "EVEN_E": num_experts == e_pad,
                    "USE_SOFTMAX": use_softmax,
                    "HAS_BIAS": has_bias,
                    "NORM_TOPK_PROB": norm_topk_prob,
                    "SAVE_FOR_BWD": save_for_bwd,
                    "SAVE_SCORES": save_scores,
                    "num_warps": num_warps,
                },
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
        ctx.has_saved_scores = saved_scores is not None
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
        topk_idx, raw_scores, saved_scores = ctx.saved_tensors
        grad_w_c = grad_weights if grad_weights.is_contiguous() else grad_weights.contiguous()
        n_tokens = grad_w_c.shape[0]
        num_experts = ctx.num_experts
        grad_logits = torch.empty((n_tokens, num_experts), dtype=ctx.logits_dtype, device=grad_w_c.device)

        if n_tokens > 0:
            e_pad = max(16, triton.next_power_of_2(num_experts))
            num_warps = _routing_num_warps(e_pad, use_softmax=ctx.use_softmax)
            saved_buf = saved_scores if ctx.has_saved_scores else grad_w_c
            dev_idx = (grad_w_c.device.index or 0) if grad_w_c.device.type == "cuda" else -1
            align_or = (
                grad_w_c.data_ptr()
                | topk_idx.data_ptr()
                | raw_scores.data_ptr()
                | saved_buf.data_ptr()
                | grad_logits.data_ptr()
            ) & 15
            bwd_key = (
                _moe_routing_bwd_kernel,
                dev_idx,
                grad_w_c.dtype,
                saved_buf.dtype,
                grad_logits.dtype,
                num_experts,
                ctx.top_k,
                ctx.use_softmax,
                ctx.has_saved_scores,
                ctx.norm_topk_prob,
            )
            bwd_args = (
                grad_w_c,
                topk_idx,
                raw_scores,
                saved_buf,
                grad_logits,
                num_experts,
                ctx.norm_eps,
                ctx.routed_scaling_factor,
            )
            if not try_direct_launch(_moe_routing_bwd_kernel, n_tokens, 1, 1, bwd_key, dev_idx, align_or, bwd_args):
                launch_triton_kernel(
                    _moe_routing_bwd_kernel,
                    (n_tokens,),
                    bwd_key,
                    dev_idx,
                    align_or,
                    bwd_args,
                    {
                        "TOP_K": ctx.top_k,
                        "E_PAD": e_pad,
                        "EVEN_E": num_experts == e_pad,
                        "USE_SOFTMAX": ctx.use_softmax,
                        "HAS_SAVED_SCORES": ctx.has_saved_scores,
                        "NORM_TOPK_PROB": ctx.norm_topk_prob,
                        "num_warps": num_warps,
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
