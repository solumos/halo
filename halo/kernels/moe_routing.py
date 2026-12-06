"""Fused Triton MoE routing kernels: single-group sigmoid/softmax routing, 1-warp top-k + softmax for GptOss routers,
and 1-pass deterministic Switch-Transformer auxiliary load-balancing loss without ``torch.cat``."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.kernels.triton_launch import launch_triton_kernel, try_direct_launch

MAX_FUSED_ROUTING_EXPERTS = 512
MAX_FUSED_ROUTING_TOP_K = 16
_AUX_LOSS_TARGET_CTAS = 256
_AUX_LOSS_MIN_ROWS_PER_CTA = 32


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
        num_warps = _routing_num_warps(e_pad)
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
        cache_key = (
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
        args = (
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
        if not try_direct_launch(_moe_routing_fwd_kernel, n_tokens, 1, 1, cache_key, dev_idx, align_or, args):
            launch_triton_kernel(
                _moe_routing_fwd_kernel,
                (n_tokens,),
                cache_key,
                dev_idx,
                align_or,
                args,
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
            num_warps = _routing_num_warps(e_pad)
            saved_buf = saved_scores if ctx.has_saved_scores else grad_w_c
            dev_idx = (grad_w_c.device.index or 0) if grad_w_c.device.type == "cuda" else -1
            align_or = (
                grad_w_c.data_ptr()
                | topk_idx.data_ptr()
                | raw_scores.data_ptr()
                | saved_buf.data_ptr()
                | grad_logits.data_ptr()
            ) & 15
            cache_key = (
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
            args = (
                grad_w_c,
                topk_idx,
                raw_scores,
                saved_buf,
                grad_logits,
                num_experts,
                ctx.norm_eps,
                ctx.routed_scaling_factor,
            )
            if not try_direct_launch(_moe_routing_bwd_kernel, n_tokens, 1, 1, cache_key, dev_idx, align_or, args):
                launch_triton_kernel(
                    _moe_routing_bwd_kernel,
                    (n_tokens,),
                    cache_key,
                    dev_idx,
                    align_or,
                    args,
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


@triton.jit
def _topk_softmax_fwd_kernel(
    logits_ptr,
    topk_idx_ptr,
    topk_weights_ptr,
    num_experts,
    TOP_K: tl.constexpr,
    K_PAD: tl.constexpr,
    E_PAD: tl.constexpr,
    EVEN_E: tl.constexpr,
):
    """1-warp fused top-k selection (left tie-break) + softmax over the selected top-k logits."""
    row = tl.program_id(0).to(tl.int64)
    row_stride = E_PAD if EVEN_E else num_experts
    cols = tl.arange(0, E_PAD)
    if EVEN_E:
        logits = tl.load(logits_ptr + row * row_stride + cols, eviction_policy="evict_first").to(tl.float32)
        sel = logits
    else:
        col_mask = cols < num_experts
        logits = tl.load(
            logits_ptr + row * row_stride + cols,
            mask=col_mask,
            other=float("-inf"),
            eviction_policy="evict_first",
        ).to(tl.float32)
        sel = tl.where(col_mask, logits, float("-inf"))

    k_offs = tl.arange(0, K_PAD)
    k_mask = k_offs < TOP_K
    idx_vec = tl.zeros([K_PAD], dtype=tl.int64)
    val_vec = tl.full([K_PAD], float("-inf"), dtype=tl.float32)

    for k in tl.static_range(TOP_K):
        best_idx = tl.argmax(sel, axis=0, tie_break_left=True).to(tl.int64)
        is_best = cols == best_idx
        val_k = tl.sum(tl.where(is_best, logits, 0.0), axis=0)
        idx_vec = tl.where(k_offs == k, best_idx, idx_vec)
        val_vec = tl.where(k_offs == k, val_k, val_vec)
        sel = tl.where(is_best, float("-inf"), sel)

    max_v = tl.max(tl.where(k_mask, val_vec, float("-inf")), axis=0)
    exp_v = tl.where(k_mask, tl.exp(val_vec - max_v), 0.0)
    out_w = exp_v / tl.sum(exp_v, axis=0)

    base_k = row * TOP_K + k_offs
    tl.store(topk_idx_ptr + base_k, idx_vec, mask=k_mask)
    tl.store(topk_weights_ptr + base_k, out_w.to(topk_weights_ptr.dtype.element_ty), mask=k_mask)


@triton.jit
def _topk_softmax_bwd_kernel(
    grad_weights_ptr,
    topk_idx_ptr,
    topk_weights_ptr,
    grad_logits_ptr,
    num_experts,
    TOP_K: tl.constexpr,
    E_PAD: tl.constexpr,
    EVEN_E: tl.constexpr,
):
    """1-warp coalesced backward for ``softmax(topk(logits))``."""
    row = tl.program_id(0).to(tl.int64)
    row_stride = E_PAD if EVEN_E else num_experts
    cols = tl.arange(0, E_PAD)
    if not EVEN_E:
        col_mask = cols < num_experts

    base_k = row * TOP_K
    dot = 0.0
    for k in tl.static_range(TOP_K):
        gw_k = tl.load(grad_weights_ptr + base_k + k).to(tl.float32)
        p_k = tl.load(topk_weights_ptr + base_k + k).to(tl.float32)
        dot += gw_k * p_k

    d_logits = tl.zeros([E_PAD], dtype=tl.float32)
    for k in tl.static_range(TOP_K):
        idx_k = tl.load(topk_idx_ptr + base_k + k)
        gw_k = tl.load(grad_weights_ptr + base_k + k).to(tl.float32)
        p_k = tl.load(topk_weights_ptr + base_k + k).to(tl.float32)
        d_logits = tl.where(cols == idx_k, p_k * (gw_k - dot), d_logits)

    out = d_logits.to(grad_logits_ptr.dtype.element_ty)
    if EVEN_E:
        tl.store(grad_logits_ptr + row * row_stride + cols, out)
    else:
        tl.store(grad_logits_ptr + row * row_stride + cols, out, mask=col_mask)


def _launch_topk_softmax_fwd(
    router_logits: torch.Tensor, top_k: int, out_dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    logits_c = router_logits if router_logits.is_contiguous() else router_logits.contiguous()
    n_tokens, num_experts = logits_c.shape
    device = logits_c.device
    topk_idx = torch.empty((n_tokens, top_k), dtype=torch.int64, device=device)
    topk_weights = torch.empty((n_tokens, top_k), dtype=out_dtype, device=device)
    if n_tokens > 0:
        e_pad = max(16, triton.next_power_of_2(num_experts))
        k_pad = max(4, triton.next_power_of_2(top_k))
        num_warps = _routing_num_warps(e_pad)
        dev_idx = (device.index or 0) if device.type == "cuda" else -1
        align_or = (logits_c.data_ptr() | topk_idx.data_ptr() | topk_weights.data_ptr()) & 15
        cache_key = (_topk_softmax_fwd_kernel, dev_idx, logits_c.dtype, out_dtype, num_experts, top_k)
        args = (logits_c, topk_idx, topk_weights, num_experts)
        if not try_direct_launch(_topk_softmax_fwd_kernel, n_tokens, 1, 1, cache_key, dev_idx, align_or, args):
            launch_triton_kernel(
                _topk_softmax_fwd_kernel,
                (n_tokens,),
                cache_key,
                dev_idx,
                align_or,
                args,
                {
                    "TOP_K": top_k,
                    "K_PAD": k_pad,
                    "E_PAD": e_pad,
                    "EVEN_E": num_experts == e_pad,
                    "num_warps": num_warps,
                },
            )
    return topk_idx, topk_weights


class _FusedTopKSoftmax(torch.autograd.Function):
    """Fused ``softmax(topk(router_logits, top_k))`` saving only ``(topk_idx, topk_weights)``."""

    @staticmethod
    def forward(ctx, router_logits: torch.Tensor, top_k: int, out_dtype: torch.dtype):
        topk_idx, topk_weights = _launch_topk_softmax_fwd(router_logits, top_k, out_dtype)
        ctx.save_for_backward(topk_idx, topk_weights)
        ctx.num_experts = router_logits.shape[1]
        ctx.top_k = top_k
        ctx.logits_dtype = router_logits.dtype
        ctx.mark_non_differentiable(topk_idx)
        ctx.set_materialize_grads(False)
        return topk_idx, topk_weights

    @staticmethod
    def backward(ctx, _idx_grad, grad_weights):
        if grad_weights is None or not ctx.needs_input_grad[0]:
            return None, None, None
        topk_idx, topk_weights = ctx.saved_tensors
        grad_w_c = grad_weights if grad_weights.is_contiguous() else grad_weights.contiguous()
        n_tokens = grad_w_c.shape[0]
        num_experts = ctx.num_experts
        grad_logits = torch.empty((n_tokens, num_experts), dtype=ctx.logits_dtype, device=grad_w_c.device)
        if n_tokens > 0:
            e_pad = max(16, triton.next_power_of_2(num_experts))
            num_warps = _routing_num_warps(e_pad)
            dev_idx = (grad_w_c.device.index or 0) if grad_w_c.device.type == "cuda" else -1
            align_or = (
                grad_w_c.data_ptr() | topk_idx.data_ptr() | topk_weights.data_ptr() | grad_logits.data_ptr()
            ) & 15
            cache_key = (
                _topk_softmax_bwd_kernel,
                dev_idx,
                grad_w_c.dtype,
                topk_weights.dtype,
                grad_logits.dtype,
                num_experts,
                ctx.top_k,
            )
            args = (grad_w_c, topk_idx, topk_weights, grad_logits, num_experts)
            if not try_direct_launch(_topk_softmax_bwd_kernel, n_tokens, 1, 1, cache_key, dev_idx, align_or, args):
                launch_triton_kernel(
                    _topk_softmax_bwd_kernel,
                    (n_tokens,),
                    cache_key,
                    dev_idx,
                    align_or,
                    args,
                    {
                        "TOP_K": ctx.top_k,
                        "E_PAD": e_pad,
                        "EVEN_E": num_experts == e_pad,
                        "num_warps": num_warps,
                    },
                )
        return grad_logits, None, None


def supports_fused_topk_softmax(router_logits: torch.Tensor, top_k: int) -> bool:
    """Plain 2-D CUDA router logits within the 1-warp kernel bounds."""
    return (
        router_logits.is_cuda
        and type(router_logits) is torch.Tensor
        and router_logits.ndim == 2
        and router_logits.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and 0 < router_logits.shape[1] <= MAX_FUSED_ROUTING_EXPERTS
        and 0 < top_k <= min(router_logits.shape[1], MAX_FUSED_ROUTING_TOP_K)
    )


def fused_topk_softmax(
    router_logits: torch.Tensor, top_k: int, *, out_dtype: torch.dtype | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused ``(topk_indices [N, K] int64, softmax(topk_values) [N, K])`` matching ``torch.topk`` + ``F.softmax``."""
    target_dtype = router_logits.dtype if out_dtype is None else out_dtype
    if not torch.is_grad_enabled() or not router_logits.requires_grad:
        return _launch_topk_softmax_fwd(router_logits, top_k, target_dtype)
    return _FusedTopKSoftmax.apply(router_logits, top_k, target_dtype)


@triton.jit(do_not_specialize=["n_tokens", "rows_per_cta", "n_ctas_per_layer"])
def _aux_loss_fwd_kernel(
    base_ptr,
    layer_offs_ptr,
    mask_ptr,
    partials_ptr,
    mask_partials_ptr,
    n_tokens,
    rows_per_cta,
    n_ctas_per_layer,
    num_experts,
    TOP_K: tl.constexpr,
    E_PAD: tl.constexpr,
    EVEN_E: tl.constexpr,
    HAS_MASK: tl.constexpr,
    IS_FLOAT_MASK: tl.constexpr,
):
    """1-pass deterministic multi-layer Switch-Transformer aux-loss reduction across ``(n_ctas_per_layer, L)``."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_l = tl.program_id(1).to(tl.int64)
    layer_off = tl.load(layer_offs_ptr + pid_l)
    row_stride = E_PAD if EVEN_E else num_experts
    cols = tl.arange(0, E_PAD)
    if not EVEN_E:
        col_mask = cols < num_experts

    start_row = pid_m * rows_per_cta
    end_row = tl.minimum(start_row + rows_per_cta, n_tokens)
    cnt_acc = tl.zeros([E_PAD], dtype=tl.float32)
    prob_acc = tl.zeros([E_PAD], dtype=tl.float32)
    mask_sum = 0.0

    for row in range(start_row, end_row):
        m = 1.0
        active = True
        if HAS_MASK:
            m_raw = tl.load(mask_ptr + row)
            m = m_raw.to(tl.float32) if IS_FLOAT_MASK else tl.where(m_raw != 0, 1.0, 0.0)
            active = m != 0.0
            mask_sum += m
        if active:
            row_ptr = base_ptr + layer_off + row * row_stride + cols
            if EVEN_E:
                z = tl.load(row_ptr, eviction_policy="evict_first").to(tl.float32)
            else:
                z = tl.load(row_ptr, mask=col_mask, other=float("-inf"), eviction_policy="evict_first").to(tl.float32)
            max_z = tl.max(z, axis=0)
            exp_z = tl.exp(z - max_z)
            if not EVEN_E:
                exp_z = tl.where(col_mask, exp_z, 0.0)
            p = exp_z / tl.sum(exp_z, axis=0)
            prob_acc += p * m if HAS_MASK else p
            sel = p if EVEN_E else tl.where(col_mask, p, float("-inf"))
            for _ in tl.static_range(TOP_K):
                best_idx = tl.argmax(sel, axis=0, tie_break_left=True)
                is_best = cols == best_idx
                cnt_acc += tl.where(is_best, m if HAS_MASK else 1.0, 0.0)
                sel = tl.where(is_best, float("-inf"), sel)

    cta_id = pid_l * n_ctas_per_layer + pid_m
    out_base = partials_ptr + cta_id * (2 * row_stride)
    if EVEN_E:
        tl.store(out_base + cols, cnt_acc)
        tl.store(out_base + row_stride + cols, prob_acc)
    else:
        tl.store(out_base + cols, cnt_acc, mask=col_mask)
        tl.store(out_base + row_stride + cols, prob_acc, mask=col_mask)
    if HAS_MASK and pid_l == 0:
        tl.store(mask_partials_ptr + pid_m, mask_sum)


@triton.jit(do_not_specialize=["n_tokens", "rows_per_cta"])
def _aux_loss_bwd_kernel(
    base_ptr,
    layer_offs_ptr,
    mask_ptr,
    c_vec_ptr,
    grad_all_ptr,
    n_tokens,
    rows_per_cta,
    num_experts,
    E_PAD: tl.constexpr,
    EVEN_E: tl.constexpr,
    HAS_MASK: tl.constexpr,
    IS_FLOAT_MASK: tl.constexpr,
):
    """1-pass multi-layer aux-loss backward recomputing ``softmax(z)`` in registers and writing ``[L, T, E]``."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_l = tl.program_id(1).to(tl.int64)
    layer_off = tl.load(layer_offs_ptr + pid_l)
    row_stride = E_PAD if EVEN_E else num_experts
    cols = tl.arange(0, E_PAD)
    if EVEN_E:
        c_vec = tl.load(c_vec_ptr + cols)
    else:
        col_mask = cols < num_experts
        c_vec = tl.load(c_vec_ptr + cols, mask=col_mask, other=0.0)

    start_row = pid_m * rows_per_cta
    end_row = tl.minimum(start_row + rows_per_cta, n_tokens)
    out_dtype = grad_all_ptr.dtype.element_ty
    grad_layer_base = grad_all_ptr + (pid_l * n_tokens) * row_stride

    for row in range(start_row, end_row):
        m = 1.0
        active = True
        if HAS_MASK:
            m_raw = tl.load(mask_ptr + row)
            m = m_raw.to(tl.float32) if IS_FLOAT_MASK else tl.where(m_raw != 0, 1.0, 0.0)
            active = m != 0.0
        out_row_ptr = grad_layer_base + row * row_stride + cols
        if not active:
            zeros = tl.zeros([E_PAD], dtype=out_dtype)
            if EVEN_E:
                tl.store(out_row_ptr, zeros)
            else:
                tl.store(out_row_ptr, zeros, mask=col_mask)
        else:
            in_row_ptr = base_ptr + layer_off + row * row_stride + cols
            if EVEN_E:
                z = tl.load(in_row_ptr, eviction_policy="evict_first").to(tl.float32)
            else:
                z = tl.load(in_row_ptr, mask=col_mask, other=float("-inf"), eviction_policy="evict_first").to(
                    tl.float32
                )
            max_z = tl.max(z, axis=0)
            exp_z = tl.exp(z - max_z)
            if not EVEN_E:
                exp_z = tl.where(col_mask, exp_z, 0.0)
            p = exp_z / tl.sum(exp_z, axis=0)
            dot = tl.sum(p * c_vec, axis=0)
            dz = p * (c_vec - dot)
            if HAS_MASK:
                dz = dz * m
            if EVEN_E:
                tl.store(out_row_ptr, dz.to(out_dtype))
            else:
                tl.store(out_row_ptr, dz.to(out_dtype), mask=col_mask)


def _aux_loss_grid(n_tokens: int, num_layers: int) -> tuple[int, int]:
    target_per_layer = max(1, triton.cdiv(_AUX_LOSS_TARGET_CTAS, max(1, num_layers)))
    rows_per_cta = max(_AUX_LOSS_MIN_ROWS_PER_CTA, triton.cdiv(n_tokens, target_per_layer))
    return rows_per_cta, triton.cdiv(n_tokens, rows_per_cta)


class _FusedLoadBalancingLoss(torch.autograd.Function):
    """1-pass Switch-Transformer aux loss across ``L`` layers without ``torch.cat`` or saved ``routing_weights``."""

    @staticmethod
    def forward(ctx, top_k: int, attention_mask: torch.Tensor | None, *gate_logits: torch.Tensor) -> torch.Tensor:
        contig = tuple(t if t.is_contiguous() else t.contiguous() for t in gate_logits)
        num_layers = len(contig)
        base = min(contig, key=lambda t: t.data_ptr())
        n_tokens, num_experts = base.shape
        device = base.device
        elem_size = base.element_size()
        base_addr = base.data_ptr()
        layer_offs = torch.tensor(
            [(t.data_ptr() - base_addr) // elem_size for t in contig], dtype=torch.int64, device=device
        )

        has_mask = attention_mask is not None
        mask_c = attention_mask.reshape(-1).contiguous() if has_mask else base
        is_float_mask = bool(has_mask and mask_c.is_floating_point())

        rows_per_cta, n_ctas_per_layer = _aux_loss_grid(n_tokens, num_layers)
        total_ctas = n_ctas_per_layer * num_layers
        partials = torch.empty((total_ctas, 2, num_experts), dtype=torch.float32, device=device)
        mask_partials = torch.empty((n_ctas_per_layer,), dtype=torch.float32, device=device) if has_mask else partials

        e_pad = max(16, triton.next_power_of_2(num_experts))
        num_warps = _routing_num_warps(e_pad)
        dev_idx = (device.index or 0) if device.type == "cuda" else -1
        align_or = (
            base_addr | layer_offs.data_ptr() | mask_c.data_ptr() | partials.data_ptr() | mask_partials.data_ptr()
        ) & 15
        for t in contig[1:]:
            align_or |= t.data_ptr() & 15
        cache_key = (
            _aux_loss_fwd_kernel,
            dev_idx,
            base.dtype,
            mask_c.dtype if has_mask else None,
            num_experts,
            top_k,
            has_mask,
            is_float_mask,
        )
        args = (
            base,
            layer_offs,
            mask_c,
            partials,
            mask_partials,
            n_tokens,
            rows_per_cta,
            n_ctas_per_layer,
            num_experts,
        )
        if not try_direct_launch(
            _aux_loss_fwd_kernel, n_ctas_per_layer, num_layers, 1, cache_key, dev_idx, align_or, args
        ):
            launch_triton_kernel(
                _aux_loss_fwd_kernel,
                (n_ctas_per_layer, num_layers),
                cache_key,
                dev_idx,
                align_or,
                args,
                {
                    "TOP_K": top_k,
                    "E_PAD": e_pad,
                    "EVEN_E": num_experts == e_pad,
                    "HAS_MASK": has_mask,
                    "IS_FLOAT_MASK": is_float_mask,
                    "num_warps": num_warps,
                },
            )

        reduced = partials.sum(dim=0)
        tokens_per_expert_sum = reduced[0]
        router_prob_sum = reduced[1]
        total_rows: float | torch.Tensor = (
            mask_partials.sum() * float(num_layers) if has_mask else float(num_layers * n_tokens)
        )
        tokens_per_expert = tokens_per_expert_sum / total_rows
        router_prob_per_expert = router_prob_sum / total_rows
        loss = torch.sum(tokens_per_expert * router_prob_per_expert) * float(num_experts)

        c_base = (tokens_per_expert / total_rows) * float(num_experts)
        ctx.save_for_backward(c_base, layer_offs, mask_c if has_mask else None, base, *contig)
        ctx.num_layers = num_layers
        ctx.n_tokens = n_tokens
        ctx.num_experts = num_experts
        ctx.has_mask = has_mask
        ctx.is_float_mask = is_float_mask
        return loss

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        needs = ctx.needs_input_grad[2:]
        if not any(needs):
            return (None, None) + (None,) * ctx.num_layers
        c_base, layer_offs, mask_saved, base, *contig = ctx.saved_tensors
        device = base.device
        num_layers = ctx.num_layers
        n_tokens = ctx.n_tokens
        num_experts = ctx.num_experts
        has_mask = ctx.has_mask
        mask_c = mask_saved if has_mask else base
        c_vec = c_base * grad_output.to(dtype=torch.float32)

        grad_all = torch.empty((num_layers, n_tokens, num_experts), dtype=base.dtype, device=device)
        rows_per_cta, n_ctas_per_layer = _aux_loss_grid(n_tokens, num_layers)
        e_pad = max(16, triton.next_power_of_2(num_experts))
        num_warps = _routing_num_warps(e_pad)
        dev_idx = (device.index or 0) if device.type == "cuda" else -1
        align_or = (
            base.data_ptr() | layer_offs.data_ptr() | mask_c.data_ptr() | c_vec.data_ptr() | grad_all.data_ptr()
        ) & 15
        for t in contig[1:]:
            align_or |= t.data_ptr() & 15
        cache_key = (
            _aux_loss_bwd_kernel,
            dev_idx,
            base.dtype,
            mask_c.dtype if has_mask else None,
            num_experts,
            has_mask,
            ctx.is_float_mask,
        )
        args = (base, layer_offs, mask_c, c_vec, grad_all, n_tokens, rows_per_cta, num_experts)
        if not try_direct_launch(
            _aux_loss_bwd_kernel, n_ctas_per_layer, num_layers, 1, cache_key, dev_idx, align_or, args
        ):
            launch_triton_kernel(
                _aux_loss_bwd_kernel,
                (n_ctas_per_layer, num_layers),
                cache_key,
                dev_idx,
                align_or,
                args,
                {
                    "E_PAD": e_pad,
                    "EVEN_E": num_experts == e_pad,
                    "HAS_MASK": has_mask,
                    "IS_FLOAT_MASK": ctx.is_float_mask,
                    "num_warps": num_warps,
                },
            )

        grads = tuple(g if need else None for g, need in zip(grad_all.unbind(0), needs, strict=True))
        return (None, None, *grads)


def supports_fused_load_balancing_loss(
    gate_logits: tuple[torch.Tensor, ...],
    num_experts: int,
    top_k: int,
    attention_mask: torch.Tensor | None = None,
) -> bool:
    """True when every layer's ``gate_logits`` shares device, dtype, and ``[T, E]`` shape on plain CUDA tensors."""
    if not gate_logits or num_experts <= 0 or num_experts > MAX_FUSED_ROUTING_EXPERTS:
        return False
    if top_k <= 0 or top_k > min(num_experts, MAX_FUSED_ROUTING_TOP_K):
        return False
    first = gate_logits[0]
    if (
        not torch.is_tensor(first)
        or not first.is_cuda
        or type(first) is not torch.Tensor
        or first.ndim != 2
        or first.shape[0] == 0
        or first.shape[1] != num_experts
        or first.dtype not in (torch.bfloat16, torch.float16, torch.float32)
    ):
        return False
    base_addr = first.data_ptr()
    elem_size = first.element_size()
    for t in gate_logits[1:]:
        if (
            not torch.is_tensor(t)
            or type(t) is not torch.Tensor
            or t.device != first.device
            or t.dtype != first.dtype
            or t.shape != first.shape
            or (t.data_ptr() - base_addr) % elem_size != 0
        ):
            return False
    return attention_mask is None or (torch.is_tensor(attention_mask) and attention_mask.numel() == first.shape[0])


def fused_load_balancing_loss(
    gate_logits: tuple[torch.Tensor, ...],
    top_k: int,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """1-pass fused Switch-Transformer aux loss over ``L`` equal-shape ``[T, E]`` CUDA gate-logit tensors."""
    device = gate_logits[0].device
    mask_dev = None if attention_mask is None else attention_mask.reshape(-1).to(device=device)
    return _FusedLoadBalancingLoss.apply(top_k, mask_dev, *gate_logits)
