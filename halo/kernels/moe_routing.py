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
# Optional override for A/B benchmarks (None = auto: 8 rows/CTA at >=16k, 4 at >=4k, 1 below 4k).
_routing_rows_per_cta_override: int | None = None


def _routing_rows_per_cta(n_tokens: int, *, backward: bool = False) -> int:
    if _routing_rows_per_cta_override is not None:
        return max(1, _routing_rows_per_cta_override)
    if backward and n_tokens >= 16384:
        return 8
    if n_tokens >= 4096:
        return 4
    return 1


def _routing_num_warps(e_pad: int) -> int:
    """1 warp for ``e_pad <= 128`` (zero ``bar.sync``, zero shared memory, full 128-bit ``.v4.b32`` vectorization)."""
    if e_pad <= 128:
        return 1
    if e_pad <= 256:
        return 2
    return 4


@triton.jit(do_not_specialize=["n_tokens", "rows_per_cta"])
def _moe_routing_fwd_kernel(
    logits_ptr,
    bias_ptr,
    topk_idx_ptr,
    raw_scores_ptr,
    topk_weights_ptr,
    n_tokens,
    rows_per_cta,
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
    pid = tl.program_id(0).to(tl.int64)
    row_stride: tl.constexpr = E_PAD if EVEN_E else NUM_EXPERTS
    cols = tl.arange(0, E_PAD)
    if not EVEN_E:
        col_mask = cols < NUM_EXPERTS
    if HAS_BIAS:
        if EVEN_E:
            bias = tl.load(bias_ptr + cols).to(tl.float32)
        else:
            bias = tl.load(bias_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
    k_offs = tl.arange(0, K_PAD)
    k_mask = k_offs < TOP_K

    start_row = pid * rows_per_cta
    end_row = tl.minimum(start_row + rows_per_cta, n_tokens)
    for row in range(start_row, end_row):
        if EVEN_E:
            logits = tl.load(logits_ptr + row * row_stride + cols, eviction_policy="evict_first").to(tl.float32)
        else:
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
            sel = (scores + bias) if EVEN_E else tl.where(col_mask, scores + bias, float("-inf"))
        else:
            sel = scores if EVEN_E else tl.where(col_mask, scores, float("-inf"))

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


@triton.jit(do_not_specialize=["n_tokens", "rows_per_cta"])
def _moe_routing_bwd_kernel(
    grad_weights_ptr,
    topk_idx_ptr,
    raw_scores_ptr,
    logits_ptr,
    grad_logits_ptr,
    n_tokens,
    rows_per_cta,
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
    pid = tl.program_id(0).to(tl.int64)
    row_stride: tl.constexpr = E_PAD if EVEN_E else NUM_EXPERTS
    cols = tl.arange(0, E_PAD)
    if not EVEN_E:
        col_mask = cols < NUM_EXPERTS

    start_row = pid * rows_per_cta
    end_row = tl.minimum(start_row + rows_per_cta, n_tokens)
    for row in range(start_row, end_row):
        base_k = row * TOP_K
        sum_r = 0.0
        weighted_dot = 0.0
        if NORM_TOPK_PROB:
            for k in tl.static_range(TOP_K):
                gw_k = (
                    tl.load(grad_weights_ptr + base_k + k, eviction_policy="evict_first").to(tl.float32)
                    * routed_scaling_factor
                )
                r_k = tl.load(raw_scores_ptr + base_k + k, eviction_policy="evict_first").to(tl.float32)
                sum_r += r_k
                weighted_dot += gw_k * r_k
        denom = sum_r + norm_eps
        inv_denom = 1.0 / denom if NORM_TOPK_PROB else 1.0
        dot_term = weighted_dot * inv_denom if NORM_TOPK_PROB else 0.0

        if USE_SOFTMAX:
            # Under normalized top-k softmax, dot = sum_k r_k * d_raw_k = dot_term * (denom - sum_r) / denom.
            # Whenever HAS_LOGITS is False (norm_eps == 0.0) or denom == sum_r in fp32 (all finite rows with
            # sum_r >= ~1.7e-13 at eps=1e-20), dot == 0 identically and we never read logits_ptr (including NaN rows).
            if NORM_TOPK_PROB and ((not HAS_LOGITS) or (denom == sum_r)):
                d_logits = tl.zeros([E_PAD], dtype=tl.float32)
                for k in tl.static_range(TOP_K):
                    idx_k = tl.load(topk_idx_ptr + base_k + k, eviction_policy="evict_first")
                    gw_k = (
                        tl.load(grad_weights_ptr + base_k + k, eviction_policy="evict_first").to(tl.float32)
                        * routed_scaling_factor
                    )
                    r_k = tl.load(raw_scores_ptr + base_k + k, eviction_policy="evict_first").to(tl.float32)
                    dr_k = (gw_k - dot_term) * inv_denom
                    d_logits = tl.where(cols == idx_k, r_k * dr_k, d_logits)
            else:
                if EVEN_E:
                    logits = tl.load(logits_ptr + row * row_stride + cols, eviction_policy="evict_first").to(
                        tl.float32
                    )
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
                    idx_k = tl.load(topk_idx_ptr + base_k + k, eviction_policy="evict_first")
                    gw_k = (
                        tl.load(grad_weights_ptr + base_k + k, eviction_policy="evict_first").to(tl.float32)
                        * routed_scaling_factor
                    )
                    r_k = tl.load(raw_scores_ptr + base_k + k, eviction_policy="evict_first").to(tl.float32)
                    dr_k = (gw_k - dot_term) * inv_denom if NORM_TOPK_PROB else gw_k
                    dot += r_k * dr_k
                    d_scores = tl.where(cols == idx_k, dr_k, d_scores)
                d_logits = scores * (d_scores - dot)
        else:
            d_logits = tl.zeros([E_PAD], dtype=tl.float32)
            for k in tl.static_range(TOP_K):
                idx_k = tl.load(topk_idx_ptr + base_k + k, eviction_policy="evict_first")
                gw_k = (
                    tl.load(grad_weights_ptr + base_k + k, eviction_policy="evict_first").to(tl.float32)
                    * routed_scaling_factor
                )
                r_k = tl.load(raw_scores_ptr + base_k + k, eviction_policy="evict_first").to(tl.float32)
                dr_k = (gw_k - dot_term) * inv_denom if NORM_TOPK_PROB else gw_k
                d_logits = tl.where(cols == idx_k, dr_k * r_k * (1.0 - r_k), d_logits)

        if EVEN_E:
            tl.store(grad_logits_ptr + row * row_stride + cols, d_logits)
        else:
            tl.store(grad_logits_ptr + row * row_stride + cols, d_logits, mask=col_mask)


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
        rows_per_cta = _routing_rows_per_cta(n_tokens)
        n_ctas = (n_tokens + rows_per_cta - 1) // rows_per_cta
        runtime_args = (
            logits_c,
            bias_c,
            topk_idx,
            raw_buf,
            topk_weights,
            n_tokens,
            rows_per_cta,
            float(norm_eps),
            float(routed_scaling_factor),
        )
        if not try_direct_launch(_moe_routing_fwd_kernel, n_ctas, 1, 1, cache_key, dev_idx, align_or, runtime_args):
            e_pad = max(16, triton.next_power_of_2(num_experts))
            k_pad = max(4, triton.next_power_of_2(top_k))
            launch_triton_kernel(
                _moe_routing_fwd_kernel,
                (n_ctas,),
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
            rows_per_cta = _routing_rows_per_cta(n_tokens, backward=True)
            n_ctas = (n_tokens + rows_per_cta - 1) // rows_per_cta
            runtime_args = (
                grad_w_c,
                topk_idx,
                raw_scores,
                logits_buf,
                grad_logits,
                n_tokens,
                rows_per_cta,
                ctx.norm_eps,
                ctx.routed_scaling_factor,
            )
            if not try_direct_launch(
                _moe_routing_bwd_kernel, n_ctas, 1, 1, cache_key, dev_idx, align_or, runtime_args
            ):
                e_pad = max(16, triton.next_power_of_2(num_experts))
                launch_triton_kernel(
                    _moe_routing_bwd_kernel,
                    (n_ctas,),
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
