"""Fused Triton router tail for Gemma 4 MoE (``softmax -> topk -> renorm -> per_expert_scale``).
Eliminates bf16 atomic CAS contention on ``per_expert_scale.grad`` via per-block fp32 reduction and
exploits scale-invariance of top-k renormalization so backward touches only the ``K`` selected experts."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra.libdevice import exp as _libdevice_exp

from halo.env import env_flag

_MAX_FUSED_EXPERTS = 256
_MAX_FUSED_TOP_K = 16
_FWD_BLOCK_T = 16
_BWD_BLOCK_T = 16


_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def fused_gemma4_router_enabled() -> bool:
    return env_flag("HALO_FUSED_GEMMA4_ROUTER", True)


def supports_fused_gemma4_router(
    expert_scores: torch.Tensor, per_expert_scale: torch.Tensor, top_k: int
) -> bool:
    """Whether ``(expert_scores, per_expert_scale, top_k)`` qualifies for the fused Triton router tail."""
    if not fused_gemma4_router_enabled():
        return False
    if not (expert_scores.is_cuda and per_expert_scale.is_cuda):
        return False
    if expert_scores.ndim != 2 or per_expert_scale.ndim != 1:
        return False
    if expert_scores.dtype not in _SUPPORTED_DTYPES or per_expert_scale.dtype not in _SUPPORTED_DTYPES:
        return False
    n_experts = expert_scores.shape[-1]
    return (
        per_expert_scale.shape[0] == n_experts
        and 0 < top_k <= min(_MAX_FUSED_TOP_K, n_experts)
        and n_experts <= _MAX_FUSED_EXPERTS
    )


@triton.jit(do_not_specialize=["n_tokens", "n_experts"])
def _router_tail_fwd_kernel(
    scores_ptr,
    scale_ptr,
    probs_ptr,
    w_norm_ptr,
    out_w_ptr,
    idx_ptr,
    n_tokens,
    n_experts,
    TOP_K: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    """Single-pass fp32 softmax + top-k + renorm + ``per_expert_scale`` gather/multiply."""
    pid = tl.program_id(0).to(tl.int64)
    rows = pid * BLOCK_T + tl.arange(0, BLOCK_T)
    row_mask = rows < n_tokens
    offs_e = tl.arange(0, BLOCK_E)
    e_mask = offs_e < n_experts
    mask_2d = row_mask[:, None] & e_mask[None, :]

    x = tl.load(scores_ptr + rows[:, None] * n_experts + offs_e[None, :], mask=mask_2d, other=-float("inf")).to(
        tl.float32
    )
    x = tl.where(e_mask[None, :], x, -float("inf"))
    m = tl.max(x, axis=1)
    e = tl.where(e_mask[None, :], _libdevice_exp(x - m[:, None]), 0.0)
    probs = e / tl.sum(e, axis=1)[:, None]
    tl.store(probs_ptr + rows[:, None] * n_experts + offs_e[None, :], probs, mask=mask_2d)

    cur = tl.where(e_mask[None, :], probs, -float("inf"))
    sum_p = tl.zeros((BLOCK_T,), dtype=tl.float32)
    for k in tl.static_range(TOP_K):
        val_k = tl.max(cur, axis=1)
        idx_k = tl.argmax(cur, axis=1, tie_break_left=True).to(tl.int64)
        cur = tl.where(offs_e[None, :] == idx_k[:, None], -float("inf"), cur)
        sum_p += val_k
        tl.store(idx_ptr + rows * TOP_K + k, idx_k, mask=row_mask)
        tl.store(w_norm_ptr + rows * TOP_K + k, val_k, mask=row_mask)

    for k in tl.static_range(TOP_K):
        val_k = tl.load(w_norm_ptr + rows * TOP_K + k, mask=row_mask, other=0.0)
        idx_k = tl.load(idx_ptr + rows * TOP_K + k, mask=row_mask, other=0)
        w_k = val_k / sum_p
        scale_k = tl.load(scale_ptr + idx_k, mask=row_mask, other=0.0).to(tl.float32)
        tl.store(w_norm_ptr + rows * TOP_K + k, w_k, mask=row_mask)
        tl.store(out_w_ptr + rows * TOP_K + k, w_k * scale_k, mask=row_mask)


@triton.jit(do_not_specialize=["n_tokens", "n_experts", "steps_per_cta"])
def _router_tail_bwd_kernel(
    w_norm_ptr,
    idx_ptr,
    scale_ptr,
    grad_out_ptr,
    dscores_ptr,
    dscale_fp32_ptr,
    n_tokens,
    n_experts,
    steps_per_cta,
    TOP_K: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_E: tl.constexpr,
    NEEDS_SCORES: tl.constexpr,
    NEEDS_SCALE: tl.constexpr,
):
    """Exact top-k renorm + softmax backward (zero outside top-k) with per-CTA fp32 ``d_per_expert_scale`` reduction."""
    pid = tl.program_id(0).to(tl.int64)
    offs_e = tl.arange(0, BLOCK_E)
    e_mask = offs_e < n_experts
    dscale_acc = tl.zeros((BLOCK_E,), dtype=tl.float32)

    base_row = pid * steps_per_cta * BLOCK_T
    for step in range(steps_per_cta):
        rows = base_row + step * BLOCK_T + tl.arange(0, BLOCK_T)
        row_mask = rows < n_tokens

        # Pass 1: accumulate renorm dot = sum_j (dw_j * w_j) and block-local d_per_expert_scale.
        dot = tl.zeros((BLOCK_T,), dtype=tl.float32)
        for k in tl.static_range(TOP_K):
            w_k = tl.load(w_norm_ptr + rows * TOP_K + k, mask=row_mask, other=0.0)
            idx_k = tl.load(idx_ptr + rows * TOP_K + k, mask=row_mask, other=0)
            g_k = tl.load(grad_out_ptr + rows * TOP_K + k, mask=row_mask, other=0.0).to(tl.float32)
            if NEEDS_SCORES:
                s_k = tl.load(scale_ptr + idx_k, mask=row_mask, other=0.0).to(tl.float32)
                dot += (g_k * s_k) * w_k
            if NEEDS_SCALE:
                contrib = tl.where(row_mask, g_k * w_k, 0.0)
                dscale_acc += tl.sum(tl.where(offs_e[None, :] == idx_k[:, None], contrib[:, None], 0.0), axis=0)

        # Pass 2: d_scores[t, e] = w_k * (dw_k - dot) for e == idx_k, else 0 (Z cancels in top-k renorm).
        if NEEDS_SCORES:
            dscores = tl.zeros((BLOCK_T, BLOCK_E), dtype=tl.float32)
            for k in tl.static_range(TOP_K):
                w_k = tl.load(w_norm_ptr + rows * TOP_K + k, mask=row_mask, other=0.0)
                idx_k = tl.load(idx_ptr + rows * TOP_K + k, mask=row_mask, other=0)
                g_k = tl.load(grad_out_ptr + rows * TOP_K + k, mask=row_mask, other=0.0).to(tl.float32)
                s_k = tl.load(scale_ptr + idx_k, mask=row_mask, other=0.0).to(tl.float32)
                ds_k = w_k * (g_k * s_k - dot)
                dscores = tl.where(offs_e[None, :] == idx_k[:, None], ds_k[:, None], dscores)
            tl.store(
                dscores_ptr + rows[:, None] * n_experts + offs_e[None, :],
                dscores.to(dscores_ptr.dtype.element_ty),
                mask=row_mask[:, None] & e_mask[None, :],
            )

    if NEEDS_SCALE:
        tl.atomic_add(dscale_fp32_ptr + offs_e, dscale_acc, mask=e_mask)


class _FusedGemma4RouterTail(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, expert_scores: torch.Tensor, per_expert_scale: torch.Tensor, top_k: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        scores_c = expert_scores.contiguous()
        scale_c = per_expert_scale.contiguous()
        n_tokens, n_experts = scores_c.shape
        block_e = max(16, triton.next_power_of_2(n_experts))

        probs = torch.empty((n_tokens, n_experts), dtype=torch.float32, device=scores_c.device)
        w_norm = torch.empty((n_tokens, top_k), dtype=torch.float32, device=scores_c.device)
        out_w = torch.empty((n_tokens, top_k), dtype=torch.float32, device=scores_c.device)
        idx = torch.empty((n_tokens, top_k), dtype=torch.int64, device=scores_c.device)

        if n_tokens > 0:
            grid = (triton.cdiv(n_tokens, _FWD_BLOCK_T),)
            _router_tail_fwd_kernel[grid](
                scores_c,
                scale_c,
                probs,
                w_norm,
                out_w,
                idx,
                n_tokens,
                n_experts,
                TOP_K=top_k,
                BLOCK_T=_FWD_BLOCK_T,
                BLOCK_E=block_e,
                num_warps=4,
            )

        ctx.mark_non_differentiable(idx)
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
            ctx.save_for_backward(w_norm, idx, scale_c, scores_c)
            ctx.top_k = top_k
            ctx.n_experts = n_experts
        return probs, out_w, idx

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_probs: torch.Tensor | None, grad_out: torch.Tensor | None, _grad_idx):
        needs_scores, needs_scale = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        if not (needs_scores or needs_scale):
            return None, None, None

        w_norm, idx, scale_c, scores_c = ctx.saved_tensors
        n_tokens, n_experts = scores_c.shape
        block_e = max(16, triton.next_power_of_2(n_experts))

        d_scores = torch.empty_like(scores_c) if needs_scores else None
        d_scale_fp32 = torch.zeros(n_experts, dtype=torch.float32, device=scale_c.device) if needs_scale else None

        if grad_out is not None and n_tokens > 0:
            grad_out_c = grad_out.contiguous()
            # Keep ~256-512 CTAs at large T so atomic traffic on 128 fp32 elements stays negligible while saturating SMs.
            steps_per_cta = max(1, triton.cdiv(n_tokens, _BWD_BLOCK_T * 256))
            n_ctas = triton.cdiv(n_tokens, _BWD_BLOCK_T * steps_per_cta)
            _router_tail_bwd_kernel[(n_ctas,)](
                w_norm,
                idx,
                scale_c,
                grad_out_c,
                d_scores if d_scores is not None else scores_c,
                d_scale_fp32 if d_scale_fp32 is not None else w_norm,
                n_tokens,
                n_experts,
                steps_per_cta,
                TOP_K=ctx.top_k,
                BLOCK_T=_BWD_BLOCK_T,
                BLOCK_E=block_e,
                NEEDS_SCORES=needs_scores,
                NEEDS_SCALE=needs_scale,
                num_warps=4,
            )
        elif d_scores is not None:
            d_scores.zero_()

        # Rare path: caller differentiated through router_probabilities (e.g. aux loss or unit test).
        if grad_probs is not None and d_scores is not None and n_tokens > 0:
            probs = torch.softmax(scores_c, dim=-1, dtype=torch.float32)
            gp = grad_probs.to(torch.float32)
            d_probs_scores = probs * (gp - (probs * gp).sum(dim=-1, keepdim=True))
            d_scores = d_scores + d_probs_scores.to(d_scores.dtype)

        d_scale = None if d_scale_fp32 is None else d_scale_fp32.to(scale_c.dtype)
        return d_scores, d_scale, None


def fused_gemma4_router_tail(
    expert_scores: torch.Tensor, per_expert_scale: torch.Tensor, top_k: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused ``softmax(fp32) -> topk -> renorm -> * per_expert_scale[idx]`` with atomic-free fp32 backward."""
    return _FusedGemma4RouterTail.apply(expert_scores, per_expert_scale, top_k)


def warm_gemma4_router_kernels(
    num_experts: int, top_k: int, *, dtype: torch.dtype, device: torch.device | None = None
) -> None:
    """Precompile the fused Gemma 4 router forward and backward kernels at load time."""
    if not fused_gemma4_router_enabled():
        return
    if device is None:
        if not torch.cuda.is_available():
            return
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
    if num_experts > _MAX_FUSED_EXPERTS or top_k > _MAX_FUSED_TOP_K:
        return
    scores = torch.zeros((32, num_experts), dtype=dtype, device=device, requires_grad=True)
    scale = torch.ones((num_experts,), dtype=dtype, device=device, requires_grad=True)
    _, out_w, _ = fused_gemma4_router_tail(scores, scale, top_k)
    out_w.sum().backward()
