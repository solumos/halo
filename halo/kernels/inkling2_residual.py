"""Fused Triton kernels for Inkling 2's block/message attention residuals and Inkling-2-Mini's message gate.

Reading bf16 block states and fp32 partial states directly without concatenating or materializing fp32 normed stacks
cuts peak memory from gigabytes per call to kilobytes of saved norms and log-sum-exp state."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra.libdevice import tanh

# Columns per tile in fused attention residual (4 warps × 8 bf16/thread = 128-bit coalesced loads).
_RESIDUAL_MAX_BLOCK_H = 1024
# Hidden width up to which ``_dual_norm_cat`` keeps both halves in registers for a single HBM pass.
_DUAL_NORM_SINGLE_PASS_MAX_H = 4096
# Elements per CTA in the flat elementwise message-gate blend.
_BLEND_BLOCK = 1024
# Rows per chunk when computing query gradients (only active when queries train; skipped under LoRA).
_QUERY_GRAD_ROWS = 512

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def _residual_block_h(hidden: int) -> int:
    return min(_RESIDUAL_MAX_BLOCK_H, triton.next_power_of_2(max(hidden, 16)))


def _dual_norm_launch(hidden: int) -> tuple[bool, int, int]:
    if hidden <= _DUAL_NORM_SINGLE_PASS_MAX_H:
        block_h = triton.next_power_of_2(max(hidden, 16))
        return True, block_h, 8 if block_h >= 2048 else 4
    return False, _RESIDUAL_MAX_BLOCK_H, 4


def _q_pad(num_queries: int) -> int:
    return 2 if num_queries <= 1 else triton.next_power_of_2(num_queries)


@triton.jit(do_not_specialize=["num_rows", "num_blocks"])
def _residual_fused_fwd_kernel(
    block_ptr,
    partial_ptr,
    queries_ptr,
    rstd_ptr,
    logits_ptr,
    lse_ptr,
    out_ptr,
    num_rows,
    num_blocks,
    hidden,
    eps,
    scale,
    NUM_Q: tl.constexpr,
    Q_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Fused stats, online log-sum-exp, and weighted sum for one token row across all ``num_blocks + 1`` states."""
    row = tl.program_id(0).to(tl.int64)
    total_states = num_blocks + 1
    partial_base = row * hidden

    if NUM_Q == 1:
        m_i = tl.full((1,), float("-inf"), dtype=tl.float32)
        l_i = tl.zeros((1,), dtype=tl.float32)
        for state in range(0, total_states):
            is_block = state < num_blocks
            block_base = (row * num_blocks + state) * hidden
            sq = tl.zeros((BLOCK_H,), dtype=tl.float32)
            dot = tl.zeros((BLOCK_H,), dtype=tl.float32)
            for start in range(0, hidden, BLOCK_H):
                cols = start + tl.arange(0, BLOCK_H)
                in_col = cols < hidden
                if is_block:
                    x = tl.load(block_ptr + block_base + cols, mask=in_col, other=0.0).to(tl.float32)
                else:
                    x = tl.load(partial_ptr + partial_base + cols, mask=in_col, other=0.0).to(tl.float32)
                q_val = tl.load(queries_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
                sq += x * x
                dot += x * q_val
            rstd = tl.rsqrt(tl.sum(sq, axis=0) / hidden + eps)
            logit = tl.sum(dot, axis=0) * (rstd * scale)
            idx = row * total_states + state
            tl.store(rstd_ptr + idx, rstd)
            tl.store(logits_ptr + idx, logit)
            m_new = tl.maximum(m_i, logit)
            alpha = tl.where(state > 0, tl.exp(m_i - m_new), 0.0)
            l_i = l_i * alpha + tl.exp(logit - m_new)
            m_i = m_new

        lse = tl.sum(m_i + tl.log(l_i), axis=0)
        tl.store(lse_ptr + row, lse)

        for start in range(0, hidden, BLOCK_H):
            cols = start + tl.arange(0, BLOCK_H)
            in_col = cols < hidden
            acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
            for state in range(0, total_states):
                is_block = state < num_blocks
                if is_block:
                    x = tl.load(block_ptr + (row * num_blocks + state) * hidden + cols, mask=in_col, other=0.0).to(
                        tl.float32
                    )
                else:
                    x = tl.load(partial_ptr + partial_base + cols, mask=in_col, other=0.0).to(tl.float32)
                idx = row * total_states + state
                rstd = tl.load(rstd_ptr + idx)
                w = tl.exp(tl.load(logits_ptr + idx) - lse)
                acc += (w * rstd) * x
            tl.store(out_ptr + row * hidden + cols, acc, mask=in_col)
    else:
        q_idx = tl.arange(0, Q_PAD)
        q_mask = q_idx < NUM_Q
        m_i = tl.full((Q_PAD,), float("-inf"), dtype=tl.float32)
        l_i = tl.zeros((Q_PAD,), dtype=tl.float32)
        for state in range(0, total_states):
            is_block = state < num_blocks
            block_base = (row * num_blocks + state) * hidden
            sq = tl.zeros((BLOCK_H,), dtype=tl.float32)
            dots = tl.zeros((Q_PAD, BLOCK_H), dtype=tl.float32)
            for start in range(0, hidden, BLOCK_H):
                cols = start + tl.arange(0, BLOCK_H)
                in_col = cols < hidden
                if is_block:
                    x = tl.load(block_ptr + block_base + cols, mask=in_col, other=0.0).to(tl.float32)
                else:
                    x = tl.load(partial_ptr + partial_base + cols, mask=in_col, other=0.0).to(tl.float32)
                q_val = tl.load(
                    queries_ptr + q_idx[:, None] * hidden + cols[None, :],
                    mask=q_mask[:, None] & in_col[None, :],
                    other=0.0,
                ).to(tl.float32)
                sq += x * x
                dots += q_val * x[None, :]
            rstd = tl.rsqrt(tl.sum(sq, axis=0) / hidden + eps)
            logit = tl.sum(dots, axis=1) * (rstd * scale)
            idx = row * total_states + state
            tl.store(rstd_ptr + idx, rstd)
            tl.store(logits_ptr + idx * NUM_Q + q_idx, logit, mask=q_mask)
            m_new = tl.maximum(m_i, logit)
            alpha = tl.where(state > 0, tl.exp(m_i - m_new), 0.0)
            l_i = l_i * alpha + tl.exp(logit - m_new)
            m_i = m_new

        lse = m_i + tl.log(l_i)
        tl.store(lse_ptr + row * NUM_Q + q_idx, lse, mask=q_mask)

        for start in range(0, hidden, BLOCK_H):
            cols = start + tl.arange(0, BLOCK_H)
            in_col = cols < hidden
            acc = tl.zeros((Q_PAD, BLOCK_H), dtype=tl.float32)
            for state in range(0, total_states):
                is_block = state < num_blocks
                if is_block:
                    x = tl.load(block_ptr + (row * num_blocks + state) * hidden + cols, mask=in_col, other=0.0).to(
                        tl.float32
                    )
                else:
                    x = tl.load(partial_ptr + partial_base + cols, mask=in_col, other=0.0).to(tl.float32)
                idx = row * total_states + state
                rstd = tl.load(rstd_ptr + idx)
                logit = tl.load(logits_ptr + idx * NUM_Q + q_idx, mask=q_mask, other=0.0)
                w = tl.where(q_mask, tl.exp(logit - lse), 0.0)
                acc += (w * rstd)[:, None] * x[None, :]
            tl.store(
                out_ptr + (row * NUM_Q + q_idx[:, None]) * hidden + cols[None, :],
                acc,
                mask=q_mask[:, None] & in_col[None, :],
            )


@triton.jit(do_not_specialize=["num_rows", "num_blocks"])
def _residual_fused_bwd_kernel(
    block_ptr,
    partial_ptr,
    queries_ptr,
    out_ptr,
    grad_out_ptr,
    rstd_ptr,
    logits_ptr,
    lse_ptr,
    dx_block_ptr,
    dx_partial_ptr,
    da_ptr,
    num_rows,
    num_blocks,
    hidden,
    scale,
    NUM_Q: tl.constexpr,
    Q_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
    WRITE_DX: tl.constexpr,
    WRITE_DA: tl.constexpr,
):
    """Fused weighted-sum, softmax, and unweighted-RMSNorm backward using ``sum_m w_m * dw_m = <dy, out>`` so each
    state is read once into L1 and immediately differentiated without intermediate ``dw``/``proj`` buffers."""
    row = tl.program_id(0).to(tl.int64)
    total_states = num_blocks + 1
    partial_base = row * hidden

    if NUM_Q == 1:
        lse = tl.load(lse_ptr + row)
        dot_y = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for start in range(0, hidden, BLOCK_H):
            cols = start + tl.arange(0, BLOCK_H)
            in_col = cols < hidden
            dy = tl.load(grad_out_ptr + row * hidden + cols, mask=in_col, other=0.0).to(tl.float32)
            y = tl.load(out_ptr + row * hidden + cols, mask=in_col, other=0.0).to(tl.float32)
            dot_y += dy * y
        dot_w = tl.sum(dot_y, axis=0)

        for state in range(0, total_states):
            is_block = state < num_blocks
            block_base = (row * num_blocks + state) * hidden
            idx = row * total_states + state
            rstd = tl.load(rstd_ptr + idx)
            logit = tl.load(logits_ptr + idx)
            w = tl.exp(logit - lse)

            dw_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
            for start in range(0, hidden, BLOCK_H):
                cols = start + tl.arange(0, BLOCK_H)
                in_col = cols < hidden
                if is_block:
                    x = tl.load(block_ptr + block_base + cols, mask=in_col, other=0.0).to(tl.float32)
                else:
                    x = tl.load(partial_ptr + partial_base + cols, mask=in_col, other=0.0).to(tl.float32)
                dy = tl.load(grad_out_ptr + row * hidden + cols, mask=in_col, other=0.0).to(tl.float32)
                dw_acc += dy * x
            dw = tl.sum(dw_acc, axis=0) * rstd
            da = w * (dw - dot_w)
            if WRITE_DA:
                tl.store(da_ptr + idx, da)

            if WRITE_DX:
                proj = (w * dw + da * logit) / hidden
                da_scaled = da * scale
                proj_rstd2 = proj * rstd * rstd
                for start in range(0, hidden, BLOCK_H):
                    cols = start + tl.arange(0, BLOCK_H)
                    in_col = cols < hidden
                    if is_block:
                        x = tl.load(block_ptr + block_base + cols, mask=in_col, other=0.0).to(tl.float32)
                    else:
                        x = tl.load(partial_ptr + partial_base + cols, mask=in_col, other=0.0).to(tl.float32)
                    dy = tl.load(grad_out_ptr + row * hidden + cols, mask=in_col, other=0.0).to(tl.float32)
                    q_val = tl.load(queries_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
                    dx = rstd * (w * dy + da_scaled * q_val) - proj_rstd2 * x
                    if is_block:
                        tl.store(
                            dx_block_ptr + block_base + cols,
                            dx.to(dx_block_ptr.dtype.element_ty),
                            mask=in_col,
                        )
                    else:
                        tl.store(
                            dx_partial_ptr + partial_base + cols,
                            dx.to(dx_partial_ptr.dtype.element_ty),
                            mask=in_col,
                        )
    else:
        q_idx = tl.arange(0, Q_PAD)
        q_mask = q_idx < NUM_Q
        lse = tl.load(lse_ptr + row * NUM_Q + q_idx, mask=q_mask, other=0.0)
        dot_y = tl.zeros((Q_PAD, BLOCK_H), dtype=tl.float32)
        for start in range(0, hidden, BLOCK_H):
            cols = start + tl.arange(0, BLOCK_H)
            in_col = cols < hidden
            q_in = q_mask[:, None] & in_col[None, :]
            dy = tl.load(
                grad_out_ptr + (row * NUM_Q + q_idx[:, None]) * hidden + cols[None, :],
                mask=q_in,
                other=0.0,
            ).to(tl.float32)
            y = tl.load(
                out_ptr + (row * NUM_Q + q_idx[:, None]) * hidden + cols[None, :],
                mask=q_in,
                other=0.0,
            ).to(tl.float32)
            dot_y += dy * y
        dot_w = tl.sum(dot_y, axis=1)

        for state in range(0, total_states):
            is_block = state < num_blocks
            block_base = (row * num_blocks + state) * hidden
            idx = row * total_states + state
            rstd = tl.load(rstd_ptr + idx)
            logit = tl.load(logits_ptr + idx * NUM_Q + q_idx, mask=q_mask, other=0.0)
            w = tl.where(q_mask, tl.exp(logit - lse), 0.0)

            dw_acc = tl.zeros((Q_PAD, BLOCK_H), dtype=tl.float32)
            for start in range(0, hidden, BLOCK_H):
                cols = start + tl.arange(0, BLOCK_H)
                in_col = cols < hidden
                if is_block:
                    x = tl.load(block_ptr + block_base + cols, mask=in_col, other=0.0).to(tl.float32)
                else:
                    x = tl.load(partial_ptr + partial_base + cols, mask=in_col, other=0.0).to(tl.float32)
                dy = tl.load(
                    grad_out_ptr + (row * NUM_Q + q_idx[:, None]) * hidden + cols[None, :],
                    mask=q_mask[:, None] & in_col[None, :],
                    other=0.0,
                ).to(tl.float32)
                dw_acc += dy * x[None, :]
            dw = tl.sum(dw_acc, axis=1) * rstd
            da = w * (dw - dot_w)
            if WRITE_DA:
                tl.store(da_ptr + idx * NUM_Q + q_idx, da, mask=q_mask)

            if WRITE_DX:
                proj = tl.sum(w * dw + da * logit, axis=0) / hidden
                da_scaled = da * scale
                proj_rstd2 = proj * rstd * rstd
                for start in range(0, hidden, BLOCK_H):
                    cols = start + tl.arange(0, BLOCK_H)
                    in_col = cols < hidden
                    q_in = q_mask[:, None] & in_col[None, :]
                    if is_block:
                        x = tl.load(block_ptr + block_base + cols, mask=in_col, other=0.0).to(tl.float32)
                    else:
                        x = tl.load(partial_ptr + partial_base + cols, mask=in_col, other=0.0).to(tl.float32)
                    dy = tl.load(
                        grad_out_ptr + (row * NUM_Q + q_idx[:, None]) * hidden + cols[None, :],
                        mask=q_in,
                        other=0.0,
                    ).to(tl.float32)
                    q_val = tl.load(
                        queries_ptr + q_idx[:, None] * hidden + cols[None, :],
                        mask=q_in,
                        other=0.0,
                    ).to(tl.float32)
                    dhat = tl.sum(w[:, None] * dy + da_scaled[:, None] * q_val, axis=0)
                    dx = rstd * dhat - proj_rstd2 * x
                    if is_block:
                        tl.store(
                            dx_block_ptr + block_base + cols,
                            dx.to(dx_block_ptr.dtype.element_ty),
                            mask=in_col,
                        )
                    else:
                        tl.store(
                            dx_partial_ptr + partial_base + cols,
                            dx.to(dx_partial_ptr.dtype.element_ty),
                            mask=in_col,
                        )


class _BlockAttentionResidualFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        block_states: torch.Tensor,
        partial_block_states: torch.Tensor,
        queries: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        hidden = partial_block_states.shape[-1]
        lead_shape = partial_block_states.shape[:-1]
        num_rows = partial_block_states.numel() // hidden
        num_blocks = block_states.shape[-2]
        num_q = queries.shape[0]
        total_states = num_blocks + 1
        scale = hidden**-0.5

        if num_rows == 0:
            out = torch.empty((*lead_shape, num_q, hidden), device=partial_block_states.device, dtype=torch.float32)
            ctx.save_for_backward(block_states, partial_block_states, queries)
            ctx.meta = (num_rows, num_blocks, hidden, num_q, scale)
            return out

        block_2d = block_states.contiguous().reshape(num_rows, num_blocks, hidden)
        partial_2d = partial_block_states.contiguous().reshape(num_rows, hidden)
        queries_2d = queries.contiguous().reshape(num_q, hidden)
        # When num_blocks == 0, block_ptr is never dereferenced, so any valid device pointer with block_states's dtype works.
        block_arg = block_2d if num_blocks > 0 else partial_2d.new_empty((1,), dtype=block_2d.dtype)

        rstd = torch.empty((num_rows, total_states), device=partial_2d.device, dtype=torch.float32)
        logits = torch.empty((num_rows, total_states, num_q), device=partial_2d.device, dtype=torch.float32)
        lse = torch.empty((num_rows, num_q), device=partial_2d.device, dtype=torch.float32)
        out = torch.empty((num_rows, num_q, hidden), device=partial_2d.device, dtype=torch.float32)
        block_h = _residual_block_h(hidden)
        q_pad = _q_pad(num_q)

        _residual_fused_fwd_kernel[(num_rows,)](
            block_arg,
            partial_2d,
            queries_2d,
            rstd,
            logits,
            lse,
            out,
            num_rows,
            num_blocks,
            hidden,
            eps,
            scale,
            NUM_Q=num_q,
            Q_PAD=q_pad,
            BLOCK_H=block_h,
            num_warps=4,
        )
        ctx.save_for_backward(block_2d, partial_2d, queries_2d, rstd, logits, lse, out)
        ctx.meta = (num_rows, num_blocks, hidden, num_q, scale, block_states.shape, partial_block_states.shape)
        return out.reshape(*lead_shape, num_q, hidden)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        if ctx.meta[0] == 0:
            block_states, partial_block_states, queries = ctx.saved_tensors
            return (
                torch.zeros_like(block_states) if ctx.needs_input_grad[0] else None,
                torch.zeros_like(partial_block_states) if ctx.needs_input_grad[1] else None,
                torch.zeros_like(queries) if ctx.needs_input_grad[2] else None,
                None,
            )

        need_block = ctx.needs_input_grad[0]
        need_partial = ctx.needs_input_grad[1]
        need_queries = ctx.needs_input_grad[2]
        if not (need_block or need_partial or need_queries):
            return None, None, None, None

        block_2d, partial_2d, queries_2d, rstd, logits, lse, out = ctx.saved_tensors
        num_rows, num_blocks, hidden, num_q, scale, block_shape, partial_shape = ctx.meta
        total_states = num_blocks + 1
        grad_2d = grad_out.contiguous().reshape(num_rows, num_q, hidden)
        block_arg = block_2d if num_blocks > 0 else partial_2d.new_empty((1,), dtype=block_2d.dtype)
        block_h = _residual_block_h(hidden)
        q_pad = _q_pad(num_q)

        write_dx = need_block or need_partial
        dx_block = torch.empty_like(block_2d) if write_dx else None
        dx_block_arg = dx_block if (write_dx and num_blocks > 0) else partial_2d.new_empty((1,), dtype=block_2d.dtype)
        dx_partial = torch.empty_like(partial_2d) if write_dx else partial_2d.new_empty((1,), dtype=partial_2d.dtype)
        da = (
            torch.empty((num_rows, total_states, num_q), device=partial_2d.device, dtype=torch.float32)
            if need_queries
            else partial_2d.new_empty((1,), dtype=torch.float32)
        )

        _residual_fused_bwd_kernel[(num_rows,)](
            block_arg,
            partial_2d,
            queries_2d,
            out,
            grad_2d,
            rstd,
            logits,
            lse,
            dx_block_arg,
            dx_partial,
            da,
            num_rows,
            num_blocks,
            hidden,
            scale,
            NUM_Q=num_q,
            Q_PAD=q_pad,
            BLOCK_H=block_h,
            WRITE_DX=write_dx,
            WRITE_DA=need_queries,
            num_warps=4,
        )

        grad_block = dx_block.reshape(block_shape) if need_block else None
        grad_partial = dx_partial.reshape(partial_shape) if need_partial else None
        grad_queries = None
        if need_queries:
            da_r = da * rstd.unsqueeze(-1) * scale
            dqueries = torch.zeros((num_q, hidden), device=queries_2d.device, dtype=torch.float32)
            for start in range(0, num_rows, _QUERY_GRAD_ROWS):
                stop = min(start + _QUERY_GRAD_ROWS, num_rows)
                if num_blocks > 0:
                    dqueries.addmm_(
                        da_r[start:stop, :num_blocks].reshape(-1, num_q).transpose(0, 1),
                        block_2d[start:stop].reshape(-1, hidden).float(),
                    )
                dqueries.addmm_(
                    da_r[start:stop, num_blocks].transpose(0, 1),
                    partial_2d[start:stop].float(),
                )
            grad_queries = dqueries.to(queries_2d.dtype)

        return grad_block, grad_partial, grad_queries, None


@triton.jit(do_not_specialize=["num_rows"])
def _dual_norm_cat_fwd_kernel(
    a_ptr,
    b_ptr,
    out_ptr,
    rstd_a_ptr,
    rstd_b_ptr,
    num_rows,
    hidden,
    eps,
    SINGLE_PASS: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Unweighted RMSNorm of ``a`` and ``b`` concatenated along the last dim into ``out``."""
    row = tl.program_id(0).to(tl.int64)
    in_base = row * hidden
    out_a_base = row * (2 * hidden)
    out_b_base = out_a_base + hidden
    out_dtype = out_ptr.dtype.element_ty

    if SINGLE_PASS:
        cols = tl.arange(0, BLOCK_H)
        in_col = cols < hidden
        a = tl.load(a_ptr + in_base + cols, mask=in_col, other=0.0).to(tl.float32)
        b = tl.load(b_ptr + in_base + cols, mask=in_col, other=0.0).to(tl.float32)
        rstd_a = tl.rsqrt(tl.sum(a * a, axis=0) / hidden + eps)
        rstd_b = tl.rsqrt(tl.sum(b * b, axis=0) / hidden + eps)
        tl.store(rstd_a_ptr + row, rstd_a)
        tl.store(rstd_b_ptr + row, rstd_b)
        tl.store(out_ptr + out_a_base + cols, (a * rstd_a).to(out_dtype), mask=in_col)
        tl.store(out_ptr + out_b_base + cols, (b * rstd_b).to(out_dtype), mask=in_col)
    else:
        sq_a = tl.zeros((BLOCK_H,), dtype=tl.float32)
        sq_b = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for start in range(0, hidden, BLOCK_H):
            cols = start + tl.arange(0, BLOCK_H)
            in_col = cols < hidden
            a = tl.load(a_ptr + in_base + cols, mask=in_col, other=0.0).to(tl.float32)
            b = tl.load(b_ptr + in_base + cols, mask=in_col, other=0.0).to(tl.float32)
            sq_a += a * a
            sq_b += b * b
        rstd_a = tl.rsqrt(tl.sum(sq_a, axis=0) / hidden + eps)
        rstd_b = tl.rsqrt(tl.sum(sq_b, axis=0) / hidden + eps)
        tl.store(rstd_a_ptr + row, rstd_a)
        tl.store(rstd_b_ptr + row, rstd_b)

        for start in range(0, hidden, BLOCK_H):
            cols = start + tl.arange(0, BLOCK_H)
            in_col = cols < hidden
            a = tl.load(a_ptr + in_base + cols, mask=in_col, other=0.0).to(tl.float32)
            b = tl.load(b_ptr + in_base + cols, mask=in_col, other=0.0).to(tl.float32)
            tl.store(out_ptr + out_a_base + cols, (a * rstd_a).to(out_dtype), mask=in_col)
            tl.store(out_ptr + out_b_base + cols, (b * rstd_b).to(out_dtype), mask=in_col)


@triton.jit(do_not_specialize=["num_rows"])
def _dual_norm_cat_bwd_kernel(
    a_ptr,
    b_ptr,
    grad_out_ptr,
    rstd_a_ptr,
    rstd_b_ptr,
    da_ptr,
    db_ptr,
    num_rows,
    hidden,
    SINGLE_PASS: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Unweighted RMSNorm backward for both concatenated halves."""
    row = tl.program_id(0).to(tl.int64)
    in_base = row * hidden
    out_a_base = row * (2 * hidden)
    out_b_base = out_a_base + hidden
    rstd_a = tl.load(rstd_a_ptr + row)
    rstd_b = tl.load(rstd_b_ptr + row)

    if SINGLE_PASS:
        cols = tl.arange(0, BLOCK_H)
        in_col = cols < hidden
        a = tl.load(a_ptr + in_base + cols, mask=in_col, other=0.0).to(tl.float32)
        b = tl.load(b_ptr + in_base + cols, mask=in_col, other=0.0).to(tl.float32)
        ga = tl.load(grad_out_ptr + out_a_base + cols, mask=in_col, other=0.0).to(tl.float32)
        gb = tl.load(grad_out_ptr + out_b_base + cols, mask=in_col, other=0.0).to(tl.float32)
        coeff_a = rstd_a * rstd_a * rstd_a * tl.sum(ga * a, axis=0) / hidden
        coeff_b = rstd_b * rstd_b * rstd_b * tl.sum(gb * b, axis=0) / hidden
        tl.store(da_ptr + in_base + cols, (ga * rstd_a - a * coeff_a).to(da_ptr.dtype.element_ty), mask=in_col)
        tl.store(db_ptr + in_base + cols, (gb * rstd_b - b * coeff_b).to(db_ptr.dtype.element_ty), mask=in_col)
    else:
        dot_a = tl.zeros((BLOCK_H,), dtype=tl.float32)
        dot_b = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for start in range(0, hidden, BLOCK_H):
            cols = start + tl.arange(0, BLOCK_H)
            in_col = cols < hidden
            a = tl.load(a_ptr + in_base + cols, mask=in_col, other=0.0).to(tl.float32)
            b = tl.load(b_ptr + in_base + cols, mask=in_col, other=0.0).to(tl.float32)
            ga = tl.load(grad_out_ptr + out_a_base + cols, mask=in_col, other=0.0).to(tl.float32)
            gb = tl.load(grad_out_ptr + out_b_base + cols, mask=in_col, other=0.0).to(tl.float32)
            dot_a += ga * a
            dot_b += gb * b
        coeff_a = rstd_a * rstd_a * rstd_a * tl.sum(dot_a, axis=0) / hidden
        coeff_b = rstd_b * rstd_b * rstd_b * tl.sum(dot_b, axis=0) / hidden

        for start in range(0, hidden, BLOCK_H):
            cols = start + tl.arange(0, BLOCK_H)
            in_col = cols < hidden
            a = tl.load(a_ptr + in_base + cols, mask=in_col, other=0.0).to(tl.float32)
            b = tl.load(b_ptr + in_base + cols, mask=in_col, other=0.0).to(tl.float32)
            ga = tl.load(grad_out_ptr + out_a_base + cols, mask=in_col, other=0.0).to(tl.float32)
            gb = tl.load(grad_out_ptr + out_b_base + cols, mask=in_col, other=0.0).to(tl.float32)
            tl.store(da_ptr + in_base + cols, (ga * rstd_a - a * coeff_a).to(da_ptr.dtype.element_ty), mask=in_col)
            tl.store(db_ptr + in_base + cols, (gb * rstd_b - b * coeff_b).to(db_ptr.dtype.element_ty), mask=in_col)


class _DualNormCatFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a: torch.Tensor, b: torch.Tensor, eps: float, out_dtype: torch.dtype) -> torch.Tensor:
        hidden = a.shape[-1]
        lead_shape = a.shape[:-1]
        num_rows = a.numel() // hidden
        a_2d = a.contiguous().reshape(num_rows, hidden)
        b_2d = b.contiguous().reshape(num_rows, hidden)
        out = torch.empty((num_rows, 2 * hidden), device=a.device, dtype=out_dtype)
        rstd_a = torch.empty((num_rows,), device=a.device, dtype=torch.float32)
        rstd_b = torch.empty((num_rows,), device=a.device, dtype=torch.float32)
        if num_rows > 0:
            single_pass, block_h, num_warps = _dual_norm_launch(hidden)
            _dual_norm_cat_fwd_kernel[(num_rows,)](
                a_2d,
                b_2d,
                out,
                rstd_a,
                rstd_b,
                num_rows,
                hidden,
                eps,
                SINGLE_PASS=single_pass,
                BLOCK_H=block_h,
                num_warps=num_warps,
            )
        ctx.save_for_backward(a_2d, b_2d, rstd_a, rstd_b)
        ctx.shapes = (a.shape, b.shape, num_rows, hidden)
        return out.reshape(*lead_shape, 2 * hidden)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        a_2d, b_2d, rstd_a, rstd_b = ctx.saved_tensors
        a_shape, b_shape, num_rows, hidden = ctx.shapes
        da = torch.empty_like(a_2d)
        db = torch.empty_like(b_2d)
        if num_rows > 0:
            grad_2d = grad_out.contiguous().reshape(num_rows, 2 * hidden)
            single_pass, block_h, num_warps = _dual_norm_launch(hidden)
            _dual_norm_cat_bwd_kernel[(num_rows,)](
                a_2d,
                b_2d,
                grad_2d,
                rstd_a,
                rstd_b,
                da,
                db,
                num_rows,
                hidden,
                SINGLE_PASS=single_pass,
                BLOCK_H=block_h,
                num_warps=num_warps,
            )
        return (
            da.reshape(a_shape) if ctx.needs_input_grad[0] else None,
            db.reshape(b_shape) if ctx.needs_input_grad[1] else None,
            None,
            None,
        )


@triton.jit(do_not_specialize=["n_elements"])
def _tanh_gate_blend_fwd_kernel(h_ptr, msg_ptr, f_ptr, m_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    h = tl.load(h_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    msg = tl.load(msg_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    f = tanh(tl.load(f_ptr + offs, mask=mask, other=0.0).to(tl.float32))
    m = tanh(tl.load(m_ptr + offs, mask=mask, other=0.0).to(tl.float32))
    tl.store(out_ptr + offs, (1.0 - f) * h + m * msg, mask=mask)


@triton.jit(do_not_specialize=["n_elements"])
def _tanh_gate_blend_bwd_kernel(
    h_ptr,
    msg_ptr,
    f_ptr,
    m_ptr,
    dy_ptr,
    dh_ptr,
    dmsg_ptr,
    df_ptr,
    dm_ptr,
    n_elements,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    h = tl.load(h_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    msg = tl.load(msg_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    f = tanh(tl.load(f_ptr + offs, mask=mask, other=0.0).to(tl.float32))
    m = tanh(tl.load(m_ptr + offs, mask=mask, other=0.0).to(tl.float32))
    dy = tl.load(dy_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(dh_ptr + offs, (dy * (1.0 - f)).to(dh_ptr.dtype.element_ty), mask=mask)
    tl.store(dmsg_ptr + offs, (dy * m).to(dmsg_ptr.dtype.element_ty), mask=mask)
    tl.store(df_ptr + offs, (-dy * h * (1.0 - f * f)).to(df_ptr.dtype.element_ty), mask=mask)
    tl.store(dm_ptr + offs, (dy * msg * (1.0 - m * m)).to(dm_ptr.dtype.element_ty), mask=mask)


class _TanhGateBlendFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, hidden: torch.Tensor, message: torch.Tensor, forget_logits: torch.Tensor, message_logits: torch.Tensor
    ) -> torch.Tensor:
        hidden_c = hidden.contiguous()
        message_c = message.contiguous()
        forget_c = forget_logits.contiguous()
        msg_logits_c = message_logits.contiguous()
        n_elements = hidden_c.numel()
        out = torch.empty(hidden_c.shape, device=hidden_c.device, dtype=torch.float32)
        if n_elements > 0:
            _tanh_gate_blend_fwd_kernel[(triton.cdiv(n_elements, _BLEND_BLOCK),)](
                hidden_c, message_c, forget_c, msg_logits_c, out, n_elements, BLOCK=_BLEND_BLOCK
            )
        ctx.save_for_backward(hidden_c, message_c, forget_c, msg_logits_c)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        hidden_c, message_c, forget_c, msg_logits_c = ctx.saved_tensors
        n_elements = hidden_c.numel()
        dh = torch.empty_like(hidden_c)
        dmsg = torch.empty_like(message_c)
        df = torch.empty_like(forget_c)
        dm = torch.empty_like(msg_logits_c)
        if n_elements > 0:
            _tanh_gate_blend_bwd_kernel[(triton.cdiv(n_elements, _BLEND_BLOCK),)](
                hidden_c,
                message_c,
                forget_c,
                msg_logits_c,
                grad_out.contiguous(),
                dh,
                dmsg,
                df,
                dm,
                n_elements,
                BLOCK=_BLEND_BLOCK,
            )
        return (
            dh if ctx.needs_input_grad[0] else None,
            dmsg if ctx.needs_input_grad[1] else None,
            df if ctx.needs_input_grad[2] else None,
            dm if ctx.needs_input_grad[3] else None,
        )


def supports_fused_attention_residual(*tensors: torch.Tensor) -> bool:
    return all(t.is_cuda and t.dtype in _SUPPORTED_DTYPES for t in tensors)


def fused_attention_residual(
    block_states: torch.Tensor, partial_block_states: torch.Tensor, queries: torch.Tensor, eps: float
) -> torch.Tensor:
    """``softmax((norm([block_states, partial]) @ queries.T) * H^-0.5).T @ norm([block_states, partial])`` in fp32."""
    return _BlockAttentionResidualFunction.apply(block_states, partial_block_states, queries, float(eps))


def fused_dual_norm_cat(a: torch.Tensor, b: torch.Tensor, eps: float, out_dtype: torch.dtype) -> torch.Tensor:
    """``cat([norm(a.float()), norm(b.float())], dim=-1).to(out_dtype)`` without fp32 intermediates."""
    return _DualNormCatFunction.apply(a, b, float(eps), out_dtype)


def fused_tanh_gate_blend(
    hidden: torch.Tensor, message: torch.Tensor, forget_logits: torch.Tensor, message_logits: torch.Tensor
) -> torch.Tensor:
    """``(1 - tanh(forget_logits)) * hidden + tanh(message_logits) * message`` in fp32."""
    return _TanhGateBlendFunction.apply(hidden, message, forget_logits, message_logits)


def warm_inkling2_residual_kernels(
    device: torch.device,
    block_dtype: torch.dtype,
    query_dtype: torch.dtype,
    hidden: int,
    query_counts: tuple[int, ...],
    eps: float,
    *,
    with_message_gate: bool = False,
) -> None:
    """Compile the attention-residual kernels (and Mini's message-gate kernels) for one row, forward and backward."""
    if device.type != "cuda" or block_dtype not in _SUPPORTED_DTYPES or query_dtype not in _SUPPORTED_DTYPES:
        return
    with torch.enable_grad():
        for num_q in sorted(set(query_counts)):
            block = torch.zeros(1, 1, hidden, device=device, dtype=block_dtype, requires_grad=True)
            queries = torch.zeros(num_q, hidden, device=device, dtype=query_dtype, requires_grad=True)
            queries_frozen = queries.detach()
            for partial_dtype in {block_dtype, torch.float32}:
                partial = torch.zeros(1, hidden, device=device, dtype=partial_dtype, requires_grad=True)
                out = fused_attention_residual(block, partial, queries, eps)
                torch.autograd.grad(out.sum(), (block, partial, queries))
                out_lora = fused_attention_residual(block, partial, queries_frozen, eps)
                torch.autograd.grad(out_lora.sum(), (block, partial))
                out_q_only = fused_attention_residual(block.detach(), partial.detach(), queries, eps)
                torch.autograd.grad(out_q_only.sum(), (queries,))
        if with_message_gate:
            for h_dtype in {block_dtype, torch.float32}:
                h = torch.zeros(1, hidden, device=device, dtype=h_dtype, requires_grad=True)
                msg = torch.zeros(1, hidden, device=device, dtype=torch.float32, requires_grad=True)
                for proj_dtype in {block_dtype, torch.float32}:
                    normed = fused_dual_norm_cat(h, msg, eps, proj_dtype)
                    torch.autograd.grad(normed.sum(), (h, msg))
                    f_log = torch.zeros(1, hidden, device=device, dtype=proj_dtype, requires_grad=True)
                    m_log = torch.zeros(1, hidden, device=device, dtype=proj_dtype, requires_grad=True)
                    blended = fused_tanh_gate_blend(h, msg, f_log, m_log)
                    torch.autograd.grad(blended.sum(), (h, msg, f_log, m_log))
