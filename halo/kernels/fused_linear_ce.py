"""Coarse-chunk fused linear cross-entropy with optional logit softcapping. Filters ignored tokens before the head
projection, computes softcapped softmax and in-place logit gradients in one Triton launch per chunk, and accumulates
weight gradients in fp32 across chunks without materializing a full ``[N, V]`` logits plane."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra.libdevice import tanh

from halo.env import env_positive_int
from halo.kernels.fp32_matmul import mm_fp32, to_autocast_dtype
from halo.kernels.logprobs import LABEL_IGNORE_INDEX

# 2,048 rows x 262,144 vocab is 1 GiB in bf16: above the cuBLAS compute-bound ridge on Hopper and Blackwell while
# bounding peak logits memory across long sequences and large batches.
DEFAULT_FLCE_CHUNK_ROWS = 2048
# Up to 4,096 rows (2 GiB in bf16 at 262k vocab) avoids allocating the 2.95 GB fp32 grad_weight accumulator when a
# default-chunk call fits in one chunk (lower peak memory and faster than 2 chunks + fp32 accumulation).
_SINGLE_CHUNK_MAX_ROWS = 4096
_SINGLE_CHUNK_LOGITS_BUDGET_BYTES = 2 * 2**30
_CHUNK_ALIGN = 128
_BLOCK_V = 4096
_NUM_WARPS = 8


def _plan_chunk_rows(n_valid: int, max_chunk_rows: int, vocab_size: int, elem_bytes: int, allow_single: bool) -> int:
    if (
        allow_single
        and n_valid <= _SINGLE_CHUNK_MAX_ROWS
        and n_valid * vocab_size * elem_bytes <= _SINGLE_CHUNK_LOGITS_BUDGET_BYTES
    ):
        return n_valid
    if n_valid <= max_chunk_rows:
        return n_valid
    num_chunks = (n_valid + max_chunk_rows - 1) // max_chunk_rows
    balanced = (n_valid + num_chunks - 1) // num_chunks
    if max_chunk_rows >= _CHUNK_ALIGN:
        balanced = min(max_chunk_rows, ((balanced + _CHUNK_ALIGN - 1) // _CHUNK_ALIGN) * _CHUNK_ALIGN)
    return balanced


def resolve_flce_chunk_rows() -> int:
    """Maximum supervised rows projected per chunk, read at call time so env overrides take effect."""
    return env_positive_int("HALO_FLCE_CHUNK_ROWS", DEFAULT_FLCE_CHUNK_ROWS)


@triton.jit(do_not_specialize=["n_rows", "vocab_size", "stride_row"])
def _chunk_ce_fwd_bwd_kernel(
    logits_ptr,
    targets_ptr,
    loss_ptr,
    correct_ptr,
    n_rows,
    vocab_size,
    stride_row,
    softcap,
    inv_softcap,
    ignore_index,
    HAS_SOFTCAP: tl.constexpr,
    RETURN_ACC: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    target = tl.load(targets_ptr + row).to(tl.int64)
    row_offset = row * stride_row

    if target == ignore_index:
        tl.store(loss_ptr + row, 0.0)
        if RETURN_ACC:
            tl.store(correct_ptr + row, 0)
        for col_start in range(0, vocab_size, BLOCK_V):
            cols = col_start + tl.arange(0, BLOCK_V)
            tl.store(logits_ptr + row_offset + cols, 0.0, mask=cols < vocab_size)
        return

    raw_target = tl.load(logits_ptr + row_offset + target).to(tl.float32)
    target_logit = softcap * tanh(raw_target * inv_softcap) if HAS_SOFTCAP else raw_target

    m_i = -float("inf")
    d_i = 0.0
    best_val = -float("inf")
    best_idx = 0

    for col_start in range(0, vocab_size, BLOCK_V):
        cols = col_start + tl.arange(0, BLOCK_V)
        mask = cols < vocab_size
        x = tl.load(logits_ptr + row_offset + cols, mask=mask, other=-float("inf")).to(tl.float32)
        if HAS_SOFTCAP:
            x = softcap * tanh(x * inv_softcap)
            x = tl.where(mask, x, -float("inf"))
        block_max = tl.max(x, axis=0)
        new_max = tl.maximum(m_i, block_max)
        # Avoid 0.0 * NaN when m_i == new_max == -inf on an empty tail.
        d_i = tl.where(d_i == 0.0, 0.0, d_i * tl.exp(m_i - new_max)) + tl.sum(tl.exp(x - new_max), axis=0)
        m_i = new_max
        if RETURN_ACC:
            block_argmax = col_start + tl.argmax(x, axis=0)
            better = block_max > best_val
            best_val = tl.where(better, block_max, best_val)
            best_idx = tl.where(better, block_argmax, best_idx)

    lse = m_i + tl.log(d_i)
    tl.store(loss_ptr + row, lse - target_logit)
    if RETURN_ACC:
        tl.store(correct_ptr + row, (best_idx == target).to(tl.int32))

    for col_start in range(0, vocab_size, BLOCK_V):
        cols = col_start + tl.arange(0, BLOCK_V)
        mask = cols < vocab_size
        x_raw = tl.load(logits_ptr + row_offset + cols, mask=mask, other=0.0).to(tl.float32)
        if HAS_SOFTCAP:
            t = tanh(x_raw * inv_softcap)
            prob = tl.exp(softcap * t - lse)
            grad = (prob - tl.where(cols == target, 1.0, 0.0)) * (1.0 - t * t)
        else:
            prob = tl.exp(x_raw - lse)
            grad = prob - tl.where(cols == target, 1.0, 0.0)
        tl.store(logits_ptr + row_offset + cols, grad, mask=mask)


def _chunk_ce_fwd_bwd_cuda(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    softcap: float | None,
    ignore_index: int,
    return_accuracy: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Overwrite ``logits`` in place with unscaled ``d_logits``; return per-row fp32 losses and match counts."""
    n_rows, vocab_size = logits.shape
    losses = torch.empty(n_rows, dtype=torch.float32, device=logits.device)
    correct = torch.empty(n_rows, dtype=torch.int32, device=logits.device) if return_accuracy else losses
    has_softcap = softcap is not None
    cap = float(softcap) if has_softcap else 0.0
    inv_cap = (1.0 / cap) if has_softcap else 0.0
    _chunk_ce_fwd_bwd_kernel[(n_rows,)](
        logits,
        targets,
        losses,
        correct,
        n_rows,
        vocab_size,
        logits.stride(0),
        cap,
        inv_cap,
        ignore_index,
        HAS_SOFTCAP=has_softcap,
        RETURN_ACC=return_accuracy,
        BLOCK_V=_BLOCK_V,
        num_warps=_NUM_WARPS,
    )
    return losses, (correct if return_accuracy else None)


def _chunk_ce_fwd_bwd_torch(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    softcap: float | None,
    ignore_index: int,
    return_accuracy: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Pure-torch equivalent of :func:`_chunk_ce_fwd_bwd_cuda` for CPU execution and unit tests."""
    raw = logits.float()
    if softcap is not None:
        t = torch.tanh(raw / softcap)
        capped = softcap * t
    else:
        t = None
        capped = raw
    valid = targets != ignore_index
    safe_targets = torch.where(valid, targets, torch.zeros_like(targets))
    log_probs = torch.log_softmax(capped, dim=-1)
    row_idx = torch.arange(logits.shape[0], device=logits.device)
    losses = torch.where(valid, -log_probs[row_idx, safe_targets], torch.zeros(logits.shape[0], device=logits.device))
    correct = ((capped.argmax(dim=-1) == targets) & valid).to(torch.int32) if return_accuracy else None

    probs = log_probs.exp()
    probs[row_idx, safe_targets] -= 1.0
    if t is not None:
        probs.mul_(1.0 - t * t)
    probs.mul_(valid.unsqueeze(-1).to(probs.dtype))
    logits.copy_(probs.to(logits.dtype))
    return losses, correct


def _resolve_inv_denom(num_items_in_batch, n_valid: int, device: torch.device) -> torch.Tensor:
    if num_items_in_batch is None:
        return torch.tensor(1.0 / n_valid, dtype=torch.float32, device=device)
    if isinstance(num_items_in_batch, torch.Tensor):
        denom = num_items_in_batch.to(device=device, dtype=torch.float32)
        return torch.where(denom > 0, 1.0 / denom, torch.zeros_like(denom))
    denom_val = float(num_items_in_batch)
    return torch.tensor(1.0 / denom_val if denom_val > 0 else 0.0, dtype=torch.float32, device=device)


class _CoarseChunkFusedLinearCE(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        targets: torch.Tensor,
        softcap: float | None,
        ignore_index: int,
        num_items_in_batch,
        chunk_rows: int,
        return_accuracy: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n_rows, hidden_dim = hidden.shape
        needs_hidden = ctx.needs_input_grad[0]
        needs_weight = ctx.needs_input_grad[1]
        valid_mask = targets != ignore_index
        valid_idx = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
        n_valid = valid_idx.numel()

        if n_valid == 0:
            zero_loss = torch.zeros((), dtype=torch.float32, device=hidden.device)
            zero_acc = torch.zeros((), dtype=torch.float32, device=hidden.device)
            ctx.save_for_backward(
                torch.zeros_like(hidden) if needs_hidden else None,
                torch.zeros_like(weight) if needs_weight else None,
            )
            return zero_loss, zero_acc

        all_valid = n_valid == n_rows
        active_hidden = hidden if all_valid else hidden.index_select(0, valid_idx)
        active_targets = targets if all_valid else targets.index_select(0, valid_idx)
        active_hidden = active_hidden.contiguous()
        active_targets = active_targets.contiguous()
        weight_c = weight.contiguous()
        weight_t = weight_c.T

        inv_denom = _resolve_inv_denom(num_items_in_batch, n_valid, hidden.device)
        effective_chunk = _plan_chunk_rows(
            n_valid,
            chunk_rows,
            weight_c.shape[0],
            hidden.element_size(),
            allow_single=chunk_rows == DEFAULT_FLCE_CHUNK_ROWS and weight.dtype != torch.float16,
        )
        num_chunks = (n_valid + effective_chunk - 1) // effective_chunk
        use_fp32_wgrad = needs_weight and (num_chunks > 1 or weight.dtype == torch.float16)

        d_active = (
            torch.empty((n_valid, hidden_dim), dtype=hidden.dtype, device=hidden.device) if needs_hidden else None
        )
        d_weight_fp32: torch.Tensor | None = None
        d_weight_direct: torch.Tensor | None = None
        logits_buf = torch.empty(
            (min(effective_chunk, n_valid), weight_c.shape[0]), dtype=hidden.dtype, device=hidden.device
        )

        loss_sum = torch.zeros((), dtype=torch.float32, device=hidden.device)
        correct_sum = torch.zeros((), dtype=torch.int64, device=hidden.device) if return_accuracy else None
        chunk_fn = _chunk_ce_fwd_bwd_cuda if hidden.is_cuda else _chunk_ce_fwd_bwd_torch

        for start in range(0, n_valid, effective_chunk):
            end = min(start + effective_chunk, n_valid)
            h_chunk = active_hidden[start:end]
            t_chunk = active_targets[start:end]

            # ``logits`` is overwritten in place with unscaled d_logits by ``chunk_fn``.
            logits = logits_buf[: end - start]
            torch.mm(h_chunk, weight_t, out=logits)
            chunk_losses, chunk_correct = chunk_fn(
                logits,
                t_chunk,
                softcap=softcap,
                ignore_index=ignore_index,
                return_accuracy=return_accuracy,
            )
            loss_sum.add_(chunk_losses.sum())
            if correct_sum is not None and chunk_correct is not None:
                correct_sum.add_(chunk_correct.sum(dtype=torch.int64))

            if d_active is not None:
                torch.mm(logits, weight_c, out=d_active[start:end])
            if use_fp32_wgrad:
                if d_weight_fp32 is None:
                    d_weight_fp32 = mm_fp32(logits.T, h_chunk)
                else:
                    mm_fp32(logits.T, h_chunk, out=d_weight_fp32)
            elif needs_weight:
                d_weight_direct = torch.mm(logits.T, h_chunk)
        del logits_buf

        loss = loss_sum * inv_denom
        token_accuracy = (
            correct_sum.to(torch.float32) / float(n_valid)
            if correct_sum is not None
            else torch.zeros((), dtype=torch.float32, device=hidden.device)
        )

        scale_dtype = inv_denom.to(hidden.dtype)
        if d_active is not None:
            d_active.mul_(scale_dtype)
            if all_valid:
                d_hidden: torch.Tensor | None = d_active
            else:
                d_hidden = torch.zeros_like(hidden)
                d_hidden.index_copy_(0, valid_idx, d_active)
        else:
            d_hidden = None

        if d_weight_fp32 is not None:
            d_weight_fp32.mul_(inv_denom)
            d_weight: torch.Tensor | None = d_weight_fp32.to(weight.dtype)
        elif d_weight_direct is not None:
            d_weight_direct.mul_(inv_denom.to(weight.dtype))
            d_weight = d_weight_direct
        else:
            d_weight = None

        ctx.save_for_backward(d_hidden, d_weight)
        return loss, token_accuracy

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_loss: torch.Tensor, _grad_acc: torch.Tensor | None):
        d_hidden, d_weight = ctx.saved_tensors
        if grad_loss is not None:
            if d_hidden is not None:
                d_hidden.mul_(grad_loss.to(d_hidden.dtype))
            if d_weight is not None:
                d_weight.mul_(grad_loss.to(d_weight.dtype))
        return d_hidden, d_weight, None, None, None, None, None, None


def coarse_chunk_fused_linear_cross_entropy(
    hidden_states: torch.Tensor,
    lm_head_weight: torch.Tensor,
    labels: torch.Tensor | None = None,
    *,
    shift_labels: torch.Tensor | None = None,
    softcap: float | None = None,
    ignore_index: int = LABEL_IGNORE_INDEX,
    num_items_in_batch=None,
    chunk_rows: int | None = None,
    return_token_accuracy: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Causal-LM fused linear cross-entropy over ``[B, S, H]`` hidden states and ``[V, H]`` weights. Matches
    ``ForCausalLMLoss``'s shift and ``num_items_in_batch`` normalization; returns ``(loss, token_accuracy)``."""
    if shift_labels is None:
        if labels is None:
            raise ValueError("Either labels or shift_labels must be provided.")
        shift_targets = torch.nn.functional.pad(labels, (0, 1), value=ignore_index)[..., 1:].reshape(-1)
    else:
        shift_targets = shift_labels.reshape(-1)

    flat_hidden = hidden_states.reshape(-1, hidden_states.shape[-1])
    if flat_hidden.shape[0] != shift_targets.shape[0]:
        raise ValueError(
            f"Flattened hidden_states rows ({flat_hidden.shape[0]}) do not match shifted targets "
            f"({shift_targets.shape[0]})."
        )

    flat_hidden, weight = to_autocast_dtype(flat_hidden, lm_head_weight)
    if flat_hidden.dtype != weight.dtype:
        flat_hidden = flat_hidden.to(weight.dtype)

    resolved_chunk = resolve_flce_chunk_rows() if chunk_rows is None else chunk_rows
    with torch.autocast(flat_hidden.device.type, enabled=False):
        loss, accuracy = _CoarseChunkFusedLinearCE.apply(
            flat_hidden,
            weight,
            shift_targets,
            softcap,
            ignore_index,
            num_items_in_batch,
            resolved_chunk,
            return_token_accuracy,
        )
    return loss, (accuracy if return_token_accuracy else None)


def warm_fused_linear_ce_kernels(
    *, dtype: torch.dtype, softcap: float | None, device: torch.device | None = None
) -> None:
    """Precompile the Triton chunk cross-entropy kernel for both accuracy modes on ``device``."""
    if device is None:
        if not torch.cuda.is_available():
            return
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
    logits = torch.zeros((1, 16), dtype=dtype, device=device)
    targets = torch.zeros((1,), dtype=torch.long, device=device)
    for return_acc in (False, True):
        _chunk_ce_fwd_bwd_cuda(
            logits, targets, softcap=softcap, ignore_index=LABEL_IGNORE_INDEX, return_accuracy=return_acc
        )
