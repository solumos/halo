"""Coarse-chunk fused linear cross-entropy with optional logit softcapping. Filters ignored tokens before the head
projection, computes softcapped softmax and in-place logit gradients in one Triton launch per chunk, and accumulates
weight gradients in fp32 across chunks without materializing a full ``[N, V]`` logits plane."""

from __future__ import annotations

import functools
import os
from typing import NamedTuple

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra.libdevice import tanh

from halo.env import env_int
from halo.hardware import device_sm_count
from halo.kernels.fp32_matmul import mm_fp32, to_autocast_dtype
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.triton_launch import launch_triton_kernel

# 3,072 rows x 262,144 vocab is 1.5 GiB in bf16 on 80 GiB GPUs; >=120 GiB GPUs (H200/B200/B300) promote to 10,240 rows
# (5.0 GiB), keeping 2048x5 completion batches in one chunk without the 2.95 GiB fp32 d_weight accumulator.
DEFAULT_FLCE_CHUNK_ROWS = 3072
_LARGE_VRAM_FLCE_CHUNK_ROWS = 10240
_LARGE_VRAM_LOGITS_BUDGET_BYTES = 5 * 2**30
_LARGE_VRAM_MIN_BYTES = 120 * 2**30
# Up to 5,632 rows (2.8 GiB in bf16 at 262k vocab) avoids allocating the 2.95 GB fp32 grad_weight accumulator when a
# default-chunk call fits in one chunk (lower peak memory than 2 chunks + fp32 accum and cuts 16 GB of HBM traffic).
_SINGLE_CHUNK_MAX_ROWS = 5632
_SINGLE_CHUNK_LOGITS_BUDGET_BYTES = int(2.8 * 2**30)
# Below this row count on CUDA (when not pre-compacted asynchronously before backbone forward), projecting all rows and
# masking ignored targets inside the CE kernel avoids a full-stream torch.nonzero GPU->CPU synchronization.
_NO_COMPACT_MAX_ROWS = 2048
# Async side-stream compaction before backbone forward pays off from 2048x1 (+1.8 ms on H200); 1024x1 stays
# uncompacted.
_PRECOMPACT_MIN_ROWS = 1025
_CHUNK_ALIGN = 128
_BLOCK_V = 8192
_NUM_WARPS = 16
# For large softcapped vocabs, 1 persistent CTA/SM with 32 warps keeps active rows hot in L2 for Pass 2.
_PERSIST_SOFTCAP_MIN_VOCAB = 65536
_PERSIST_SOFTCAP_WARPS = 32
_SCALE_BLOCK = 4096
_SCALE_MAX_CTAS = 4096
_COMPACT_BLOCK = 1024
_COMPACT_RING_SLOTS = 4
_LOG2E = tl.constexpr(1.4426950408889634)

_compact_streams: dict[int, torch.cuda.Stream] = {}
_compact_host_rings: dict[int, tuple[list[torch.Tensor], int]] = {}


class PrecompactedLabels(NamedTuple):
    """Async side-stream compaction handle prepared before backbone forward to avoid end-of-forward sync stalls."""

    target_flat: torch.Tensor
    valid_idx_buf: torch.Tensor
    n_valid_host: torch.Tensor
    done_event: torch.cuda.Event
    n_rows: int
    ignore_index: int


def _get_compact_stream_and_host_slot(device: torch.device) -> tuple[torch.cuda.Stream, torch.Tensor]:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    stream = _compact_streams.get(idx)
    if stream is None:
        stream = torch.cuda.Stream(device=idx)
        _compact_streams[idx] = stream
    ring_entry = _compact_host_rings.get(idx)
    if ring_entry is None:
        slots = [torch.zeros(1, dtype=torch.int64, pin_memory=True) for _ in range(_COMPACT_RING_SLOTS)]
        cursor = 0
    else:
        slots, cursor = ring_entry
    slot = slots[cursor]
    _compact_host_rings[idx] = (slots, (cursor + 1) % _COMPACT_RING_SLOTS)
    return stream, slot


@triton.jit(do_not_specialize=["n_rows"])
def _scatter_valid_indices_kernel(
    valid_mask_ptr,
    pos_ptr,
    out_idx_ptr,
    n_rows,
    BLOCK: tl.constexpr,
):
    """Write ascending indices of non-ignored rows using their inclusive prefix sum ``pos_ptr``."""
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    in_bounds = offs < n_rows
    is_valid = tl.load(valid_mask_ptr + offs, mask=in_bounds, other=0) != 0
    active = in_bounds & is_valid
    dst = tl.load(pos_ptr + offs, mask=active, other=1) - 1
    tl.store(out_idx_ptr + dst, offs, mask=active)


def build_label_compaction(
    *,
    labels: torch.Tensor | None,
    shift_labels: torch.Tensor | None,
    ignore_index: int = LABEL_IGNORE_INDEX,
) -> PrecompactedLabels | None:
    """Launch non-blocking side-stream compaction of non-ignored target indices before backbone forward."""
    src = shift_labels if shift_labels is not None else labels
    if src is None or not src.is_cuda or src.numel() < _PRECOMPACT_MIN_ROWS:
        return None
    device = src.device
    current = torch.cuda.current_stream(device)
    side, n_valid_host = _get_compact_stream_and_host_slot(device)
    side.wait_stream(current)
    src.record_stream(side)
    done_event = torch.cuda.Event()
    with torch.cuda.stream(side):
        if shift_labels is None:
            target_flat = torch.nn.functional.pad(src, (0, 1), value=ignore_index)[..., 1:].reshape(-1).contiguous()
        else:
            target_flat = src.reshape(-1).contiguous()
        n_rows = target_flat.numel()
        valid_mask = target_flat != ignore_index
        pos = valid_mask.cumsum(0, dtype=torch.int64)
        valid_idx_buf = torch.empty(n_rows, dtype=torch.int64, device=device)
        launch_triton_kernel(
            _scatter_valid_indices_kernel,
            (triton.cdiv(n_rows, _COMPACT_BLOCK),),
            (valid_mask, pos, valid_idx_buf, n_rows),
            constexprs=(("BLOCK", _COMPACT_BLOCK),),
            num_warps=4,
        )
        n_valid_host.copy_(pos[-1:], non_blocking=True)
        done_event.record(side)
    return PrecompactedLabels(
        target_flat=target_flat,
        valid_idx_buf=valid_idx_buf,
        n_valid_host=n_valid_host,
        done_event=done_event,
        n_rows=n_rows,
        ignore_index=ignore_index,
    )


def _plan_chunk_rows(
    n_valid: int,
    max_chunk_rows: int,
    vocab_size: int,
    elem_bytes: int,
    allow_single: bool,
    *,
    cap_large_vram_budget: bool = False,
) -> int:
    if cap_large_vram_budget and vocab_size > 0 and elem_bytes > 0:
        budget_rows = _LARGE_VRAM_LOGITS_BUDGET_BYTES // (vocab_size * elem_bytes)
        if budget_rows >= _CHUNK_ALIGN:
            budget_rows = (budget_rows // _CHUNK_ALIGN) * _CHUNK_ALIGN
        max_chunk_rows = min(max_chunk_rows, max(budget_rows, _CHUNK_ALIGN))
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


@functools.cache
def _device_total_memory_bytes(device_index: int) -> int:
    return int(torch.cuda.get_device_properties(device_index).total_memory)


def resolve_flce_chunk_rows(device: torch.device | None = None) -> int:
    """Maximum supervised rows projected per chunk, read at call time so env overrides take effect."""
    override = env_int("HALO_FLCE_CHUNK_ROWS", None)
    if override is not None and override >= 1:
        return override
    if device is not None and device.type == "cuda":
        idx = device.index if device.index is not None else torch.cuda.current_device()
        if _device_total_memory_bytes(idx) >= _LARGE_VRAM_MIN_BYTES:
            return _LARGE_VRAM_FLCE_CHUNK_ROWS
    return DEFAULT_FLCE_CHUNK_ROWS


@triton.jit
def _tanh_approx(x):
    """Single-instruction SM90/SM100 hardware ``tanh.approx.f32`` (~2e-7 fp32 error, <1e-9 bf16 grad delta)."""
    return tl.inline_asm_elementwise("tanh.approx.f32 $0, $1;", "=f,f", [x], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit(do_not_specialize=["n_rows", "vocab_size", "stride_row", "ignore_index", "n_ctas"])
def _chunk_ce_fwd_bwd_kernel(
    logits_ptr,
    targets_ptr,
    loss_ptr,
    correct_ptr,
    grad_scale_ptr,
    n_rows,
    vocab_size,
    stride_row,
    softcap,
    inv_softcap,
    ignore_index,
    n_ctas,
    HAS_SOFTCAP: tl.constexpr,
    USE_FAST_TANH: tl.constexpr,
    RETURN_ACC: tl.constexpr,
    APPLY_GRAD_SCALE: tl.constexpr,
    EVEN_V: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    while row < n_rows:
        target = tl.load(targets_ptr + row).to(tl.int64)
        row_offset = row * stride_row
        if EVEN_V:
            row_offset = tl.multiple_of(row_offset, 8)

        if target == ignore_index:
            tl.store(loss_ptr + row, 0.0)
            if RETURN_ACC:
                tl.store(correct_ptr + row, 0)
            for col_start in range(0, vocab_size, BLOCK_V):
                cols = col_start + tl.arange(0, BLOCK_V)
                if EVEN_V:
                    tl.store(logits_ptr + row_offset + cols, 0.0, eviction_policy="evict_first")
                else:
                    tl.store(
                        logits_ptr + row_offset + cols, 0.0, mask=cols < vocab_size, eviction_policy="evict_first"
                    )
        else:
            raw_target = tl.load(logits_ptr + row_offset + target).to(tl.float32)
            if HAS_SOFTCAP:
                t_tgt = _tanh_approx(raw_target * inv_softcap) if USE_FAST_TANH else tanh(raw_target * inv_softcap)
                target_logit = softcap * t_tgt
            else:
                target_logit = raw_target

            m_i = -float("inf")
            d_i = 0.0
            if RETURN_ACC:
                # A NaN target logit fails every comparison below; mark it beaten so accuracy stays 0.
                y_beaten = tl.where(target_logit != target_logit, 1, 0).to(tl.int32)

            for col_start in range(0, vocab_size, BLOCK_V):
                cols = col_start + tl.arange(0, BLOCK_V)
                # Retain logits in L2 for Pass 2 rather than evicting them immediately.
                if EVEN_V:
                    x = tl.load(logits_ptr + row_offset + cols, eviction_policy="evict_last").to(tl.float32)
                    if HAS_SOFTCAP:
                        x = softcap * (_tanh_approx(x * inv_softcap) if USE_FAST_TANH else tanh(x * inv_softcap))
                else:
                    mask = cols < vocab_size
                    x = tl.load(
                        logits_ptr + row_offset + cols, mask=mask, other=-float("inf"), eviction_policy="evict_last"
                    ).to(tl.float32)
                    if HAS_SOFTCAP:
                        x = softcap * (_tanh_approx(x * inv_softcap) if USE_FAST_TANH else tanh(x * inv_softcap))
                        x = tl.where(mask, x, -float("inf"))
                block_max = tl.max(x, axis=0)
                if RETURN_ACC:
                    if (block_max > target_logit) | ((block_max == target_logit) & (col_start + BLOCK_V <= target)):
                        y_beaten = tl.full((), 1, dtype=tl.int32)
                    elif (block_max == target_logit) & (col_start < target):
                        tie_left = tl.max(tl.where(cols < target, x, -float("inf")), axis=0)
                        y_beaten = tl.where(tie_left >= target_logit, 1, y_beaten)
                new_max = tl.maximum(m_i, block_max)
                m2_new = new_max * _LOG2E
                # Avoid 0.0 * NaN when m_i == new_max == -inf on an empty tail.
                d_i = tl.where(d_i == 0.0, 0.0, d_i * tl.exp2((m_i - new_max) * _LOG2E)) + tl.sum(
                    tl.exp2(tl.fma(x, _LOG2E, -m2_new)), axis=0
                )
                m_i = new_max

            lse = m_i + tl.log(d_i)
            tl.store(loss_ptr + row, lse - target_logit)
            if RETURN_ACC:
                tl.store(correct_ptr + row, (y_beaten == 0).to(tl.int32))

            grad_scale = tl.load(grad_scale_ptr).to(tl.float32) if APPLY_GRAD_SCALE else 1.0
            lse2 = lse * _LOG2E
            for col_start in range(0, vocab_size, BLOCK_V):
                cols = col_start + tl.arange(0, BLOCK_V)
                if EVEN_V:
                    x_raw = tl.load(logits_ptr + row_offset + cols, eviction_policy="evict_first").to(tl.float32)
                else:
                    mask = cols < vocab_size
                    x_raw = tl.load(
                        logits_ptr + row_offset + cols, mask=mask, other=0.0, eviction_policy="evict_first"
                    ).to(tl.float32)
                has_target = (target >= col_start) & (target < col_start + BLOCK_V)
                if HAS_SOFTCAP:
                    t = _tanh_approx(x_raw * inv_softcap) if USE_FAST_TANH else tanh(x_raw * inv_softcap)
                    prob = tl.exp2(tl.fma(softcap * t, _LOG2E, -lse2))
                    if has_target:
                        prob = prob - tl.where(cols == target, 1.0, 0.0)
                    grad = prob * (1.0 - t * t)
                else:
                    grad = tl.exp2(tl.fma(x_raw, _LOG2E, -lse2))
                    if has_target:
                        grad = grad - tl.where(cols == target, 1.0, 0.0)
                if APPLY_GRAD_SCALE:
                    grad = grad * grad_scale
                if EVEN_V:
                    tl.store(logits_ptr + row_offset + cols, grad, eviction_policy="evict_first")
                else:
                    tl.store(logits_ptr + row_offset + cols, grad, mask=mask, eviction_policy="evict_first")
        row += n_ctas


@triton.jit(do_not_specialize=["n_elements", "stride"])
def _scale_cast_kernel(src_ptr, scale_ptr, dst_ptr, n_elements, stride, BLOCK_SIZE: tl.constexpr):
    """Single-pass fp32 scale and cast to storage dtype, cutting multi-chunk d_weight HBM traffic in half."""
    pid = tl.program_id(0).to(tl.int64)
    scale = tl.load(scale_ptr).to(tl.float32)
    out_ty = dst_ptr.dtype.element_ty
    base = pid * BLOCK_SIZE
    while base < n_elements:
        offs = base + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        val = tl.load(src_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        tl.store(dst_ptr + offs, (val * scale).to(out_ty), mask=mask, eviction_policy="evict_first")
        base += stride


@triton.jit(do_not_specialize=["n_elements", "stride"])
def _scale_if_not_one_kernel(data_ptr, scale_ptr, n_elements, stride, BLOCK_SIZE: tl.constexpr):
    """In-place scale guarded on device so unit ``grad_loss`` skips the full-weight HBM pass with zero host sync."""
    out_ty = data_ptr.dtype.element_ty
    scale = tl.load(scale_ptr).to(out_ty).to(tl.float32)
    if scale == 1.0:
        return
    pid = tl.program_id(0).to(tl.int64)
    base = pid * BLOCK_SIZE
    while base < n_elements:
        offs = base + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        val = tl.load(data_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        tl.store(data_ptr + offs, (val * scale).to(out_ty), mask=mask, eviction_policy="evict_first")
        base += stride


def _scale_cast_fp32(src: torch.Tensor, scale: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    if not src.is_cuda:
        return (src * scale).to(out_dtype)
    src_c = src.contiguous()
    dst = torch.empty(src_c.shape, dtype=out_dtype, device=src_c.device)
    n_elements = src_c.numel()
    if n_elements > 0:
        n_ctas = min(triton.cdiv(n_elements, _SCALE_BLOCK), _SCALE_MAX_CTAS)
        launch_triton_kernel(
            _scale_cast_kernel,
            (n_ctas,),
            (src_c, scale, dst, n_elements, n_ctas * _SCALE_BLOCK),
            constexprs=(("BLOCK_SIZE", _SCALE_BLOCK),),
            num_warps=8,
        )
    return dst


def _scale_in_place_if_not_one(tensor: torch.Tensor, scale: torch.Tensor) -> None:
    if not tensor.is_cuda or not tensor.is_contiguous():
        tensor.mul_(scale.to(tensor.dtype))
        return
    n_elements = tensor.numel()
    if n_elements == 0:
        return
    n_ctas = min(triton.cdiv(n_elements, _SCALE_BLOCK), _SCALE_MAX_CTAS)
    launch_triton_kernel(
        _scale_if_not_one_kernel,
        (n_ctas,),
        (tensor, scale, n_elements, n_ctas * _SCALE_BLOCK),
        constexprs=(("BLOCK_SIZE", _SCALE_BLOCK),),
        num_warps=8,
    )


def _chunk_ce_fwd_bwd_cuda(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    softcap: float | None,
    ignore_index: int,
    return_accuracy: bool,
    grad_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Overwrite ``logits`` in place with ``d_logits`` (scaled by ``grad_scale`` when given); return per-row fp32
    losses and match counts."""
    n_rows, vocab_size = logits.shape
    losses = torch.empty(n_rows, dtype=torch.float32, device=logits.device)
    correct = torch.empty(n_rows, dtype=torch.int32, device=logits.device) if return_accuracy else losses
    if n_rows == 0:
        return losses, (correct if return_accuracy else None)
    has_softcap = softcap is not None
    cap = float(softcap) if has_softcap else 0.0
    inv_cap = (1.0 / cap) if has_softcap else 0.0
    apply_scale = grad_scale is not None
    persist_softcap = has_softcap and vocab_size >= _PERSIST_SOFTCAP_MIN_VOCAB
    if persist_softcap:
        dev_idx = logits.device.index if logits.device.index is not None else torch.cuda.current_device()
        n_ctas = min(n_rows, device_sm_count(dev_idx))
        num_warps = _PERSIST_SOFTCAP_WARPS
        use_fast_tanh = os.environ.get("TRITON_INTERPRET") != "1"
    else:
        n_ctas = n_rows
        num_warps = _NUM_WARPS
        use_fast_tanh = False
    launch_triton_kernel(
        _chunk_ce_fwd_bwd_kernel,
        (n_ctas,),
        (
            logits,
            targets,
            losses,
            correct,
            grad_scale if apply_scale else losses,
            n_rows,
            vocab_size,
            logits.stride(0),
            cap,
            inv_cap,
            ignore_index,
            n_ctas,
        ),
        constexprs=(
            ("HAS_SOFTCAP", has_softcap),
            ("USE_FAST_TANH", use_fast_tanh),
            ("RETURN_ACC", return_accuracy),
            ("APPLY_GRAD_SCALE", apply_scale),
            ("EVEN_V", vocab_size % _BLOCK_V == 0 and logits.stride(0) % 8 == 0),
            ("BLOCK_V", _BLOCK_V),
        ),
        num_warps=num_warps,
    )
    return losses, (correct if return_accuracy else None)


def _chunk_ce_fwd_bwd_torch(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    softcap: float | None,
    ignore_index: int,
    return_accuracy: bool,
    grad_scale: torch.Tensor | None = None,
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
    if grad_scale is not None:
        probs.mul_(grad_scale.to(probs.dtype))
    logits.copy_(probs.to(logits.dtype))
    return losses, correct


def _resolve_inv_denom(num_items_in_batch, n_valid: int | torch.Tensor, device: torch.device) -> torch.Tensor:
    if num_items_in_batch is None:
        if isinstance(n_valid, torch.Tensor):
            denom = n_valid.to(device=device, dtype=torch.float32)
            return torch.where(denom > 0, 1.0 / denom, torch.zeros_like(denom))
        return torch.tensor(1.0 / n_valid if n_valid > 0 else 0.0, dtype=torch.float32, device=device)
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
        precompacted: PrecompactedLabels | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n_rows, hidden_dim = hidden.shape
        needs_hidden = ctx.needs_input_grad[0]
        needs_weight = ctx.needs_input_grad[1]
        if n_rows == 0:
            zero_loss = torch.zeros((), dtype=torch.float32, device=hidden.device)
            zero_acc = torch.zeros((), dtype=torch.float32, device=hidden.device)
            ctx.save_for_backward(
                torch.zeros_like(hidden) if needs_hidden else None,
                torch.zeros_like(weight) if needs_weight else None,
            )
            return zero_loss, zero_acc

        use_precompacted = (
            precompacted is not None
            and hidden.is_cuda
            and precompacted.n_rows == n_rows
            and precompacted.ignore_index == ignore_index
            and precompacted.target_flat.device == hidden.device
        )
        if use_precompacted:
            assert precompacted is not None
            precompacted.done_event.synchronize()
            current = torch.cuda.current_stream(hidden.device)
            current.wait_event(precompacted.done_event)
            precompacted.target_flat.record_stream(current)
            precompacted.valid_idx_buf.record_stream(current)
            n_valid = int(precompacted.n_valid_host[0].item())
            if n_valid == 0:
                zero_loss = torch.zeros((), dtype=torch.float32, device=hidden.device)
                zero_acc = torch.zeros((), dtype=torch.float32, device=hidden.device)
                ctx.save_for_backward(
                    torch.zeros_like(hidden) if needs_hidden else None,
                    torch.zeros_like(weight) if needs_weight else None,
                )
                return zero_loss, zero_acc
            valid_idx = precompacted.valid_idx_buf[:n_valid]
            all_valid = n_valid == n_rows
            n_active = n_valid
            n_valid_for_denom: int | torch.Tensor = n_valid
            active_hidden = (hidden if all_valid else hidden.index_select(0, valid_idx)).contiguous()
            active_targets = (
                precompacted.target_flat if all_valid else precompacted.target_flat.index_select(0, valid_idx)
            ).contiguous()
        elif hidden.is_cuda and n_rows <= _NO_COMPACT_MAX_ROWS:
            valid_mask = targets != ignore_index
            valid_idx = None
            all_valid = True
            n_active = n_rows
            n_valid_for_denom = valid_mask.sum(dtype=torch.int64)
            active_hidden = hidden.contiguous()
            active_targets = targets.contiguous()
        else:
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
            n_active = n_valid
            n_valid_for_denom = n_valid
            active_hidden = (hidden if all_valid else hidden.index_select(0, valid_idx)).contiguous()
            active_targets = (targets if all_valid else targets.index_select(0, valid_idx)).contiguous()

        weight_c = weight.contiguous()
        weight_t = weight_c.T

        inv_denom = _resolve_inv_denom(num_items_in_batch, n_valid_for_denom, hidden.device)
        effective_chunk = _plan_chunk_rows(
            n_active,
            chunk_rows,
            weight_c.shape[0],
            hidden.element_size(),
            allow_single=chunk_rows == DEFAULT_FLCE_CHUNK_ROWS and weight.dtype != torch.float16,
            cap_large_vram_budget=chunk_rows == _LARGE_VRAM_FLCE_CHUNK_ROWS,
        )
        num_chunks = (n_active + effective_chunk - 1) // effective_chunk
        use_fp32_wgrad = needs_weight and (num_chunks > 1 or weight.dtype == torch.float16)
        fold_inv_denom = hidden.is_cuda and not use_fp32_wgrad and hidden.dtype == torch.bfloat16

        d_active = (
            torch.empty((n_active, hidden_dim), dtype=hidden.dtype, device=hidden.device) if needs_hidden else None
        )
        d_weight_fp32: torch.Tensor | None = None
        d_weight_direct: torch.Tensor | None = None
        logits_buf = torch.empty(
            (min(effective_chunk, n_active), weight_c.shape[0]), dtype=hidden.dtype, device=hidden.device
        )

        loss_sum: torch.Tensor | None = None
        correct_sum: torch.Tensor | None = None
        chunk_fn = _chunk_ce_fwd_bwd_cuda if hidden.is_cuda else _chunk_ce_fwd_bwd_torch

        for start in range(0, n_active, effective_chunk):
            end = min(start + effective_chunk, n_active)
            h_chunk = active_hidden[start:end]
            t_chunk = active_targets[start:end]

            # ``logits`` is overwritten in place with d_logits by ``chunk_fn``.
            logits = logits_buf[: end - start]
            torch.mm(h_chunk, weight_t, out=logits)
            chunk_losses, chunk_correct = chunk_fn(
                logits,
                t_chunk,
                softcap=softcap,
                ignore_index=ignore_index,
                return_accuracy=return_accuracy,
                grad_scale=inv_denom if fold_inv_denom else None,
            )
            chunk_loss_total = chunk_losses.sum()
            if loss_sum is None:
                loss_sum = chunk_loss_total
            else:
                loss_sum.add_(chunk_loss_total)
            if return_accuracy and chunk_correct is not None:
                chunk_correct_total = chunk_correct.sum(dtype=torch.int64)
                if correct_sum is None:
                    correct_sum = chunk_correct_total
                else:
                    correct_sum.add_(chunk_correct_total)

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

        assert loss_sum is not None
        loss = loss_sum * inv_denom
        if correct_sum is None:
            token_accuracy = torch.zeros((), dtype=torch.float32, device=hidden.device)
        elif isinstance(n_valid_for_denom, torch.Tensor):
            valid_f = n_valid_for_denom.to(torch.float32)
            token_accuracy = torch.where(
                n_valid_for_denom > 0,
                correct_sum.to(torch.float32) / valid_f.clamp(min=1.0),
                torch.zeros((), dtype=torch.float32, device=hidden.device),
            )
        else:
            token_accuracy = correct_sum.to(torch.float32) / float(n_valid_for_denom)

        if d_active is not None:
            if not fold_inv_denom:
                d_active.mul_(inv_denom.to(hidden.dtype))
            if all_valid:
                d_hidden: torch.Tensor | None = d_active
            else:
                assert valid_idx is not None
                d_hidden = torch.zeros_like(hidden)
                d_hidden.index_copy_(0, valid_idx, d_active)
        else:
            d_hidden = None

        if d_weight_fp32 is not None:
            d_weight: torch.Tensor | None = _scale_cast_fp32(d_weight_fp32, inv_denom, weight.dtype)
            del d_weight_fp32
        elif d_weight_direct is not None:
            if not fold_inv_denom:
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
                _scale_in_place_if_not_one(d_hidden, grad_loss)
            if d_weight is not None:
                _scale_in_place_if_not_one(d_weight, grad_loss)
        return d_hidden, d_weight, None, None, None, None, None, None, None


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
    precompacted: PrecompactedLabels | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Causal-LM fused linear cross-entropy over ``[B, S, H]`` hidden states and ``[V, H]`` weights. Matches
    ``ForCausalLMLoss``'s shift and ``num_items_in_batch`` normalization; returns ``(loss, token_accuracy)``."""
    flat_hidden = hidden_states.reshape(-1, hidden_states.shape[-1])
    if (
        precompacted is not None
        and flat_hidden.is_cuda
        and precompacted.n_rows == flat_hidden.shape[0]
        and precompacted.ignore_index == ignore_index
        and precompacted.target_flat.device == flat_hidden.device
    ):
        shift_targets = precompacted.target_flat
    else:
        precompacted = None
        if shift_labels is None:
            if labels is None:
                raise ValueError("Either labels or shift_labels must be provided.")
            shift_targets = torch.nn.functional.pad(labels, (0, 1), value=ignore_index)[..., 1:].reshape(-1)
        else:
            shift_targets = shift_labels.reshape(-1)
        if flat_hidden.shape[0] != shift_targets.shape[0]:
            raise ValueError(
                f"Flattened hidden_states rows ({flat_hidden.shape[0]}) do not match shifted targets "
                f"({shift_targets.shape[0]})."
            )

    flat_hidden, weight = to_autocast_dtype(flat_hidden, lm_head_weight)
    if flat_hidden.dtype != weight.dtype:
        flat_hidden = flat_hidden.to(weight.dtype)

    resolved_chunk = resolve_flce_chunk_rows(flat_hidden.device) if chunk_rows is None else chunk_rows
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
            precompacted,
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
    targets = torch.zeros((1,), dtype=torch.long, device=device)
    unit = torch.ones((), dtype=torch.float32, device=device)
    vocabs = (16, _BLOCK_V, _PERSIST_SOFTCAP_MIN_VOCAB) if softcap is not None else (16, _BLOCK_V)
    for vocab in vocabs:
        logits = torch.zeros((1, vocab), dtype=dtype, device=device)
        for return_acc in (False, True):
            for scale_arg in (None, unit):
                _chunk_ce_fwd_bwd_cuda(
                    logits,
                    targets,
                    softcap=softcap,
                    ignore_index=LABEL_IGNORE_INDEX,
                    return_accuracy=return_acc,
                    grad_scale=scale_arg,
                )
    precomp = build_label_compaction(
        labels=torch.zeros((1, _PRECOMPACT_MIN_ROWS), dtype=torch.long, device=device), shift_labels=None
    )
    if precomp is not None:
        precomp.done_event.synchronize()
    _scale_cast_fp32(torch.zeros((16,), dtype=torch.float32, device=device), unit, dtype)
    _scale_in_place_if_not_one(torch.zeros((16,), dtype=dtype, device=device), unit)
