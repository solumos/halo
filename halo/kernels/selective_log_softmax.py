"""Fused 1-pass online-softmax Triton ``selective_log_softmax`` for full-logits GRPO: avoids allocating or saving a
``[B, T, V]`` log-softmax plane, supports non-contiguous ``logits[:, :-1, :]`` views directly, skips known zero-padded
rows in O(1) during forward, and skips logit reads / ``exp2`` on zero-gradient padding rows in backward."""

from __future__ import annotations

import contextlib
import inspect
import math
import threading
import weakref
from collections.abc import Callable, Iterator
from contextvars import ContextVar
from dataclasses import dataclass

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from torch.utils import _pytree as torch_pytree

from halo.env import env_flag
from halo.kernels.triton_launch import launch_triton_kernel, try_direct_launch

_BLOCK_SIZE = 4096
_NUM_WARPS = 8
_LOG2E = tl.constexpr(1.4426950408889634)
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_LIVE_BWD_MAX_RATIO = 0.95
_LIVE_BWD_VRAM_MARGIN_BYTES = 2 * 1024 * 1024 * 1024

# Single-slot per-thread registry mapping the most recent zero-padded scattered logits tensor to its [B, L] active mask.
_zero_padded_logits = threading.local()
_compact_full_logits_enabled: ContextVar[bool] = ContextVar("_halo_compact_full_logits", default=False)


def uses_fused_selective_log_softmax() -> bool:
    """Whether the fused Triton ``selective_log_softmax`` path is active."""
    return env_flag("HALO_FUSED_SELECTIVE_LOG_SOFTMAX", True)


def is_compact_full_logits_enabled() -> bool:
    """Whether the enclosing trainer scope accepts zero-scatter compact full-logits tensors."""
    return _compact_full_logits_enabled.get() and uses_fused_selective_log_softmax()


@contextlib.contextmanager
def scoped_compact_full_logits() -> Iterator[None]:
    """Allow causal LM head wrappers inside this scope to return zero-scatter :class:`_CompactLogits` views for
    padded full-logits batches instead of materializing a full ``[B, L, V]`` zero-padded tensor."""
    token = _compact_full_logits_enabled.set(True)
    try:
        yield
    finally:
        _compact_full_logits_enabled.reset(token)


def register_zero_padded_logits(logits: torch.Tensor, active_mask_2d: torch.Tensor) -> None:
    """Record that inactive positions (``~active_mask_2d``) of ``logits`` (``[B, L, V]``) are identically zero so a
    subsequent ``fused_selective_log_softmax`` on ``logits`` or any sequence slice skips reading those rows."""
    if logits.ndim != 3 or active_mask_2d.ndim != 2 or active_mask_2d.shape != logits.shape[:2]:
        return
    if not logits.is_cuda or active_mask_2d.device != logits.device or logits.stride(-1) != 1:
        return
    # Weakref the root storage owner (not a transient .view() wrapper) so downstream slices like
    # ``logits = logits[:, :-1, :]`` that drop the wrapper keep the owner alive through ``._base``.
    owner = logits._base if logits._base is not None else logits
    _zero_padded_logits.entry = (
        weakref.ref(owner),
        logits.untyped_storage().data_ptr(),
        owner._version,
        logits.storage_offset(),
        tuple(logits.shape),
        tuple(logits.stride()),
        logits.device,
        logits.dtype,
        active_mask_2d,
    )


def _resolve_active_mask(logits: torch.Tensor) -> torch.Tensor | None:
    """Return the aligned ``[B, T]`` bool active-row mask when ``logits`` is an unmodified view of a registered
    zero-padded logits tensor, else ``None``."""
    entry = getattr(_zero_padded_logits, "entry", None)
    if entry is None or logits.ndim != 3:
        return None
    ref, ptr, ver, base_off, base_shape, base_stride, base_dev, base_dtype, active_mask = entry
    base = ref()
    if (
        base is None
        or base._version != ver
        or logits._version != ver
        or logits.device != base_dev
        or logits.dtype != base_dtype
        or logits.untyped_storage().data_ptr() != ptr
        or logits.shape[0] != base_shape[0]
        or logits.shape[2] != base_shape[2]
        or tuple(logits.stride()) != base_stride
    ):
        return None
    stride_t = base_stride[1]
    if stride_t <= 0:
        return None
    off_delta = logits.storage_offset() - base_off
    if off_delta < 0 or off_delta % stride_t != 0:
        return None
    t_start = off_delta // stride_t
    t_end = t_start + logits.shape[1]
    if t_end > base_shape[1]:
        return None
    return active_mask[:, t_start:t_end]


@triton.jit
def _fast_tanh(x):
    return tl.inline_asm_elementwise(
        "tanh.approx.f32 $0, $1;",
        "=f,f",
        args=[x.to(tl.float32)],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit(
    do_not_specialize=[
        "seq_len",
        "stride_b",
        "stride_t",
        "vocab_size",
        "full_end",
        "log_vocab",
        "inv_scale_cap",
        "softcap",
    ]
)
def _selective_log_softmax_fwd_kernel(
    logits_ptr,
    index_ptr,
    row_mask_ptr,
    active_mask_ptr,
    out_ptr,
    lse_ptr,
    seq_len,
    stride_b,
    stride_t,
    vocab_size,
    full_end,
    log_vocab,
    inv_scale_cap,
    softcap,
    HAS_ROW_MASK: tl.constexpr,
    HAS_ACTIVE_MASK: tl.constexpr,
    HAS_SOFTCAP: tl.constexpr,
    BOUNDED_SOFTCAP: tl.constexpr,
    WRITE_LSE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    out_dtype = out_ptr.dtype.element_ty
    if HAS_ROW_MASK:  # noqa: SIM102
        if tl.load(row_mask_ptr + row) == 0:
            tl.store(out_ptr + row, tl.full((), 0.0, out_dtype))
            if WRITE_LSE:
                tl.store(lse_ptr + row, 0.0)
            return
    if HAS_ACTIVE_MASK:  # noqa: SIM102
        if tl.load(active_mask_ptr + row) == 0:
            neg_lv = tl.full((), 0.0, tl.float32) - log_vocab
            tl.store(out_ptr + row, neg_lv.to(out_dtype))
            if WRITE_LSE:
                tl.store(lse_ptr + row, log_vocab)
            return

    b = row // seq_len
    t = row % seq_len
    row_ptr = logits_ptr + b * stride_b + t * stride_t
    offs = tl.arange(0, BLOCK)
    if BOUNDED_SOFTCAP:
        # |softcap * tanh(z)| <= 60 -> exp2(z * log2(e)) sum over <= 2^20 cols stays strictly normal in fp32,
        # collapsing 100 cross-warp max/sum reductions per row down to 1 single tl.sum after the loop.
        softcap_log2 = softcap * _LOG2E
        d_vec = tl.zeros((BLOCK,), dtype=tl.float32)
        for col in range(0, full_end, BLOCK):
            z = tl.load(row_ptr + col + offs, eviction_policy="evict_first").to(tl.float32)
            d_vec += tl.math.exp2(softcap_log2 * _fast_tanh(z * inv_scale_cap))
        if full_end < vocab_size:
            mask = (full_end + offs) < vocab_size
            z_raw = tl.load(row_ptr + full_end + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
            d_vec += tl.where(mask, tl.math.exp2(softcap_log2 * _fast_tanh(z_raw * inv_scale_cap)), 0.0)
        lse = tl.log(tl.sum(d_vec, axis=0))
    else:
        m = tl.full((), -float("inf"), tl.float32)
        d = tl.full((), 0.0, tl.float32)
        for col in range(0, full_end, BLOCK):
            z = tl.load(row_ptr + col + offs, eviction_policy="evict_first").to(tl.float32)
            if HAS_SOFTCAP:
                z = softcap * _fast_tanh(z * inv_scale_cap)
            m_cur = tl.max(z, axis=0)
            m_new = tl.maximum(m, m_cur)
            scale = tl.where(m == m_new, 1.0, tl.math.exp2((m - m_new) * _LOG2E))
            z_shift = tl.where(m_new == -float("inf"), -float("inf"), z - m_new)
            d = d * scale + tl.sum(tl.math.exp2(z_shift * _LOG2E), axis=0)
            m = m_new
        if full_end < vocab_size:
            mask = (full_end + offs) < vocab_size
            if HAS_SOFTCAP:
                z_raw = tl.load(row_ptr + full_end + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(
                    tl.float32
                )
                z = tl.where(mask, softcap * _fast_tanh(z_raw * inv_scale_cap), -float("inf"))
            else:
                z = tl.load(
                    row_ptr + full_end + offs, mask=mask, other=-float("inf"), eviction_policy="evict_first"
                ).to(tl.float32)
            m_cur = tl.max(z, axis=0)
            m_new = tl.maximum(m, m_cur)
            scale = tl.where(m == m_new, 1.0, tl.math.exp2((m - m_new) * _LOG2E))
            z_shift = tl.where(m_new == -float("inf"), -float("inf"), z - m_new)
            d = d * scale + tl.sum(tl.math.exp2(z_shift * _LOG2E), axis=0)
            m = m_new
        lse = m + tl.log(d)
    y = tl.load(index_ptr + row).to(tl.int64)
    y_ok = (y >= 0) & (y < vocab_size)
    z_y = tl.load(row_ptr + y, mask=y_ok, other=0.0).to(tl.float32)
    if HAS_SOFTCAP:
        z_y = softcap * _fast_tanh(z_y * inv_scale_cap)
    tl.store(out_ptr + row, (z_y - lse).to(out_dtype))
    if WRITE_LSE:
        tl.store(lse_ptr + row, lse)


@triton.jit(
    do_not_specialize=[
        "seq_len",
        "stride_b",
        "stride_t",
        "dstride_b",
        "dstride_t",
        "vocab_size",
        "full_end",
        "logit_scale",
        "inv_scale_cap",
        "softcap",
    ]
)
def _selective_log_softmax_bwd_kernel(
    grad_out_ptr,
    logits_ptr,
    index_ptr,
    lse_ptr,
    row_mask_ptr,
    grad_logits_ptr,
    seq_len,
    stride_b,
    stride_t,
    dstride_b,
    dstride_t,
    vocab_size,
    full_end,
    logit_scale,
    inv_scale_cap,
    softcap,
    HAS_ROW_MASK: tl.constexpr,
    HAS_SOFTCAP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    out_dtype = grad_logits_ptr.dtype.element_ty
    b = row // seq_len
    t = row % seq_len
    drow_ptr = grad_logits_ptr + b * dstride_b + t * dstride_t
    offs = tl.arange(0, BLOCK)
    g = tl.load(grad_out_ptr + row).to(tl.float32)
    is_dead = g == 0.0
    if HAS_ROW_MASK:
        is_dead = is_dead | (tl.load(row_mask_ptr + row) == 0)
    if is_dead:
        zeros = tl.zeros((BLOCK,), dtype=out_dtype)
        for col in range(0, full_end, BLOCK):
            tl.store(drow_ptr + col + offs, zeros, eviction_policy="evict_first")
        if full_end < vocab_size:
            mask = (full_end + offs) < vocab_size
            tl.store(drow_ptr + full_end + offs, zeros, mask=mask, eviction_policy="evict_first")
        return

    row_ptr = logits_ptr + b * stride_b + t * stride_t
    lse = tl.load(lse_ptr + row)
    lse_log2 = lse * _LOG2E
    softcap_log2 = softcap * _LOG2E
    g_scale = g * logit_scale
    y = tl.load(index_ptr + row).to(tl.int64)
    y_ok = (y >= 0) & (y < vocab_size)
    # Pre-read target logit before the loop so in-place drow_ptr == row_ptr stays exact while removing cols == y
    # comparisons from all vocab tiles. Barriers prevent multi-warp WAR (in-place) and WAW races on drow_ptr[y].
    z_y = tl.load(row_ptr + y, mask=y_ok, other=0.0).to(tl.float32)
    tl.debug_barrier()
    if HAS_SOFTCAP:
        th_y = _fast_tanh(z_y * inv_scale_cap)
        p_y = tl.math.exp2(softcap_log2 * th_y - lse_log2)
        dz_y = (g_scale - g_scale * p_y) * (1.0 - th_y * th_y)
    else:
        p_y = tl.math.exp2((z_y - lse) * _LOG2E)
        dz_y = g - g * p_y
    for col in range(0, full_end, BLOCK):
        cols = col + offs
        z_raw = tl.load(row_ptr + cols, eviction_policy="evict_first").to(tl.float32)
        if HAS_SOFTCAP:
            th = _fast_tanh(z_raw * inv_scale_cap)
            p = tl.math.exp2(softcap_log2 * th - lse_log2)
            dz = (-g_scale * p) * (1.0 - th * th)
        else:
            p = tl.math.exp2((z_raw - lse) * _LOG2E)
            dz = -g * p
        tl.store(drow_ptr + cols, dz.to(out_dtype), eviction_policy="evict_first")
    if full_end < vocab_size:
        cols = full_end + offs
        mask = cols < vocab_size
        z_raw = tl.load(row_ptr + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        if HAS_SOFTCAP:
            th = _fast_tanh(z_raw * inv_scale_cap)
            p = tl.math.exp2(softcap_log2 * th - lse_log2)
            dz = (-g_scale * p) * (1.0 - th * th)
        else:
            p = tl.math.exp2((z_raw - lse) * _LOG2E)
            dz = -g * p
        tl.store(drow_ptr + cols, dz.to(out_dtype), mask=mask, eviction_policy="evict_first")
    tl.debug_barrier()
    if y_ok:
        tl.store(drow_ptr + y, dz_y.to(out_dtype))


def _select_block(vocab_size: int) -> tuple[int, int]:
    block = min(_BLOCK_SIZE, max(64, triton.next_power_of_2(vocab_size)))
    warps = _NUM_WARPS if block >= 1024 else 4
    return block, warps


def _selective_log_softmax_fwd_impl(
    logits: torch.Tensor,
    index: torch.Tensor,
    row_mask: torch.Tensor | None,
    active_mask: torch.Tensor | None,
    *,
    write_lse: bool,
    logit_scale: float = 1.0,
    softcap: float = 0.0,
    has_softcap: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor]:
    vocab_size = logits.shape[-1]
    if logits.ndim == 2:
        seq_len = logits.shape[0]
        stride_b = 0
        stride_t = logits.stride(0)
        n_rows = seq_len
    else:
        seq_len = logits.shape[1]
        stride_b = logits.stride(0)
        stride_t = logits.stride(1)
        n_rows = logits.shape[0] * seq_len

    index_flat = index.contiguous().reshape(-1)
    has_row_mask = row_mask is not None
    row_mask_flat = (row_mask != 0).to(torch.uint8).contiguous().reshape(-1) if has_row_mask else index_flat
    has_active_mask = active_mask is not None
    active_mask_flat = active_mask.to(torch.uint8).contiguous().reshape(-1) if has_active_mask else index_flat

    out = torch.empty(index.shape, device=logits.device, dtype=torch.float32)
    lse = torch.empty(n_rows, device=logits.device, dtype=torch.float32) if write_lse else None
    lse_arg = lse if lse is not None else out

    block, num_warps = _select_block(vocab_size)
    full_end = (vocab_size // block) * block
    log_vocab = math.log(vocab_size)
    inv_scale_cap = (logit_scale / softcap) if has_softcap else 0.0
    bounded_softcap = has_softcap and 0.0 < softcap <= 60.0 and vocab_size <= (1 << 20)
    dev_idx = logits.device.index or 0
    align_or = (
        (
            logits.data_ptr()
            | index_flat.data_ptr()
            | row_mask_flat.data_ptr()
            | active_mask_flat.data_ptr()
            | out.data_ptr()
            | lse_arg.data_ptr()
        )
        & 15
    ) | ((n_rows | vocab_size | stride_b | stride_t) >> 31)
    key = (
        _selective_log_softmax_fwd_kernel,
        dev_idx,
        logits.dtype,
        index_flat.dtype,
        row_mask_flat.dtype,
        active_mask_flat.dtype,
        lse_arg.dtype,
        has_row_mask,
        has_active_mask,
        has_softcap,
        bounded_softcap,
        write_lse,
        block,
        num_warps,
    )
    args = (
        logits,
        index_flat,
        row_mask_flat,
        active_mask_flat,
        out,
        lse_arg,
        seq_len,
        stride_b,
        stride_t,
        vocab_size,
        full_end,
        log_vocab,
        inv_scale_cap,
        softcap,
    )
    if not try_direct_launch(_selective_log_softmax_fwd_kernel, n_rows, 1, 1, key, dev_idx, align_or, args):
        launch_triton_kernel(
            _selective_log_softmax_fwd_kernel,
            (n_rows,),
            key,
            dev_idx,
            align_or,
            args,
            {
                "HAS_ROW_MASK": has_row_mask,
                "HAS_ACTIVE_MASK": has_active_mask,
                "HAS_SOFTCAP": has_softcap,
                "BOUNDED_SOFTCAP": bounded_softcap,
                "WRITE_LSE": write_lse,
                "BLOCK": block,
                "num_warps": num_warps,
            },
        )
    return out, lse, index_flat, row_mask_flat


class _FusedSelectiveLogSoftmax(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        logits: torch.Tensor,
        index: torch.Tensor,
        row_mask: torch.Tensor | None,
        active_mask: torch.Tensor | None,
        logit_scale: float = 1.0,
        softcap: float = 0.0,
        has_softcap: bool = False,
        t_start: int = 0,
        t_end: int = -1,
        inplace_state: _InplaceBwdState | None = None,
        live_bridge: _LiveRowGradBridge | None = None,
    ) -> torch.Tensor:
        logits_view = logits[:, t_start:t_end, :] if t_end >= 0 else logits
        out, lse, index_flat, row_mask_flat = _selective_log_softmax_fwd_impl(
            logits_view,
            index,
            row_mask,
            active_mask,
            write_lse=True,
            logit_scale=logit_scale,
            softcap=softcap,
            has_softcap=has_softcap,
        )
        ctx.save_for_backward(logits, index_flat, lse, row_mask_flat)
        ctx.has_row_mask = row_mask is not None
        ctx.logit_scale = logit_scale
        ctx.softcap = softcap
        ctx.has_softcap = has_softcap
        ctx.t_start = t_start
        ctx.t_end = t_end
        ctx.inplace_state = (
            inplace_state if (inplace_state is not None and logits.data_ptr() == inplace_state.data_ptr) else None
        )
        ctx.live_bridge = (
            live_bridge if (live_bridge is not None and logits.data_ptr() == live_bridge.data_ptr) else None
        )
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        logits, index_flat, lse, row_mask_flat = ctx.saved_tensors
        has_row_mask = ctx.has_row_mask
        has_softcap = ctx.has_softcap
        logit_scale = ctx.logit_scale
        softcap = ctx.softcap
        t_start = ctx.t_start
        t_end = ctx.t_end
        inv_scale_cap = (logit_scale / softcap) if has_softcap else 0.0
        vocab_size = logits.shape[-1]
        grad_out_flat = grad_out.contiguous().reshape(-1)

        if t_end >= 0:
            full_seq = logits.shape[1]
            live_bridge = ctx.live_bridge
            if (
                live_bridge is not None
                and live_bridge.active
                and logits.is_contiguous()
                and logits.data_ptr() == live_bridge.data_ptr
                and not torch.cuda.is_current_stream_capturing()
            ):
                live_bridge.active = False
                bsz = logits.shape[0]
                slice_len = t_end - t_start
                n_total = bsz * full_seq
                live_mask = grad_out_flat != 0
                if has_row_mask:
                    live_mask = live_mask & (row_mask_flat != 0)
                n_slice = live_mask.numel()
                if n_slice == 0:
                    live_bridge.live_idx = torch.empty((0,), dtype=torch.int64, device=logits.device)
                    live_bridge.inv_live = None
                    live_bridge.grad_live = None
                    live_bridge.grad_ready = True
                    return logits.detach(), None, None, None, None, None, None, None, None, None, None
                pos = torch.cumsum(live_mask, dim=0, dtype=torch.int32)
                n_live = int(pos[-1].item())
                if n_live == 0:
                    live_bridge.live_idx = torch.empty((0,), dtype=torch.int64, device=logits.device)
                    live_bridge.inv_live = None
                    live_bridge.grad_live = None
                    live_bridge.grad_ready = True
                    return logits.detach(), None, None, None, None, None, None, None, None, None, None
                if n_live <= int(_LIVE_BWD_MAX_RATIO * n_total):
                    grad_live_bytes = n_live * vocab_size * logits.element_size()
                    if _has_cuda_headroom(logits.device, grad_live_bytes + _LIVE_BWD_VRAM_MARGIN_BYTES):
                        live_c_rows, live_s_rows, inv_live = _build_dense_live_maps_from_cumsum(
                            live_mask,
                            pos,
                            n_live,
                            slice_len=slice_len,
                            full_seq=full_seq,
                            t_start=t_start,
                        )
                        grad_live = _launch_live_selective_log_softmax_bwd(
                            grad_out_flat,
                            logits.reshape(n_total, vocab_size),
                            live_c_rows,
                            live_s_rows,
                            index_flat,
                            lse,
                            logit_scale=logit_scale,
                            inv_scale_cap=inv_scale_cap,
                            softcap=softcap,
                            has_softcap=has_softcap,
                        )
                        live_bridge.live_idx = live_c_rows
                        live_bridge.inv_live = inv_live
                        live_bridge.grad_live = grad_live
                        live_bridge.grad_ready = True
                        return logits.detach(), None, None, None, None, None, None, None, None, None, None
            inplace_state = ctx.inplace_state
            if (
                inplace_state is not None
                and inplace_state.allowed
                and logits.is_contiguous()
                and logits.data_ptr() == inplace_state.data_ptr
            ):
                inplace_state.allowed = False
                inplace_state.consumed = True
                grad_logits = logits.detach()
                grad_logits[:0].zero_()
            else:
                grad_logits = torch.empty_like(logits)
            if t_start > 0:
                grad_logits[:, :t_start, :].zero_()
            if t_end < full_seq:
                grad_logits[:, t_end:, :].zero_()
            logits_view = logits[:, t_start:t_end, :]
            grad_view = grad_logits[:, t_start:t_end, :]
            seq_len = logits_view.shape[1]
            stride_b = logits_view.stride(0)
            stride_t = logits_view.stride(1)
            dstride_b = grad_view.stride(0)
            dstride_t = grad_view.stride(1)
            n_rows = logits_view.shape[0] * seq_len
        else:
            logits_view = logits
            grad_logits = torch.empty(logits.shape, device=logits.device, dtype=logits.dtype)
            grad_view = grad_logits
            if logits.ndim == 2:
                seq_len = logits.shape[0]
                stride_b = 0
                stride_t = logits.stride(0)
                dstride_b = 0
                dstride_t = grad_view.stride(0)
                n_rows = seq_len
            else:
                seq_len = logits.shape[1]
                stride_b = logits.stride(0)
                stride_t = logits.stride(1)
                dstride_b = grad_view.stride(0)
                dstride_t = grad_view.stride(1)
                n_rows = logits.shape[0] * seq_len

        if n_rows > 0:
            _launch_selective_log_softmax_bwd(
                grad_out_flat,
                logits_view,
                index_flat,
                lse,
                row_mask_flat,
                grad_view,
                n_rows=n_rows,
                seq_len=seq_len,
                stride_b=stride_b,
                stride_t=stride_t,
                dstride_b=dstride_b,
                dstride_t=dstride_t,
                vocab_size=vocab_size,
                logit_scale=logit_scale,
                inv_scale_cap=inv_scale_cap,
                softcap=softcap,
                has_row_mask=has_row_mask,
                has_softcap=has_softcap,
            )
        return grad_logits, None, None, None, None, None, None, None, None, None, None


def _launch_selective_log_softmax_bwd(
    grad_out_flat: torch.Tensor,
    logits_view: torch.Tensor,
    index_flat: torch.Tensor,
    lse: torch.Tensor,
    row_mask_flat: torch.Tensor,
    grad_view: torch.Tensor,
    *,
    n_rows: int,
    seq_len: int,
    stride_b: int,
    stride_t: int,
    dstride_b: int,
    dstride_t: int,
    vocab_size: int,
    logit_scale: float,
    inv_scale_cap: float,
    softcap: float,
    has_row_mask: bool,
    has_softcap: bool,
) -> None:
    block, num_warps = _select_block(vocab_size)
    full_end = (vocab_size // block) * block
    dev_idx = logits_view.device.index or 0
    align_or = (
        (
            grad_out_flat.data_ptr()
            | logits_view.data_ptr()
            | index_flat.data_ptr()
            | lse.data_ptr()
            | row_mask_flat.data_ptr()
            | grad_view.data_ptr()
        )
        & 15
    ) | ((n_rows | vocab_size | stride_b | stride_t | dstride_b | dstride_t) >> 31)
    key = (
        _selective_log_softmax_bwd_kernel,
        dev_idx,
        grad_out_flat.dtype,
        logits_view.dtype,
        index_flat.dtype,
        row_mask_flat.dtype,
        has_row_mask,
        has_softcap,
        block,
        num_warps,
    )
    args = (
        grad_out_flat,
        logits_view,
        index_flat,
        lse,
        row_mask_flat,
        grad_view,
        seq_len,
        stride_b,
        stride_t,
        dstride_b,
        dstride_t,
        vocab_size,
        full_end,
        logit_scale,
        inv_scale_cap,
        softcap,
    )
    if not try_direct_launch(_selective_log_softmax_bwd_kernel, n_rows, 1, 1, key, dev_idx, align_or, args):
        launch_triton_kernel(
            _selective_log_softmax_bwd_kernel,
            (n_rows,),
            key,
            dev_idx,
            align_or,
            args,
            {"HAS_ROW_MASK": has_row_mask, "HAS_SOFTCAP": has_softcap, "BLOCK": block, "num_warps": num_warps},
        )


@triton.jit(do_not_specialize=["vocab_size", "full_end", "log_vocab", "inv_scale_cap", "softcap"])
def _compact_selective_log_softmax_fwd_kernel(
    compact_ptr,
    inv_idx_ptr,
    index_ptr,
    row_mask_ptr,
    out_ptr,
    lse_ptr,
    vocab_size,
    full_end,
    log_vocab,
    inv_scale_cap,
    softcap,
    HAS_ROW_MASK: tl.constexpr,
    HAS_SOFTCAP: tl.constexpr,
    BOUNDED_SOFTCAP: tl.constexpr,
    WRITE_LSE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    out_dtype = out_ptr.dtype.element_ty
    if HAS_ROW_MASK:  # noqa: SIM102
        if tl.load(row_mask_ptr + row) == 0:
            tl.store(out_ptr + row, tl.full((), 0.0, out_dtype))
            if WRITE_LSE:
                tl.store(lse_ptr + row, 0.0)
            return
    src_row = tl.load(inv_idx_ptr + row).to(tl.int64)
    if src_row < 0:
        neg_lv = tl.full((), 0.0, tl.float32) - log_vocab
        tl.store(out_ptr + row, neg_lv.to(out_dtype))
        if WRITE_LSE:
            tl.store(lse_ptr + row, log_vocab)
        return

    row_ptr = compact_ptr + src_row * vocab_size
    offs = tl.arange(0, BLOCK)
    if BOUNDED_SOFTCAP:
        softcap_log2 = softcap * _LOG2E
        d_vec = tl.zeros((BLOCK,), dtype=tl.float32)
        for col in range(0, full_end, BLOCK):
            z = tl.load(row_ptr + col + offs, eviction_policy="evict_first").to(tl.float32)
            d_vec += tl.math.exp2(softcap_log2 * _fast_tanh(z * inv_scale_cap))
        if full_end < vocab_size:
            mask = (full_end + offs) < vocab_size
            z_raw = tl.load(row_ptr + full_end + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
            d_vec += tl.where(mask, tl.math.exp2(softcap_log2 * _fast_tanh(z_raw * inv_scale_cap)), 0.0)
        lse = tl.log(tl.sum(d_vec, axis=0))
    else:
        m = tl.full((), -float("inf"), tl.float32)
        d = tl.full((), 0.0, tl.float32)
        for col in range(0, full_end, BLOCK):
            z = tl.load(row_ptr + col + offs, eviction_policy="evict_first").to(tl.float32)
            if HAS_SOFTCAP:
                z = softcap * _fast_tanh(z * inv_scale_cap)
            m_cur = tl.max(z, axis=0)
            m_new = tl.maximum(m, m_cur)
            scale = tl.where(m == m_new, 1.0, tl.math.exp2((m - m_new) * _LOG2E))
            z_shift = tl.where(m_new == -float("inf"), -float("inf"), z - m_new)
            d = d * scale + tl.sum(tl.math.exp2(z_shift * _LOG2E), axis=0)
            m = m_new
        if full_end < vocab_size:
            mask = (full_end + offs) < vocab_size
            if HAS_SOFTCAP:
                z_raw = tl.load(row_ptr + full_end + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(
                    tl.float32
                )
                z = tl.where(mask, softcap * _fast_tanh(z_raw * inv_scale_cap), -float("inf"))
            else:
                z = tl.load(
                    row_ptr + full_end + offs, mask=mask, other=-float("inf"), eviction_policy="evict_first"
                ).to(tl.float32)
            m_cur = tl.max(z, axis=0)
            m_new = tl.maximum(m, m_cur)
            scale = tl.where(m == m_new, 1.0, tl.math.exp2((m - m_new) * _LOG2E))
            z_shift = tl.where(m_new == -float("inf"), -float("inf"), z - m_new)
            d = d * scale + tl.sum(tl.math.exp2(z_shift * _LOG2E), axis=0)
            m = m_new
        lse = m + tl.log(d)
    y = tl.load(index_ptr + row).to(tl.int64)
    y_ok = (y >= 0) & (y < vocab_size)
    z_y = tl.load(row_ptr + y, mask=y_ok, other=0.0).to(tl.float32)
    if HAS_SOFTCAP:
        z_y = softcap * _fast_tanh(z_y * inv_scale_cap)
    tl.store(out_ptr + row, (z_y - lse).to(out_dtype))
    if WRITE_LSE:
        tl.store(lse_ptr + row, lse)


@triton.jit(
    do_not_specialize=[
        "full_seq",
        "t_start",
        "t_end",
        "vocab_size",
        "full_end",
        "logit_scale",
        "inv_scale_cap",
        "softcap",
    ]
)
def _compact_selective_log_softmax_bwd_kernel(
    grad_out_ptr,
    compact_ptr,
    active_idx_ptr,
    index_ptr,
    lse_ptr,
    row_mask_ptr,
    grad_compact_ptr,
    full_seq,
    t_start,
    t_end,
    vocab_size,
    full_end,
    logit_scale,
    inv_scale_cap,
    softcap,
    HAS_ROW_MASK: tl.constexpr,
    HAS_SOFTCAP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    c_row = tl.program_id(0).to(tl.int64)
    out_dtype = grad_compact_ptr.dtype.element_ty
    drow_ptr = grad_compact_ptr + c_row * vocab_size
    offs = tl.arange(0, BLOCK)
    pos = tl.load(active_idx_ptr + c_row).to(tl.int64)
    b = pos // full_seq
    t = pos % full_seq
    in_slice = (t >= t_start) & (t < t_end)
    s_row = b * (t_end - t_start) + (t - t_start)
    is_dead = not in_slice
    g = tl.full((), 0.0, tl.float32)
    if in_slice:
        g = tl.load(grad_out_ptr + s_row).to(tl.float32)
        is_dead = g == 0.0
        if HAS_ROW_MASK:
            is_dead = is_dead | (tl.load(row_mask_ptr + s_row) == 0)
    if is_dead:
        zeros = tl.zeros((BLOCK,), dtype=out_dtype)
        for col in range(0, full_end, BLOCK):
            tl.store(drow_ptr + col + offs, zeros, eviction_policy="evict_first")
        if full_end < vocab_size:
            mask = (full_end + offs) < vocab_size
            tl.store(drow_ptr + full_end + offs, zeros, mask=mask, eviction_policy="evict_first")
        return

    row_ptr = compact_ptr + c_row * vocab_size
    lse = tl.load(lse_ptr + s_row)
    lse_log2 = lse * _LOG2E
    softcap_log2 = softcap * _LOG2E
    g_scale = g * logit_scale
    y = tl.load(index_ptr + s_row).to(tl.int64)
    y_ok = (y >= 0) & (y < vocab_size)
    z_y = tl.load(row_ptr + y, mask=y_ok, other=0.0).to(tl.float32)
    tl.debug_barrier()
    if HAS_SOFTCAP:
        th_y = _fast_tanh(z_y * inv_scale_cap)
        p_y = tl.math.exp2(softcap_log2 * th_y - lse_log2)
        dz_y = (g_scale - g_scale * p_y) * (1.0 - th_y * th_y)
    else:
        p_y = tl.math.exp2((z_y - lse) * _LOG2E)
        dz_y = g - g * p_y
    for col in range(0, full_end, BLOCK):
        cols = col + offs
        z_raw = tl.load(row_ptr + cols, eviction_policy="evict_first").to(tl.float32)
        if HAS_SOFTCAP:
            th = _fast_tanh(z_raw * inv_scale_cap)
            p = tl.math.exp2(softcap_log2 * th - lse_log2)
            dz = (-g_scale * p) * (1.0 - th * th)
        else:
            p = tl.math.exp2((z_raw - lse) * _LOG2E)
            dz = -g * p
        tl.store(drow_ptr + cols, dz.to(out_dtype), eviction_policy="evict_first")
    if full_end < vocab_size:
        cols = full_end + offs
        mask = cols < vocab_size
        z_raw = tl.load(row_ptr + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        if HAS_SOFTCAP:
            th = _fast_tanh(z_raw * inv_scale_cap)
            p = tl.math.exp2(softcap_log2 * th - lse_log2)
            dz = (-g_scale * p) * (1.0 - th * th)
        else:
            p = tl.math.exp2((z_raw - lse) * _LOG2E)
            dz = -g * p
        tl.store(drow_ptr + cols, dz.to(out_dtype), mask=mask, eviction_policy="evict_first")
    tl.debug_barrier()
    if y_ok:
        tl.store(drow_ptr + y, dz_y.to(out_dtype))


def _compact_selective_log_softmax_fwd_impl(
    compact: torch.Tensor,
    inv_idx_flat: torch.Tensor,
    index: torch.Tensor,
    row_mask: torch.Tensor | None,
    *,
    write_lse: bool,
    logit_scale: float = 1.0,
    softcap: float = 0.0,
    has_softcap: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor]:
    vocab_size = compact.shape[-1]
    n_rows = inv_idx_flat.numel()
    index_flat = index.contiguous().reshape(-1)
    has_row_mask = row_mask is not None
    row_mask_flat = (row_mask != 0).to(torch.uint8).contiguous().reshape(-1) if has_row_mask else index_flat
    out = torch.empty(index.shape, device=compact.device, dtype=torch.float32)
    lse = torch.empty(n_rows, device=compact.device, dtype=torch.float32) if write_lse else None
    lse_arg = lse if lse is not None else out

    block, num_warps = _select_block(vocab_size)
    full_end = (vocab_size // block) * block
    log_vocab = math.log(vocab_size)
    inv_scale_cap = (logit_scale / softcap) if has_softcap else 0.0
    bounded_softcap = has_softcap and 0.0 < softcap <= 60.0 and vocab_size <= (1 << 20)
    dev_idx = compact.device.index or 0
    align_or = (
        (
            compact.data_ptr()
            | inv_idx_flat.data_ptr()
            | index_flat.data_ptr()
            | row_mask_flat.data_ptr()
            | out.data_ptr()
            | lse_arg.data_ptr()
        )
        & 15
    ) | ((n_rows | vocab_size | compact.shape[0]) >> 31)
    key = (
        _compact_selective_log_softmax_fwd_kernel,
        dev_idx,
        compact.dtype,
        inv_idx_flat.dtype,
        index_flat.dtype,
        row_mask_flat.dtype,
        lse_arg.dtype,
        has_row_mask,
        has_softcap,
        bounded_softcap,
        write_lse,
        block,
        num_warps,
    )
    args = (
        compact,
        inv_idx_flat,
        index_flat,
        row_mask_flat,
        out,
        lse_arg,
        vocab_size,
        full_end,
        log_vocab,
        inv_scale_cap,
        softcap,
    )
    if not try_direct_launch(_compact_selective_log_softmax_fwd_kernel, n_rows, 1, 1, key, dev_idx, align_or, args):
        launch_triton_kernel(
            _compact_selective_log_softmax_fwd_kernel,
            (n_rows,),
            key,
            dev_idx,
            align_or,
            args,
            {
                "HAS_ROW_MASK": has_row_mask,
                "HAS_SOFTCAP": has_softcap,
                "BOUNDED_SOFTCAP": bounded_softcap,
                "WRITE_LSE": write_lse,
                "BLOCK": block,
                "num_warps": num_warps,
            },
        )
    return out, lse, index_flat, row_mask_flat


@triton.jit(
    do_not_specialize=[
        "vocab_size",
        "full_end",
        "logit_scale",
        "inv_scale_cap",
        "softcap",
    ]
)
def _live_selective_log_softmax_bwd_kernel(
    grad_out_ptr,
    logits_2d_ptr,
    live_c_rows_ptr,
    live_s_rows_ptr,
    index_ptr,
    lse_ptr,
    grad_live_ptr,
    n_live_ptr,
    vocab_size,
    full_end,
    logit_scale,
    inv_scale_cap,
    softcap,
    HAS_SOFTCAP: tl.constexpr,
    USE_LIVE_LIMIT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    k = tl.program_id(0).to(tl.int64)
    if USE_LIVE_LIMIT:  # noqa: SIM102
        if k >= tl.load(n_live_ptr).to(tl.int64):
            return
    out_dtype = grad_live_ptr.dtype.element_ty
    c_row = tl.load(live_c_rows_ptr + k).to(tl.int64)
    s_row = tl.load(live_s_rows_ptr + k).to(tl.int64)
    row_ptr = logits_2d_ptr + c_row * vocab_size
    drow_ptr = grad_live_ptr + k * vocab_size
    offs = tl.arange(0, BLOCK)

    g = tl.load(grad_out_ptr + s_row).to(tl.float32)
    lse = tl.load(lse_ptr + s_row)
    lse_log2 = lse * _LOG2E
    softcap_log2 = softcap * _LOG2E
    g_scale = g * logit_scale
    y = tl.load(index_ptr + s_row).to(tl.int64)
    y_ok = (y >= 0) & (y < vocab_size)
    z_y = tl.load(row_ptr + y, mask=y_ok, other=0.0).to(tl.float32)
    if HAS_SOFTCAP:
        th_y = _fast_tanh(z_y * inv_scale_cap)
        p_y = tl.math.exp2(softcap_log2 * th_y - lse_log2)
        dz_y = (g_scale - g_scale * p_y) * (1.0 - th_y * th_y)
    else:
        p_y = tl.math.exp2((z_y - lse) * _LOG2E)
        dz_y = g - g * p_y
    for col in range(0, full_end, BLOCK):
        cols = col + offs
        z_raw = tl.load(row_ptr + cols, eviction_policy="evict_first").to(tl.float32)
        if HAS_SOFTCAP:
            th = _fast_tanh(z_raw * inv_scale_cap)
            p = tl.math.exp2(softcap_log2 * th - lse_log2)
            dz = (-g_scale * p) * (1.0 - th * th)
        else:
            p = tl.math.exp2((z_raw - lse) * _LOG2E)
            dz = -g * p
        tl.store(drow_ptr + cols, dz.to(out_dtype), eviction_policy="evict_first")
    if full_end < vocab_size:
        cols = full_end + offs
        mask = cols < vocab_size
        z_raw = tl.load(row_ptr + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        if HAS_SOFTCAP:
            th = _fast_tanh(z_raw * inv_scale_cap)
            p = tl.math.exp2(softcap_log2 * th - lse_log2)
            dz = (-g_scale * p) * (1.0 - th * th)
        else:
            p = tl.math.exp2((z_raw - lse) * _LOG2E)
            dz = -g * p
        tl.store(drow_ptr + cols, dz.to(out_dtype), mask=mask, eviction_policy="evict_first")
    tl.debug_barrier()
    if y_ok:
        tl.store(drow_ptr + y, dz_y.to(out_dtype))


@triton.jit(do_not_specialize=["n_elem", "n_true"])
def _scatter_true_indices_kernel(mask_ptr, pos_ptr, out_ptr, n_elem, n_true, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    in_bounds = offs < n_elem
    m = tl.load(mask_ptr + offs, mask=in_bounds, other=0) != 0
    pos = tl.load(pos_ptr + offs, mask=in_bounds & m, other=0).to(tl.int64) - 1
    valid = in_bounds & m & (pos >= 0) & (pos < n_true)
    tl.store(out_ptr + pos, offs, mask=valid)


def build_true_indices_sync_free(mask_flat: torch.Tensor, n_true: int) -> torch.Tensor:
    """Return ``torch.nonzero(mask_flat.reshape(-1), as_tuple=False).flatten()`` without a D2H sync given known
    ``n_true`` (from :func:`~halo.models.attention.backend_setup.resolve_unpad_stats`)."""
    if n_true <= 0:
        return torch.empty((0,), dtype=torch.int64, device=mask_flat.device)
    flat = mask_flat.reshape(-1)
    n_elem = flat.numel()
    if not flat.is_cuda or n_elem == 0 or n_elem >= (1 << 31):
        return torch.nonzero(flat, as_tuple=False).flatten()
    if flat.dtype is not torch.bool:
        flat = flat != 0
    if not flat.is_contiguous():
        flat = flat.contiguous()
    pos = torch.cumsum(flat, dim=0, dtype=torch.int32)
    out = torch.empty((n_true,), dtype=torch.int64, device=flat.device)
    block = 1024
    grid = triton.cdiv(n_elem, block)
    dev_idx = flat.device.index or 0
    align_or = ((flat.data_ptr() | pos.data_ptr() | out.data_ptr()) & 15) | ((n_elem | n_true) >> 31)
    key = (_scatter_true_indices_kernel, dev_idx, flat.dtype, block)
    args = (flat, pos, out, n_elem, n_true)
    if not try_direct_launch(_scatter_true_indices_kernel, grid, 1, 1, key, dev_idx, align_or, args):
        launch_triton_kernel(
            _scatter_true_indices_kernel,
            (grid,),
            key,
            dev_idx,
            align_or,
            args,
            {"BLOCK": block, "num_warps": 4},
        )
    return out


@triton.jit(do_not_specialize=["n_act", "full_seq", "t_start", "t_end", "grad_numel"])
def _compact_live_mask_kernel(
    active_c_ptr,
    grad_out_ptr,
    row_mask_ptr,
    live_mask_ptr,
    s_rows_ptr,
    n_act,
    full_seq,
    t_start,
    t_end,
    grad_numel,
    HAS_ROW_MASK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    in_bounds = offs < n_act
    pos = tl.load(active_c_ptr + offs, mask=in_bounds, other=0).to(tl.int64)
    b = pos // full_seq
    t = pos % full_seq
    in_slice = in_bounds & (t >= t_start) & (t < t_end)
    s_row = b * (t_end - t_start) + (t - t_start)
    safe_s = tl.where(in_slice & (s_row >= 0) & (s_row < grad_numel), s_row, 0)
    g = tl.load(grad_out_ptr + safe_s, mask=in_slice & (s_row >= 0) & (s_row < grad_numel), other=0.0).to(tl.float32)
    live = in_slice & (g != 0.0)
    if HAS_ROW_MASK:
        rm = tl.load(row_mask_ptr + safe_s, mask=live, other=0)
        live = live & (rm != 0)
    tl.store(live_mask_ptr + offs, live.to(live_mask_ptr.dtype.element_ty), mask=in_bounds)
    tl.store(s_rows_ptr + offs, safe_s, mask=in_bounds)


def _build_compact_live_mask(
    active_c: torch.Tensor,
    grad_out_flat: torch.Tensor,
    row_mask_flat: torch.Tensor,
    *,
    full_seq: int,
    t_start: int,
    t_end: int,
    has_row_mask: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    n_act = active_c.numel()
    if n_act == 0:
        return (
            torch.empty((0,), dtype=torch.bool, device=active_c.device),
            torch.empty((0,), dtype=torch.int64, device=active_c.device),
        )
    if not active_c.is_cuda:
        b_pos = active_c // full_seq
        t_pos = active_c % full_seq
        in_slice = (t_pos >= t_start) & (t_pos < t_end)
        grad_numel = grad_out_flat.numel()
        if grad_numel == 0:
            return (
                torch.zeros((n_act,), dtype=torch.bool, device=active_c.device),
                torch.zeros((n_act,), dtype=torch.int64, device=active_c.device),
            )
        s_rows_all = (b_pos * (t_end - t_start) + (t_pos - t_start)).clamp(0, grad_numel - 1)
        live_mask = in_slice & (grad_out_flat[s_rows_all] != 0)
        if has_row_mask:
            live_mask = live_mask & (row_mask_flat[s_rows_all] != 0)
        return live_mask, s_rows_all
    live_mask = torch.empty((n_act,), dtype=torch.bool, device=active_c.device)
    s_rows_all = torch.empty((n_act,), dtype=torch.int64, device=active_c.device)
    block = 1024
    grid = triton.cdiv(n_act, block)
    dev_idx = active_c.device.index or 0
    grad_numel = grad_out_flat.numel()
    align_or = (
        (
            active_c.data_ptr()
            | grad_out_flat.data_ptr()
            | row_mask_flat.data_ptr()
            | live_mask.data_ptr()
            | s_rows_all.data_ptr()
        )
        & 15
    ) | ((n_act | full_seq | t_start | t_end | grad_numel) >> 31)
    key = (
        _compact_live_mask_kernel,
        dev_idx,
        active_c.dtype,
        grad_out_flat.dtype,
        row_mask_flat.dtype,
        has_row_mask,
        block,
    )
    args = (
        active_c,
        grad_out_flat,
        row_mask_flat,
        live_mask,
        s_rows_all,
        n_act,
        full_seq,
        t_start,
        t_end,
        grad_numel,
    )
    if not try_direct_launch(_compact_live_mask_kernel, grid, 1, 1, key, dev_idx, align_or, args):
        launch_triton_kernel(
            _compact_live_mask_kernel,
            (grid,),
            key,
            dev_idx,
            align_or,
            args,
            {"HAS_ROW_MASK": has_row_mask, "BLOCK": block, "num_warps": 4},
        )
    return live_mask, s_rows_all


@triton.jit(do_not_specialize=["n_act", "n_live"])
def _scatter_live_maps_kernel(
    live_mask_ptr,
    pos_ptr,
    s_rows_ptr,
    live_c_ptr,
    live_s_ptr,
    inv_live_ptr,
    n_act,
    n_live,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    in_bounds = offs < n_act
    m = tl.load(live_mask_ptr + offs, mask=in_bounds, other=0) != 0
    p = tl.load(pos_ptr + offs, mask=in_bounds & m, other=0).to(tl.int32) - 1
    tl.store(inv_live_ptr + offs, tl.where(m, p, -1), mask=in_bounds)
    valid = in_bounds & m & (p >= 0) & (p < n_live)
    s_row = tl.load(s_rows_ptr + offs, mask=valid, other=0)
    p64 = p.to(tl.int64)
    tl.store(live_c_ptr + p64, offs, mask=valid)
    tl.store(live_s_ptr + p64, s_row, mask=valid)


def _build_compact_live_maps_from_cumsum(
    live_mask: torch.Tensor,
    pos: torch.Tensor,
    s_rows_all: torch.Tensor,
    n_live: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Emit ``(live_c_rows, live_s_rows, inv_live)`` in one kernel launch from ``cumsum(live_mask, int32)``."""
    n_act = live_mask.numel()
    device = live_mask.device
    if not live_mask.is_cuda or n_act == 0 or n_act >= (1 << 31):
        live_c = torch.nonzero(live_mask, as_tuple=False).squeeze(-1)
        live_s = s_rows_all[live_c]
        inv_live = torch.where(live_mask, pos - 1, -1).to(torch.int32)
        return live_c, live_s, inv_live
    live_c = torch.empty((n_live,), dtype=torch.int64, device=device)
    live_s = torch.empty((n_live,), dtype=torch.int64, device=device)
    inv_live = torch.empty((n_act,), dtype=torch.int32, device=device)
    block = 1024
    grid = triton.cdiv(n_act, block)
    dev_idx = device.index or 0
    align_or = (
        (
            live_mask.data_ptr()
            | pos.data_ptr()
            | s_rows_all.data_ptr()
            | live_c.data_ptr()
            | live_s.data_ptr()
            | inv_live.data_ptr()
        )
        & 15
    ) | ((n_act | n_live) >> 31)
    key = (_scatter_live_maps_kernel, dev_idx, live_mask.dtype, pos.dtype, s_rows_all.dtype, block)
    args = (live_mask, pos, s_rows_all, live_c, live_s, inv_live, n_act, n_live)
    if not try_direct_launch(_scatter_live_maps_kernel, grid, 1, 1, key, dev_idx, align_or, args):
        launch_triton_kernel(
            _scatter_live_maps_kernel,
            (grid,),
            key,
            dev_idx,
            align_or,
            args,
            {"BLOCK": block, "num_warps": 4},
        )
    return live_c, live_s, inv_live


@triton.jit(do_not_specialize=["n_slice", "n_live", "slice_len", "full_seq", "t_start"])
def _scatter_dense_live_maps_kernel(
    live_mask_ptr,
    pos_ptr,
    live_c_ptr,
    live_s_ptr,
    inv_live_ptr,
    n_slice,
    n_live,
    slice_len,
    full_seq,
    t_start,
    WRITE_INV: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    in_bounds = offs < n_slice
    m = tl.load(live_mask_ptr + offs, mask=in_bounds, other=0) != 0
    p = tl.load(pos_ptr + offs, mask=in_bounds & m, other=0).to(tl.int32) - 1
    if WRITE_INV:
        tl.store(inv_live_ptr + offs, tl.where(m, p, -1), mask=in_bounds)
    valid = in_bounds & m & (p >= 0) & (p < n_live)
    b = offs // slice_len
    t = (offs % slice_len) + t_start
    c_row = b * full_seq + t
    p64 = p.to(tl.int64)
    tl.store(live_c_ptr + p64, c_row, mask=valid)
    tl.store(live_s_ptr + p64, offs, mask=valid)


def _build_dense_live_maps_from_cumsum(
    live_mask: torch.Tensor,
    pos: torch.Tensor,
    n_live: int,
    *,
    slice_len: int,
    full_seq: int,
    t_start: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Emit ``(live_c_rows, live_s_rows, inv_live_or_none)`` in one kernel launch for dense sliced logits."""
    n_slice = live_mask.numel()
    device = live_mask.device
    write_inv = t_start == 0 and slice_len == full_seq
    if not live_mask.is_cuda or n_slice == 0 or slice_len <= 0 or n_slice >= (1 << 31):
        if n_slice == 0 or slice_len <= 0:
            empty_i64 = torch.empty((0,), dtype=torch.int64, device=device)
            empty_inv = torch.empty((0,), dtype=torch.int32, device=device) if write_inv else None
            return empty_i64, empty_i64, empty_inv
        live_s = torch.nonzero(live_mask, as_tuple=False).squeeze(-1)
        b_idx = live_s // slice_len
        t_idx = (live_s % slice_len) + t_start
        live_c = b_idx * full_seq + t_idx
        inv_live = torch.where(live_mask, pos - 1, -1).to(torch.int32) if write_inv else None
        return live_c, live_s, inv_live
    live_c = torch.empty((n_live,), dtype=torch.int64, device=device)
    live_s = torch.empty((n_live,), dtype=torch.int64, device=device)
    inv_live = torch.empty((n_slice,), dtype=torch.int32, device=device) if write_inv else None
    inv_arg = inv_live if inv_live is not None else pos
    block = 1024
    grid = triton.cdiv(n_slice, block)
    dev_idx = device.index or 0
    align_or = (
        (live_mask.data_ptr() | pos.data_ptr() | live_c.data_ptr() | live_s.data_ptr() | inv_arg.data_ptr()) & 15
    ) | ((n_slice | n_live | slice_len | full_seq | t_start) >> 31)
    key = (_scatter_dense_live_maps_kernel, dev_idx, live_mask.dtype, pos.dtype, write_inv, block)
    args = (live_mask, pos, live_c, live_s, inv_arg, n_slice, n_live, slice_len, full_seq, t_start)
    if not try_direct_launch(_scatter_dense_live_maps_kernel, grid, 1, 1, key, dev_idx, align_or, args):
        launch_triton_kernel(
            _scatter_dense_live_maps_kernel,
            (grid,),
            key,
            dev_idx,
            align_or,
            args,
            {"WRITE_INV": write_inv, "BLOCK": block, "num_warps": 4},
        )
    return live_c, live_s, inv_live


@triton.jit(do_not_specialize=["n_live", "n_total"])
def _fill_inv_from_idx_kernel(idx_ptr, inv_ptr, n_live, n_total, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    in_bounds = offs < n_live
    dst = tl.load(idx_ptr + offs, mask=in_bounds, other=-1).to(tl.int64)
    valid = in_bounds & (dst >= 0) & (dst < n_total)
    tl.store(inv_ptr + dst, offs.to(tl.int32), mask=valid)


@triton.jit(do_not_specialize=["n_total", "n_cols"])
def _scatter_live_rows_kernel(src_ptr, inv_ptr, out_ptr, n_total, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_total:
        return
    src_row = tl.load(inv_ptr + row).to(tl.int64)
    dst_base = out_ptr + row * n_cols
    offs = tl.arange(0, BLOCK)
    out_dtype = out_ptr.dtype.element_ty
    if src_row >= 0:
        src_base = src_ptr + src_row * n_cols
        for col in range(0, n_cols, BLOCK):
            c = col + offs
            m = c < n_cols
            v = tl.load(src_base + c, mask=m, eviction_policy="evict_first")
            tl.store(dst_base + c, v, mask=m, eviction_policy="evict_first")
    else:
        zeros = tl.zeros((BLOCK,), dtype=out_dtype)
        for col in range(0, n_cols, BLOCK):
            c = col + offs
            tl.store(dst_base + c, zeros, mask=c < n_cols, eviction_policy="evict_first")


def _scatter_live_rows_with_inv(src_2d: torch.Tensor, inv: torch.Tensor, n_total: int) -> torch.Tensor:
    """Single-write scatter-or-zero of ``src_2d [n_live, H]`` into ``[n_total, H]`` using precomputed ``inv [n_total]``."""
    n_cols = src_2d.shape[-1]
    if not src_2d.is_cuda or n_total == 0 or n_cols == 0:
        out = torch.zeros((n_total, n_cols), device=src_2d.device, dtype=src_2d.dtype)
        valid = inv >= 0
        if valid.any():
            out[valid] = src_2d[inv[valid].to(torch.int64)]
        return out
    src_c = src_2d if src_2d.is_contiguous() else src_2d.contiguous()
    inv_c = inv if inv.is_contiguous() else inv.contiguous()
    dev_idx = src_c.device.index or 0
    out = torch.empty((n_total, n_cols), device=src_c.device, dtype=src_c.dtype)
    s_blk = 4096
    s_align = ((src_c.data_ptr() | inv_c.data_ptr() | out.data_ptr()) & 15) | ((n_total | n_cols) >> 31)
    s_key = (_scatter_live_rows_kernel, dev_idx, src_c.dtype, inv_c.dtype, s_blk)
    s_args = (src_c, inv_c, out, n_total, n_cols)
    if not try_direct_launch(_scatter_live_rows_kernel, n_total, 1, 1, s_key, dev_idx, s_align, s_args):
        launch_triton_kernel(
            _scatter_live_rows_kernel,
            (n_total,),
            s_key,
            dev_idx,
            s_align,
            s_args,
            {"BLOCK": s_blk, "num_warps": 8},
        )
    return out


def _scatter_live_rows(src_2d: torch.Tensor, live_idx: torch.Tensor, n_total: int) -> torch.Tensor:
    """Single-write scatter-or-zero of ``src_2d [n_live, H]`` into ``[n_total, H]`` without double-writing HBM."""
    n_cols = src_2d.shape[-1]
    if not src_2d.is_cuda or n_total == 0 or n_cols == 0:
        out = torch.zeros((n_total, n_cols), device=src_2d.device, dtype=src_2d.dtype)
        if live_idx.numel() > 0:
            out.index_copy_(0, live_idx, src_2d)
        return out
    src_c = src_2d if src_2d.is_contiguous() else src_2d.contiguous()
    idx_c = live_idx if live_idx.is_contiguous() else live_idx.contiguous()
    n_live = idx_c.numel()
    inv = torch.full((n_total,), -1, dtype=torch.int32, device=src_c.device)
    dev_idx = src_c.device.index or 0
    if n_live > 0:
        f_blk = 1024
        f_grid = triton.cdiv(n_live, f_blk)
        f_align = ((idx_c.data_ptr() | inv.data_ptr()) & 15) | ((n_live | n_total) >> 31)
        f_key = (_fill_inv_from_idx_kernel, dev_idx, idx_c.dtype, f_blk)
        f_args = (idx_c, inv, n_live, n_total)
        if not try_direct_launch(_fill_inv_from_idx_kernel, f_grid, 1, 1, f_key, dev_idx, f_align, f_args):
            launch_triton_kernel(
                _fill_inv_from_idx_kernel,
                (f_grid,),
                f_key,
                dev_idx,
                f_align,
                f_args,
                {"BLOCK": f_blk, "num_warps": 4},
            )
    return _scatter_live_rows_with_inv(src_c, inv, n_total)


def _has_cuda_headroom(device: torch.device, needed_bytes: int) -> bool:
    """Check PyTorch caching-allocator free blocks first so steady-state steps avoid ``cuMemGetInfo`` driver locks."""
    cached_free = max(0, torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device))
    if cached_free >= needed_bytes:
        return True
    free_bytes, _ = torch.cuda.mem_get_info(device)
    return int(free_bytes + cached_free) >= needed_bytes


def _launch_live_selective_log_softmax_bwd(
    grad_out_flat: torch.Tensor,
    logits_2d: torch.Tensor,
    live_c_rows: torch.Tensor,
    live_s_rows: torch.Tensor,
    index_flat: torch.Tensor,
    lse: torch.Tensor,
    *,
    logit_scale: float,
    inv_scale_cap: float,
    softcap: float,
    has_softcap: bool,
    n_live_dev: torch.Tensor | None = None,
) -> torch.Tensor:
    n_grid = int(live_c_rows.numel())
    vocab_size = logits_2d.shape[-1]
    grad_live = torch.empty((n_grid, vocab_size), device=logits_2d.device, dtype=logits_2d.dtype)
    if n_grid == 0:
        return grad_live
    if live_s_rows.dtype != live_c_rows.dtype:
        live_s_rows = live_s_rows.to(live_c_rows.dtype)
    use_live_limit = n_live_dev is not None
    n_live_arg = n_live_dev if n_live_dev is not None else live_c_rows
    block, num_warps = _select_block(vocab_size)
    full_end = (vocab_size // block) * block
    dev_idx = logits_2d.device.index or 0
    align_or = (
        (
            grad_out_flat.data_ptr()
            | logits_2d.data_ptr()
            | live_c_rows.data_ptr()
            | live_s_rows.data_ptr()
            | index_flat.data_ptr()
            | lse.data_ptr()
            | grad_live.data_ptr()
            | n_live_arg.data_ptr()
        )
        & 15
    ) | ((n_grid | vocab_size | logits_2d.shape[0]) >> 31)
    key = (
        _live_selective_log_softmax_bwd_kernel,
        dev_idx,
        grad_out_flat.dtype,
        logits_2d.dtype,
        live_c_rows.dtype,
        live_s_rows.dtype,
        index_flat.dtype,
        n_live_arg.dtype,
        has_softcap,
        use_live_limit,
        block,
        num_warps,
    )
    args = (
        grad_out_flat,
        logits_2d,
        live_c_rows,
        live_s_rows,
        index_flat,
        lse,
        grad_live,
        n_live_arg,
        vocab_size,
        full_end,
        logit_scale,
        inv_scale_cap,
        softcap,
    )
    if not try_direct_launch(_live_selective_log_softmax_bwd_kernel, n_grid, 1, 1, key, dev_idx, align_or, args):
        launch_triton_kernel(
            _live_selective_log_softmax_bwd_kernel,
            (n_grid,),
            key,
            dev_idx,
            align_or,
            args,
            {"HAS_SOFTCAP": has_softcap, "USE_LIVE_LIMIT": use_live_limit, "BLOCK": block, "num_warps": num_warps},
        )
    return grad_live


@dataclass(slots=True)
class _InplaceBwdState:
    """Tracks single-consumer eligibility for overwriting ``_CompactLogits._compact`` in place during backward."""

    allowed: bool
    claimed: bool
    data_ptr: int
    consumed: bool = False


@dataclass(slots=True)
class _LiveRowGradBridge:
    """Carries live-row backward gradients from ``selective_log_softmax`` to :class:`_DeferredHeadLinear` so dead
    ``grad_out == 0`` rows skip both vocab zero-writes and ``lm_head`` backward GEMMs."""

    active: bool
    claimed: bool
    data_ptr: int = 0
    grad_fn_id: int = 0
    grad_ready: bool = False
    live_idx: torch.Tensor | None = None
    inv_live: torch.Tensor | None = None
    grad_live: torch.Tensor | None = None


class _DeferredHeadLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden: torch.Tensor, weight: torch.Tensor, bridge: _LiveRowGradBridge) -> torch.Tensor:
        out = F.linear(hidden, weight)
        bridge.data_ptr = out.data_ptr()
        ctx.save_for_backward(hidden, weight)
        ctx.bridge = bridge
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        hidden, weight = ctx.saved_tensors
        bridge = ctx.bridge
        h_2d = hidden.reshape(-1, hidden.shape[-1])
        if bridge is not None and bridge.grad_ready:
            live_idx = bridge.live_idx
            inv_live = bridge.inv_live
            grad_live = bridge.grad_live
            bridge.live_idx = None
            bridge.inv_live = None
            bridge.grad_live = None
            bridge.grad_ready = False
            n_live = int(live_idx.numel()) if live_idx is not None else 0
            if n_live == 0:
                d_h = (
                    torch.zeros_like(hidden, memory_format=torch.contiguous_format)
                    if ctx.needs_input_grad[0]
                    else None
                )
                d_w = torch.zeros_like(weight) if ctx.needs_input_grad[1] else None
                return d_h, d_w, None
            assert grad_live is not None and live_idx is not None
            d_h = None
            if ctx.needs_input_grad[0]:
                w_mm = weight if weight.dtype == grad_live.dtype else weight.to(grad_live.dtype)
                d_h_live = torch.mm(grad_live, w_mm)
                if d_h_live.dtype != hidden.dtype:
                    d_h_live = d_h_live.to(hidden.dtype)
                if inv_live is not None and inv_live.numel() == h_2d.shape[0]:
                    d_h_2d = _scatter_live_rows_with_inv(d_h_live, inv_live, h_2d.shape[0])
                else:
                    d_h_2d = _scatter_live_rows(d_h_live, live_idx, h_2d.shape[0])
                d_h = d_h_2d.view_as(hidden)
            d_w = None
            if ctx.needs_input_grad[1]:
                h_live = h_2d.index_select(0, live_idx)
                if h_live.dtype != grad_live.dtype:
                    h_live = h_live.to(grad_live.dtype)
                d_w = torch.mm(grad_live.t(), h_live)
                if d_w.dtype != weight.dtype:
                    d_w = d_w.to(weight.dtype)
            return d_h, d_w, None

        go_2d = grad_output.reshape(-1, grad_output.shape[-1])
        d_h = None
        if ctx.needs_input_grad[0]:
            w_mm = weight if weight.dtype == go_2d.dtype else weight.to(go_2d.dtype)
            d_h_2d = torch.mm(go_2d, w_mm)
            d_h = (d_h_2d.to(hidden.dtype) if d_h_2d.dtype != hidden.dtype else d_h_2d).view_as(hidden)
        d_w = None
        if ctx.needs_input_grad[1]:
            h_mm = h_2d if h_2d.dtype == go_2d.dtype else h_2d.to(go_2d.dtype)
            d_w = torch.mm(go_2d.t(), h_mm)
            if d_w.dtype != weight.dtype:
                d_w = d_w.to(weight.dtype)
        return d_h, d_w, None


def deferred_head_linear(hidden: torch.Tensor, weight: torch.Tensor) -> tuple[torch.Tensor, _LiveRowGradBridge]:
    """Run bias-free ``F.linear(hidden, weight)`` paired with a live-row backward bridge for ``_CompactLogits``."""
    bridge = _LiveRowGradBridge(active=True, claimed=False)
    out = _DeferredHeadLinear.apply(hidden, weight, bridge)
    bridge.grad_fn_id = id(out.grad_fn) if out.grad_fn is not None else 0
    return out, bridge


class _FusedCompactSelectiveLogSoftmax(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        compact: torch.Tensor,
        active_idx: torch.Tensor,
        inv_idx_slice: torch.Tensor,
        full_seq: int,
        t_start: int,
        t_end: int,
        index: torch.Tensor,
        row_mask: torch.Tensor | None,
        logit_scale: float = 1.0,
        softcap: float = 0.0,
        has_softcap: bool = False,
        inplace_state: _InplaceBwdState | None = None,
        live_bridge: _LiveRowGradBridge | None = None,
    ) -> torch.Tensor:
        compact_c = compact.contiguous()
        active_c = active_idx.contiguous()
        inv_flat = inv_idx_slice.contiguous().reshape(-1)
        out, lse, index_flat, row_mask_flat = _compact_selective_log_softmax_fwd_impl(
            compact_c,
            inv_flat,
            index,
            row_mask,
            write_lse=True,
            logit_scale=logit_scale,
            softcap=softcap,
            has_softcap=has_softcap,
        )
        ctx.save_for_backward(compact_c, active_c, index_flat, lse, row_mask_flat)
        ctx.full_seq = full_seq
        ctx.t_start = t_start
        ctx.t_end = t_end
        ctx.has_row_mask = row_mask is not None
        ctx.logit_scale = logit_scale
        ctx.softcap = softcap
        ctx.has_softcap = has_softcap
        ctx.inplace_state = (
            inplace_state
            if inplace_state is not None
            and compact_c.data_ptr() == compact.data_ptr()
            and compact_c.data_ptr() == inplace_state.data_ptr
            else None
        )
        ctx.live_bridge = (
            live_bridge
            if live_bridge is not None
            and compact_c.data_ptr() == compact.data_ptr()
            and compact_c.data_ptr() == live_bridge.data_ptr
            else None
        )
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        compact_c, active_c, index_flat, lse, row_mask_flat = ctx.saved_tensors
        full_seq = ctx.full_seq
        t_start = ctx.t_start
        t_end = ctx.t_end
        has_row_mask = ctx.has_row_mask
        has_softcap = ctx.has_softcap
        logit_scale = ctx.logit_scale
        softcap = ctx.softcap
        inv_scale_cap = (logit_scale / softcap) if has_softcap else 0.0
        n_act, vocab_size = compact_c.shape
        grad_out_flat = grad_out.contiguous().reshape(-1)

        live_bridge = ctx.live_bridge
        if (
            live_bridge is not None
            and live_bridge.active
            and compact_c.is_contiguous()
            and compact_c.data_ptr() == live_bridge.data_ptr
            and not torch.cuda.is_current_stream_capturing()
        ):
            live_bridge.active = False
            live_mask, s_rows_all = _build_compact_live_mask(
                active_c,
                grad_out_flat,
                row_mask_flat,
                full_seq=full_seq,
                t_start=t_start,
                t_end=t_end,
                has_row_mask=has_row_mask,
            )
            if n_act == 0:
                live_bridge.live_idx = torch.empty((0,), dtype=torch.int64, device=compact_c.device)
                live_bridge.inv_live = None
                live_bridge.grad_live = None
                live_bridge.grad_ready = True
                return compact_c.detach(), None, None, None, None, None, None, None, None, None, None, None, None
            pos = torch.cumsum(live_mask, dim=0, dtype=torch.int32)
            n_live = int(pos[-1].item())
            if n_live == 0:
                live_bridge.live_idx = torch.empty((0,), dtype=torch.int64, device=compact_c.device)
                live_bridge.inv_live = None
                live_bridge.grad_live = None
                live_bridge.grad_ready = True
                return compact_c.detach(), None, None, None, None, None, None, None, None, None, None, None, None
            if n_live <= int(_LIVE_BWD_MAX_RATIO * n_act):
                grad_live_bytes = n_live * vocab_size * compact_c.element_size()
                if _has_cuda_headroom(compact_c.device, grad_live_bytes + _LIVE_BWD_VRAM_MARGIN_BYTES):
                    live_c_rows, live_s_rows, inv_live = _build_compact_live_maps_from_cumsum(
                        live_mask, pos, s_rows_all, n_live
                    )
                    grad_live = _launch_live_selective_log_softmax_bwd(
                        grad_out_flat,
                        compact_c,
                        live_c_rows,
                        live_s_rows,
                        index_flat,
                        lse,
                        logit_scale=logit_scale,
                        inv_scale_cap=inv_scale_cap,
                        softcap=softcap,
                        has_softcap=has_softcap,
                    )
                    live_bridge.live_idx = live_c_rows
                    live_bridge.inv_live = inv_live
                    live_bridge.grad_live = grad_live
                    live_bridge.grad_ready = True
                    return compact_c.detach(), None, None, None, None, None, None, None, None, None, None, None, None

        inplace_state = ctx.inplace_state
        if (
            inplace_state is not None
            and inplace_state.allowed
            and compact_c.is_contiguous()
            and compact_c.data_ptr() == inplace_state.data_ptr
        ):
            inplace_state.allowed = False
            inplace_state.consumed = True
            grad_compact = compact_c.detach()
            # Bump compact_c._version so any retain_graph=True second backward raises PyTorch's saved-tensor
            # version error instead of silently reading overwritten gradients as forward logits.
            grad_compact[:0].zero_()
        else:
            grad_compact = torch.empty_like(compact_c)

        _launch_compact_selective_log_softmax_bwd(
            grad_out_flat,
            compact_c,
            active_c,
            index_flat,
            lse,
            row_mask_flat,
            grad_compact,
            full_seq=full_seq,
            t_start=t_start,
            t_end=t_end,
            logit_scale=logit_scale,
            inv_scale_cap=inv_scale_cap,
            softcap=softcap,
            has_row_mask=has_row_mask,
            has_softcap=has_softcap,
        )
        return grad_compact, None, None, None, None, None, None, None, None, None, None, None, None


def _launch_compact_selective_log_softmax_bwd(
    grad_out_flat: torch.Tensor,
    compact_c: torch.Tensor,
    active_c: torch.Tensor,
    index_flat: torch.Tensor,
    lse: torch.Tensor,
    row_mask_flat: torch.Tensor,
    grad_compact: torch.Tensor,
    *,
    full_seq: int,
    t_start: int,
    t_end: int,
    logit_scale: float,
    inv_scale_cap: float,
    softcap: float,
    has_row_mask: bool,
    has_softcap: bool,
) -> None:
    n_act, vocab_size = compact_c.shape
    block, num_warps = _select_block(vocab_size)
    full_end = (vocab_size // block) * block
    dev_idx = compact_c.device.index or 0
    align_or = (
        (
            grad_out_flat.data_ptr()
            | compact_c.data_ptr()
            | active_c.data_ptr()
            | index_flat.data_ptr()
            | lse.data_ptr()
            | row_mask_flat.data_ptr()
            | grad_compact.data_ptr()
        )
        & 15
    ) | ((n_act | vocab_size | full_seq) >> 31)
    key = (
        _compact_selective_log_softmax_bwd_kernel,
        dev_idx,
        grad_out_flat.dtype,
        compact_c.dtype,
        active_c.dtype,
        index_flat.dtype,
        row_mask_flat.dtype,
        has_row_mask,
        has_softcap,
        block,
        num_warps,
    )
    args = (
        grad_out_flat,
        compact_c,
        active_c,
        index_flat,
        lse,
        row_mask_flat,
        grad_compact,
        full_seq,
        t_start,
        t_end,
        vocab_size,
        full_end,
        logit_scale,
        inv_scale_cap,
        softcap,
    )
    if not try_direct_launch(_compact_selective_log_softmax_bwd_kernel, n_act, 1, 1, key, dev_idx, align_or, args):
        launch_triton_kernel(
            _compact_selective_log_softmax_bwd_kernel,
            (n_act,),
            key,
            dev_idx,
            align_or,
            args,
            {"HAS_ROW_MASK": has_row_mask, "HAS_SOFTCAP": has_softcap, "BLOCK": block, "num_warps": num_warps},
        )


class _CompactLogits:
    """Zero-scatter / deferred-softcap ``[B, T, V]`` logits container holding either active rows ``[N_act, V]`` or
    raw dense logits ``[B, L, V]`` with optional fused ``(logit_scale, softcap)``.

    Registered as a PyTorch pytree node with ``_compact`` as its sole tensor leaf so FSDP2's post-forward hook and
    Halo's lockstep backward cleanup attach directly to the real autograd tensor without wrapper subclass dispatch.
    Supports O(1) sequence slicing (``logits[:, :-1, :]``, ``logits[:, -K:]``) and direct consumption by
    :func:`fused_selective_log_softmax`, falling back transparently to materialization on any other op.
    """

    __slots__ = (
        "_compact",
        "_active_idx",
        "_inv_idx_2d",
        "_t_start",
        "_t_end",
        "_scatter_fn",
        "_logit_scale",
        "_softcap",
        "_transform_fn",
        "_inplace_state",
        "_live_bridge",
    )

    def __init__(
        self,
        compact: torch.Tensor,
        active_idx: torch.Tensor | None,
        inv_idx_2d: torch.Tensor | None,
        t_start: int,
        t_end: int,
        scatter_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor, int], torch.Tensor] | None,
        logit_scale: float | None = None,
        softcap: float | None = None,
        transform_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        inplace_state: _InplaceBwdState | None = None,
        live_bridge: _LiveRowGradBridge | None = None,
    ) -> None:
        self._compact = compact
        self._active_idx = active_idx
        self._inv_idx_2d = inv_idx_2d
        self._t_start = t_start
        self._t_end = t_end
        self._scatter_fn = scatter_fn
        self._logit_scale = logit_scale
        self._softcap = softcap
        self._transform_fn = transform_fn
        self._inplace_state = inplace_state
        self._live_bridge = live_bridge

    @property
    def shape(self) -> torch.Size:
        batch = self._inv_idx_2d.shape[0] if self._inv_idx_2d is not None else self._compact.shape[0]
        return torch.Size((batch, self._t_end - self._t_start, self._compact.shape[-1]))

    @property
    def dtype(self) -> torch.dtype:
        return self._compact.dtype

    @property
    def device(self) -> torch.device:
        return self._compact.device

    @property
    def ndim(self) -> int:
        return 3

    @property
    def requires_grad(self) -> bool:
        return self._compact.requires_grad

    @property
    def is_cuda(self) -> bool:
        return self._compact.is_cuda

    def dim(self) -> int:
        return 3

    def numel(self) -> int:
        s = self.shape
        return s[0] * s[1] * s[2]

    def size(self, dim: int | None = None):
        return self.shape if dim is None else self.shape[dim]

    def __len__(self) -> int:
        return self._inv_idx_2d.shape[0] if self._inv_idx_2d is not None else self._compact.shape[0]

    def __iter__(self):
        return iter(self._materialize())

    def detach(self) -> _CompactLogits:
        if self._inplace_state is not None:
            if self._inplace_state.consumed:
                raise RuntimeError("Cannot detach _CompactLogits after backward consumed its buffer in place.")
            self._inplace_state.allowed = False
        if self._live_bridge is not None:
            self._live_bridge.active = False
        return _CompactLogits(
            self._compact.detach(),
            self._active_idx,
            self._inv_idx_2d,
            self._t_start,
            self._t_end,
            self._scatter_fn,
            self._logit_scale,
            self._softcap,
            self._transform_fn,
        )

    def _materialize(self) -> torch.Tensor:
        if self._inplace_state is not None:
            if self._inplace_state.consumed:
                raise RuntimeError("Cannot read _CompactLogits after backward consumed its buffer in place.")
            self._inplace_state.allowed = False
        if self._live_bridge is not None:
            self._live_bridge.active = False
        if self._inv_idx_2d is None:
            raw = (
                self._compact
                if (self._t_start == 0 and self._t_end == self._compact.shape[1])
                else self._compact[:, self._t_start : self._t_end, :]
            )
            return self._transform_fn(raw) if self._transform_fn is not None else raw
        src = self._transform_fn(self._compact) if self._transform_fn is not None else self._compact
        assert self._scatter_fn is not None and self._active_idx is not None
        batch, full_seq = self._inv_idx_2d.shape
        full = self._scatter_fn(src, self._active_idx, self._inv_idx_2d.reshape(-1), batch * full_seq).view(
            batch, full_seq, src.shape[-1]
        )
        if self._t_start == 0 and self._t_end == full_seq:
            return full
        return full[:, self._t_start : self._t_end, :]

    def __getitem__(self, key):
        if (
            isinstance(key, tuple)
            and len(key) in (2, 3)
            and key[0] == slice(None)
            and isinstance(key[1], slice)
            and (key[1].step is None or key[1].step == 1)
            and (len(key) == 2 or key[2] == slice(None))
        ):
            cur_len = self._t_end - self._t_start
            s_start, s_stop, _ = key[1].indices(cur_len)
            s_stop = max(s_start, s_stop)
            return _CompactLogits(
                self._compact,
                self._active_idx,
                self._inv_idx_2d,
                self._t_start + s_start,
                self._t_start + s_stop,
                self._scatter_fn,
                self._logit_scale,
                self._softcap,
                self._transform_fn,
                self._inplace_state,
                self._live_bridge,
            )
        return self._materialize()[key]

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        if kwargs is None:
            kwargs = {}

        def _unwrap(obj):
            if isinstance(obj, cls):
                return obj._materialize()
            if isinstance(obj, tuple):
                return tuple(_unwrap(x) for x in obj)
            if isinstance(obj, list):
                return [_unwrap(x) for x in obj]
            return obj

        mat_args = tuple(_unwrap(a) for a in args)
        mat_kwargs = {k: _unwrap(v) for k, v in kwargs.items()}
        return func(*mat_args, **mat_kwargs)

    def __getattr__(self, name: str):
        if name.startswith("__"):
            raise AttributeError(name)
        return getattr(self._materialize(), name)

    def __neg__(self):
        return -self._materialize()

    def __add__(self, other):
        return self._materialize() + (other._materialize() if isinstance(other, _CompactLogits) else other)

    def __radd__(self, other):
        return other + self._materialize()

    def __sub__(self, other):
        return self._materialize() - (other._materialize() if isinstance(other, _CompactLogits) else other)

    def __rsub__(self, other):
        return other - self._materialize()

    def __mul__(self, other):
        return self._materialize() * (other._materialize() if isinstance(other, _CompactLogits) else other)

    def __rmul__(self, other):
        return other * self._materialize()

    def __truediv__(self, other):
        return self._materialize() / (other._materialize() if isinstance(other, _CompactLogits) else other)

    def __rtruediv__(self, other):
        return other / self._materialize()


def _flatten_compact_logits(obj: _CompactLogits):
    return [obj._compact], (
        obj._active_idx,
        obj._inv_idx_2d,
        obj._t_start,
        obj._t_end,
        obj._scatter_fn,
        obj._logit_scale,
        obj._softcap,
        obj._transform_fn,
        obj._inplace_state,
        obj._live_bridge,
    )


def _unflatten_compact_logits(children, context):
    leaf = children[0]
    inplace_state = context[-2]
    live_bridge = context[-1]
    if inplace_state is not None and (
        not isinstance(leaf, torch.Tensor)
        or leaf.data_ptr() != inplace_state.data_ptr
        or not leaf.requires_grad
        or not leaf.is_contiguous()
    ):
        inplace_state.allowed = False
        inplace_state = None
    if live_bridge is not None and (
        not isinstance(leaf, torch.Tensor)
        or leaf.data_ptr() != live_bridge.data_ptr
        or id(leaf.grad_fn) != live_bridge.grad_fn_id
        or bool(getattr(leaf, "_backward_hooks", None))
        or not leaf.requires_grad
        or not leaf.is_contiguous()
    ):
        live_bridge.active = False
        live_bridge = None
    return _CompactLogits(leaf, *context[:-2], inplace_state, live_bridge)


torch_pytree.register_pytree_node(_CompactLogits, _flatten_compact_logits, _unflatten_compact_logits)


def build_compact_logits(
    compact: torch.Tensor,
    active_idx: torch.Tensor,
    inv_idx_2d: torch.Tensor,
    *,
    scatter_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor, int], torch.Tensor],
    logit_scale: float | None = None,
    softcap: float | None = None,
    transform_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    consume_in_bwd: bool = False,
    live_bridge: _LiveRowGradBridge | None = None,
) -> _CompactLogits:
    """Wrap active-row logits ``[N_act, V]`` as a zero-scatter ``[B, L, V]`` view with optional fused softcap.
    When ``consume_in_bwd=True`` (fresh unaliased non-leaf, non-view ``nn.Linear`` output), single-consumer backward
    overwrites ``compact`` in place to save 1-2 GiB peak VRAM."""
    allow_inplace = bool(
        consume_in_bwd
        and compact.requires_grad
        and compact.is_contiguous()
        and not compact.is_leaf
        and not compact._is_view()
    )
    return _CompactLogits(
        compact,
        active_idx,
        inv_idx_2d,
        0,
        inv_idx_2d.shape[1],
        scatter_fn,
        logit_scale=logit_scale,
        softcap=softcap,
        transform_fn=transform_fn,
        inplace_state=_InplaceBwdState(allowed=True, claimed=False, data_ptr=compact.data_ptr())
        if allow_inplace
        else None,
        live_bridge=live_bridge
        if (
            live_bridge is not None
            and compact.requires_grad
            and compact.data_ptr() == live_bridge.data_ptr
            and id(compact.grad_fn) == live_bridge.grad_fn_id
            and not getattr(compact, "_backward_hooks", None)
        )
        else None,
    )


def build_deferred_softcap_logits(
    raw_logits: torch.Tensor,
    *,
    logit_scale: float | None,
    softcap: float,
    transform_fn: Callable[[torch.Tensor], torch.Tensor],
    consume_in_bwd: bool = False,
    live_bridge: _LiveRowGradBridge | None = None,
) -> _CompactLogits:
    """Wrap dense raw logits ``[B, L, V]`` so :func:`fused_selective_log_softmax` fuses ``(logit_scale, softcap)`` in
    one pass without materializing intermediate transformed logits or softcap backward buffers. When
    ``consume_in_bwd=True`` (fresh unaliased 3D ``nn.Linear`` output or its full-size contiguous view), single-consumer
    backward overwrites ``raw_logits`` in place and bypasses ``SliceBackward0``."""
    if not (float(softcap) > 0.0):
        raise ValueError(f"build_deferred_softcap_logits requires softcap > 0, got {softcap!r}")
    allow_inplace = bool(
        consume_in_bwd
        and raw_logits.requires_grad
        and raw_logits.is_contiguous()
        and not raw_logits.is_leaf
        and (
            not raw_logits._is_view()
            or (
                raw_logits._base is not None
                and not raw_logits._base.is_leaf
                and raw_logits._base.numel() == raw_logits.numel()
            )
        )
    )
    return _CompactLogits(
        raw_logits,
        None,
        None,
        0,
        raw_logits.shape[1],
        None,
        logit_scale=logit_scale,
        softcap=softcap,
        transform_fn=transform_fn,
        inplace_state=_InplaceBwdState(allowed=True, claimed=False, data_ptr=raw_logits.data_ptr())
        if allow_inplace
        else None,
        live_bridge=live_bridge
        if (
            live_bridge is not None
            and raw_logits.requires_grad
            and raw_logits.data_ptr() == live_bridge.data_ptr
            and id(raw_logits.grad_fn) == live_bridge.grad_fn_id
            and not getattr(raw_logits, "_backward_hooks", None)
        )
        else None,
    )


def _fallback_selective_log_softmax(
    logits: torch.Tensor, index: torch.Tensor, row_mask: torch.Tensor | None = None
) -> torch.Tensor:
    if logits.dtype in (torch.float32, torch.float64):
        selected_logits = torch.gather(logits, dim=-1, index=index.unsqueeze(-1)).squeeze(-1)
        logsumexp_values = torch.stack([torch.logsumexp(lg, dim=-1) for lg in logits])
        per_token_logps = selected_logits - logsumexp_values
    else:
        per_token_logps = torch.stack(
            [
                F.log_softmax(row, dim=-1).gather(-1, idx.unsqueeze(-1)).squeeze(-1)
                for row, idx in zip(logits, index, strict=False)
            ]
        )
    if row_mask is not None:
        per_token_logps = per_token_logps.masked_fill(row_mask == 0, 0.0)
    return per_token_logps


def fused_selective_log_softmax(
    logits: torch.Tensor,
    index: torch.Tensor,
    row_mask: torch.Tensor | None = None,
    *,
    fallback: Callable[..., torch.Tensor] | None = None,
) -> torch.Tensor:
    """Drop-in fused Triton ``selective_log_softmax`` matching TRL's contract (fp32 log-probs on CUDA matching TRL's
    Triton kernel, compute-dtype fallback off CUDA, optional ``row_mask``)."""
    if isinstance(logits, _CompactLogits):
        compact = logits._compact
        has_softcap = logits._softcap is not None and float(logits._softcap) > 0.0
        logit_scale = 1.0 if logits._logit_scale is None else float(logits._logit_scale)
        softcap = float(logits._softcap) if has_softcap else 0.0
        if (
            uses_fused_selective_log_softmax()
            and compact.is_cuda
            and index.device == compact.device
            and index.shape == logits.shape[:-1]
            and compact.dtype in _SUPPORTED_DTYPES
            and index.dtype in (torch.int64, torch.int32)
            and compact.numel() > 0
            and compact.shape[-1] > 0
            and logits.shape[1] > 0
            and not hasattr(compact, "_local_tensor")
            and not torch.compiler.is_compiling()
            and (logits._transform_fn is None or has_softcap)
            and (has_softcap or logit_scale == 1.0)
            and (row_mask is None or (row_mask.device == compact.device and row_mask.shape == index.shape))
        ):
            if logits._inv_idx_2d is not None and logits._active_idx is not None:
                inplace_state = logits._inplace_state
                if inplace_state is not None and inplace_state.consumed:
                    raise RuntimeError(
                        "Cannot run fused_selective_log_softmax on _CompactLogits after backward consumed its "
                        "buffer in place."
                    )
                inv_slice = logits._inv_idx_2d[:, logits._t_start : logits._t_end]
                if not (torch.is_grad_enabled() and compact.requires_grad):
                    out, _, _, _ = _compact_selective_log_softmax_fwd_impl(
                        compact.contiguous(),
                        inv_slice.contiguous().reshape(-1),
                        index,
                        row_mask,
                        write_lse=False,
                        logit_scale=logit_scale,
                        softcap=softcap,
                        has_softcap=has_softcap,
                    )
                    return out
                if inplace_state is not None:
                    if inplace_state.claimed:
                        inplace_state.allowed = False
                        inplace_state = None
                    else:
                        inplace_state.claimed = True
                live_bridge = logits._live_bridge
                if live_bridge is not None:
                    if (
                        live_bridge.claimed
                        or id(compact.grad_fn) != live_bridge.grad_fn_id
                        or bool(getattr(compact, "_backward_hooks", None))
                    ):
                        live_bridge.active = False
                        live_bridge = None
                    else:
                        live_bridge.claimed = True
                return _FusedCompactSelectiveLogSoftmax.apply(
                    compact,
                    logits._active_idx,
                    inv_slice,
                    logits._inv_idx_2d.shape[1],
                    logits._t_start,
                    logits._t_end,
                    index,
                    row_mask,
                    logit_scale,
                    softcap,
                    has_softcap,
                    inplace_state,
                    live_bridge,
                )
            if compact.ndim == 3 and compact.stride(-1) == 1:
                inplace_state = logits._inplace_state
                if inplace_state is not None and inplace_state.consumed:
                    raise RuntimeError(
                        "Cannot run fused_selective_log_softmax on _CompactLogits after backward consumed its "
                        "buffer in place."
                    )
                if not (torch.is_grad_enabled() and compact.requires_grad):
                    sliced = compact[:, logits._t_start : logits._t_end, :]
                    out, _, _, _ = _selective_log_softmax_fwd_impl(
                        sliced,
                        index,
                        row_mask,
                        None,
                        write_lse=False,
                        logit_scale=logit_scale,
                        softcap=softcap,
                        has_softcap=has_softcap,
                    )
                    return out
                if inplace_state is not None:
                    if inplace_state.claimed:
                        inplace_state.allowed = False
                        inplace_state = None
                    else:
                        inplace_state.claimed = True
                live_bridge = logits._live_bridge
                if live_bridge is not None:
                    if (
                        live_bridge.claimed
                        or id(compact.grad_fn) != live_bridge.grad_fn_id
                        or bool(getattr(compact, "_backward_hooks", None))
                    ):
                        live_bridge.active = False
                        live_bridge = None
                    else:
                        live_bridge.claimed = True
                return _FusedSelectiveLogSoftmax.apply(
                    compact,
                    index,
                    row_mask,
                    None,
                    logit_scale,
                    softcap,
                    has_softcap,
                    logits._t_start,
                    logits._t_end,
                    inplace_state,
                    live_bridge,
                )
        logits = logits._materialize()
    if (
        uses_fused_selective_log_softmax()
        and logits.is_cuda
        and index.device == logits.device
        and logits.ndim in (2, 3)
        and index.shape == logits.shape[:-1]
        and logits.dtype in _SUPPORTED_DTYPES
        and index.dtype in (torch.int64, torch.int32)
        and logits.stride(-1) == 1
        and logits.numel() > 0
        and logits.shape[-1] > 0
        and not hasattr(logits, "_local_tensor")
        and not torch.compiler.is_compiling()
        and (row_mask is None or (row_mask.device == logits.device and row_mask.shape == index.shape))
    ):
        active_mask = _resolve_active_mask(logits)
        if not (torch.is_grad_enabled() and logits.requires_grad):
            out, _, _, _ = _selective_log_softmax_fwd_impl(logits, index, row_mask, active_mask, write_lse=False)
            return out
        return _FusedSelectiveLogSoftmax.apply(logits, index, row_mask, active_mask)
    if fallback is not None:
        return fallback(logits, index) if row_mask is None else fallback(logits, index, row_mask=row_mask)
    return _fallback_selective_log_softmax(logits, index, row_mask=row_mask)


def _tag_warmup(fn: Callable[[], None], weight: int) -> Callable[[], None]:
    fn._halo_warmup_weight = weight  # type: ignore[attr-defined]
    return fn


def build_selective_log_softmax_warmup_units(
    device: torch.device,
    dtype: torch.dtype,
    vocab_size: int,
    *,
    warm_no_grad: bool = True,
    softcap: float | None = None,
    logit_scale: float | None = None,
    compact_only: bool = False,
) -> list[Callable[[], None]]:
    """Build atomic 1-kernel Triton ``selective_log_softmax`` warmup units (tagged with LPT priority weights) so
    sibling ranks sharing ``TRITON_CACHE_DIR`` compile every heavy ``BLOCK=4096`` kernel in one parallel wave."""
    if not uses_fused_selective_log_softmax() or device.type != "cuda" or dtype not in _SUPPORTED_DTYPES:
        return []
    if vocab_size < 1:
        return []
    v_warm = min(_BLOCK_SIZE, triton.next_power_of_2(vocab_size))
    has_sc = softcap is not None and float(softcap) > 0.0
    sc_val = float(softcap) if has_sc else 0.0
    ls_val = 1.0 if logit_scale is None else float(logit_scale)
    units: list[Callable[[], None]] = []

    def _add_dense_units(has_softcap: bool) -> None:
        def _run_fwd(v=v_warm, dev=device, dt=dtype, sc=sc_val, ls=ls_val, hsc=has_softcap):
            logits = torch.zeros((1, 2, v), device=dev, dtype=dt)
            idx = torch.zeros((1, 2), device=dev, dtype=torch.long)
            _selective_log_softmax_fwd_impl(
                logits, idx, None, None, write_lse=True, logit_scale=ls, softcap=sc, has_softcap=hsc
            )

        def _run_bwd(v=v_warm, dev=device, dt=dtype, sc=sc_val, ls=ls_val, hsc=has_softcap):
            logits = torch.zeros((1, 2, v), device=dev, dtype=dt)
            grad_view = torch.empty_like(logits)
            idx = torch.zeros((2,), device=dev, dtype=torch.long)
            _launch_selective_log_softmax_bwd(
                torch.ones((2,), device=dev, dtype=torch.float32),
                logits,
                idx,
                torch.zeros((2,), device=dev, dtype=torch.float32),
                idx,
                grad_view,
                n_rows=2,
                seq_len=2,
                stride_b=logits.stride(0),
                stride_t=logits.stride(1),
                dstride_b=grad_view.stride(0),
                dstride_t=grad_view.stride(1),
                vocab_size=v,
                logit_scale=ls,
                inv_scale_cap=(ls / sc) if hsc else 0.0,
                softcap=sc,
                has_row_mask=False,
                has_softcap=hsc,
            )

        units.extend((_tag_warmup(_run_fwd, 10), _tag_warmup(_run_bwd, 10)))
        if warm_no_grad:

            def _run_ng(v=v_warm, dev=device, dt=dtype, sc=sc_val, ls=ls_val, hsc=has_softcap):
                logits = torch.zeros((1, 2, v), device=dev, dtype=dt)
                idx = torch.zeros((1, 2), device=dev, dtype=torch.long)
                with torch.no_grad():
                    _selective_log_softmax_fwd_impl(
                        logits, idx, None, None, write_lse=False, logit_scale=ls, softcap=sc, has_softcap=hsc
                    )

            units.append(_tag_warmup(_run_ng, 9))

    def _add_active_units() -> None:
        # Active-mask backward shares the exact _selective_log_softmax_bwd_kernel specialization warmed by _add_dense_units.
        def _run_fwd(v=v_warm, dev=device, dt=dtype):
            logits = torch.zeros((1, 2, v), device=dev, dtype=dt)
            idx = torch.zeros((1, 2), device=dev, dtype=torch.long)
            active = torch.tensor([[True, False]], device=dev, dtype=torch.bool)
            _selective_log_softmax_fwd_impl(logits, idx, None, active, write_lse=True)

        units.append(_tag_warmup(_run_fwd, 10))
        if warm_no_grad:

            def _run_ng(v=v_warm, dev=device, dt=dtype):
                logits = torch.zeros((1, 2, v), device=dev, dtype=dt)
                idx = torch.zeros((1, 2), device=dev, dtype=torch.long)
                active = torch.tensor([[True, False]], device=dev, dtype=torch.bool)
                with torch.no_grad():
                    _selective_log_softmax_fwd_impl(logits, idx, None, active, write_lse=False)

            units.append(_tag_warmup(_run_ng, 9))

    def _add_compact_units(has_softcap: bool) -> None:
        def _run_fwd(v=v_warm, dev=device, dt=dtype, sc=sc_val, ls=ls_val, hsc=has_softcap):
            idx = torch.zeros((1, 2), device=dev, dtype=torch.long)
            compact = torch.zeros((1, v), device=dev, dtype=dt)
            inv_slice = torch.tensor([0, -1], device=dev, dtype=torch.int32)
            _compact_selective_log_softmax_fwd_impl(
                compact, inv_slice, idx, None, write_lse=True, logit_scale=ls, softcap=sc, has_softcap=hsc
            )

        def _run_bwd(v=v_warm, dev=device, dt=dtype, sc=sc_val, ls=ls_val, hsc=has_softcap):
            idx = torch.zeros((2,), device=dev, dtype=torch.long)
            compact = torch.zeros((1, v), device=dev, dtype=dt)
            grad_compact = torch.empty_like(compact)
            active_idx = torch.zeros((1,), device=dev, dtype=torch.int64)
            _launch_compact_selective_log_softmax_bwd(
                torch.ones((2,), device=dev, dtype=torch.float32),
                compact,
                active_idx,
                idx,
                torch.zeros((2,), device=dev, dtype=torch.float32),
                idx,
                grad_compact,
                full_seq=2,
                t_start=0,
                t_end=2,
                logit_scale=ls,
                inv_scale_cap=(ls / sc) if hsc else 0.0,
                softcap=sc,
                has_row_mask=False,
                has_softcap=hsc,
            )

        def _run_live_bwd(v=v_warm, dev=device, dt=dtype, sc=sc_val, ls=ls_val, hsc=has_softcap):
            idx = torch.zeros((2,), device=dev, dtype=torch.long)
            compact = torch.zeros((1, v), device=dev, dtype=dt)
            _launch_live_selective_log_softmax_bwd(
                torch.ones((2,), device=dev, dtype=torch.float32),
                compact,
                torch.zeros((1,), device=dev, dtype=torch.int64),
                torch.zeros((1,), device=dev, dtype=torch.int64),
                idx,
                torch.zeros((2,), device=dev, dtype=torch.float32),
                logit_scale=ls,
                inv_scale_cap=(ls / sc) if hsc else 0.0,
                softcap=sc,
                has_softcap=hsc,
            )

        units.extend((_tag_warmup(_run_fwd, 10), _tag_warmup(_run_bwd, 10), _tag_warmup(_run_live_bwd, 10)))
        if warm_no_grad:

            def _run_ng(v=v_warm, dev=device, dt=dtype, sc=sc_val, ls=ls_val, hsc=has_softcap):
                idx = torch.zeros((1, 2), device=dev, dtype=torch.long)
                compact = torch.zeros((1, v), device=dev, dtype=dt)
                inv_slice = torch.tensor([0, -1], device=dev, dtype=torch.int32)
                with torch.no_grad():
                    _compact_selective_log_softmax_fwd_impl(
                        compact, inv_slice, idx, None, write_lse=False, logit_scale=ls, softcap=sc, has_softcap=hsc
                    )

            units.append(_tag_warmup(_run_ng, 9))

    def _run_live_helpers(dev=device, dt=dtype):
        m = torch.tensor([True, False], device=dev, dtype=torch.bool)
        pos = torch.cumsum(m, dim=0, dtype=torch.int32)
        build_true_indices_sync_free(m, 1)
        a_c = torch.zeros((1,), device=dev, dtype=torch.int64)
        s_all = torch.zeros((2,), device=dev, dtype=torch.int64)
        go = torch.ones((2,), device=dev, dtype=torch.float32)
        rm_none = torch.zeros((2,), device=dev, dtype=torch.int64)
        rm_u8 = torch.ones((2,), device=dev, dtype=torch.uint8)
        _build_compact_live_mask(a_c, go, rm_none, full_seq=2, t_start=0, t_end=2, has_row_mask=False)
        _build_compact_live_mask(a_c, go, rm_u8, full_seq=2, t_start=0, t_end=2, has_row_mask=True)
        _build_compact_live_maps_from_cumsum(m, pos, s_all, 1)
        _build_dense_live_maps_from_cumsum(m, pos, 1, slice_len=2, full_seq=2, t_start=0)
        _build_dense_live_maps_from_cumsum(m, pos, 1, slice_len=2, full_seq=3, t_start=0)
        _scatter_live_rows(torch.zeros((1, 64), device=dev, dtype=dt), a_c, 2)

    units.append(_tag_warmup(_run_live_helpers, 3))
    if not (has_sc and compact_only):
        _add_dense_units(False)
        _add_active_units()
        _add_compact_units(False)
    if has_sc:
        _add_dense_units(True)
        _add_compact_units(True)
    return units


def warm_selective_log_softmax_kernels(
    device: torch.device,
    dtype: torch.dtype,
    vocab_size: int,
    *,
    warm_no_grad: bool = True,
    softcap: float | None = None,
    logit_scale: float | None = None,
) -> None:
    """Compile forward and backward Triton ``selective_log_softmax`` kernels (dense, active-mask, compact zero-scatter,
    and optional fused softcap) on one tiny synthetic tensor so Step 1 pays zero Triton JIT overhead. Rank-local."""
    for unit in build_selective_log_softmax_warmup_units(
        device, dtype, vocab_size, warm_no_grad=warm_no_grad, softcap=softcap, logit_scale=logit_scale
    ):
        unit()


@contextlib.contextmanager
def scoped_fused_selective_log_softmax(*targets: Callable | type) -> Iterator[None]:
    """Rebind TRL's ``selective_log_softmax`` in the module globals of ``targets`` (methods, functions, or trainer
    classes whose MRO defines ``_get_per_token_logps`` / ``_get_per_token_logps_and_entropies``) to
    :func:`fused_selective_log_softmax` for the duration of the block, restoring unconditionally on exit."""
    if not uses_fused_selective_log_softmax():
        yield
        return
    callables: list[Callable] = []
    for target in targets:
        if isinstance(target, type):
            for base in target.__mro__:
                for attr in ("_get_per_token_logps", "_get_per_token_logps_and_entropies", "_full_logits_logps"):
                    fn = base.__dict__.get(attr)
                    if callable(fn):
                        callables.append(fn)
        else:
            callables.append(target)
    saved: list[tuple[dict, Callable]] = []
    seen_ids: set[int] = set()
    for method in callables:
        fn = inspect.unwrap(getattr(method, "__func__", method))
        ns = getattr(fn, "__globals__", None)
        if not isinstance(ns, dict) or id(ns) in seen_ids:
            continue
        orig = ns.get("selective_log_softmax")
        if callable(orig) and getattr(orig, "__module__", "").startswith("trl."):
            seen_ids.add(id(ns))
            saved.append((ns, orig))

            def _bound(logits, index, row_mask=None, *, _orig=orig):
                return fused_selective_log_softmax(logits, index, row_mask=row_mask, fallback=_orig)

            ns["selective_log_softmax"] = _bound
    try:
        yield
    finally:
        for ns, orig in saved:
            ns["selective_log_softmax"] = orig
