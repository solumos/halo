"""``torch.nn.functional.grouped_mm`` with a backward that materializes the broadcast (zero-stride) grads SM100+
rejects (``"Invalid strides/sizes, got [0, 0, 0]"``) and offsets cast to the int32 the kernel requires."""

import contextlib
import threading
from collections.abc import Callable
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function

from halo.env import uses_ep_async_dw, uses_ep_slice_mm
from halo.hardware import is_cuda_stream_capturing

# torch's grouped GEMM reads every operand's trailing stride as a multiple of this; a rank or width below it is refused
# with a stride error at the first matmul, not at construction.
GROUPED_MM_STRIDE_ALIGNMENT_BYTES = 16
# torch's bf16 grouped GEMM (GroupMM.cu, SM 9.x and 10.x) takes a small CUTLASS tile where the rows per group (for the
# weight gradient, the weight's input width) or the output width is at most this, else a large one: two per layout.
GROUPED_MM_SMALL_TILE_DIM = 128
# Contiguous per-expert ``torch.mm`` beats CUTLASS grouped GEMM when local experts each receive large slices
# (e.g. wide EP8 E=4 at >=4k sorted rows, EP4 E=8 at >=24k, wide EP8 E=16 at >=49k, wide EP4 E=32 at >=98k), where
# cuBLASLt picks faster tiles. For 8 < E <= 32 below 131072 rows, F.grouped_mm wins forward while slice torch.mm wins
# backward, provided expert GEMMs are wide enough (min(K, N) >= 1536, e.g. Nemotron-H M=1856); narrow experts (e.g.
# Gemma 4 M=704) regress under sequential launches vs F.grouped_mm.
_SLICE_MM_MAX_EXPERTS = 32
_SLICE_MM_MIN_ROWS = 16384
_SLICE_MM_MIN_ROWS_PER_EXPERT = 6144
_SLICE_MM_FEW_EXPERTS_MAX = 4
_SLICE_MM_FEW_EXPERTS_MIN_ROWS = 4096
_SLICE_MM_FEW_EXPERTS_MIN_WIDTH = 1024
_HYBRID_SLICE_MM_MIN_EXPERTS = 9
_HYBRID_SLICE_MM_MAX_ROWS = 131072
_SLICE_MM_WIDE_EXPERT_MIN_DIM = 1536
# Extra-wide experts (min(K, N) >= 2048, e.g. Mistral Small 4 4096x2048, GPT-OSS 2880x2880) win cuBLASLt slice GEMM
# at >=2048 rows/expert (and >=1024 rows/expert for E<=16 async dW, e.g. EP8 4k).
_SLICE_MM_EXTRA_WIDE_DIM = 2048
_SLICE_MM_EXTRA_WIDE_ROWS_PER_EXPERT = 2048
_ASYNC_DW_EXTRA_WIDE_LOW_E_MAX = 16
_ASYNC_DW_EXTRA_WIDE_LOW_E_ROWS_PER_EXPERT = 1024
_ASYNC_DW_MIN_ROWS = 1024
_ASYNC_DW_SLICE_MAX_EXPERTS = 8
_ASYNC_DW_SLICE_MIN_ROWS = 8192
_ASYNC_DW_RING_SIZE = 4
_grouped_mm_replay_tls = threading.local()
_overlap_stream_lock = threading.Lock()
_overlap_streams: dict[int, torch.cuda.Stream] = {}
_dw_ring_events: dict[int, list[torch.cuda.Event]] = {}
_dw_ring_cursors: dict[int, int] = {}
_dw_ready_ring_events: dict[int, list[torch.cuda.Event]] = {}
_dw_ready_ring_cursors: dict[int, int] = {}
_dw_sync_queued_tasks: set[tuple[int, int]] = set()
_async_dw_pending_params: dict[int, set[int]] = {}
_deferred_dw: dict[int, tuple] = {}


def get_ep_overlap_stream(device: torch.device) -> torch.cuda.Stream:
    """Shared per-device side CUDA stream for overlapping expert ``dW`` GEMMs and parallel dense FFNs with DeepEP."""
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    stream = _overlap_streams.get(dev_idx)
    if stream is not None:
        return stream
    with _overlap_stream_lock:
        stream = _overlap_streams.get(dev_idx)
        if stream is None:
            stream = torch.cuda.Stream(device=dev_idx)
            _overlap_streams[dev_idx] = stream
            _dw_ring_events[dev_idx] = [torch.cuda.Event() for _ in range(_ASYNC_DW_RING_SIZE)]
            _dw_ring_cursors[dev_idx] = 0
            _dw_ready_ring_events[dev_idx] = [torch.cuda.Event() for _ in range(32)]
            _dw_ready_ring_cursors[dev_idx] = 0
        return stream


def _next_dw_ready_event_locked(dev_idx: int) -> torch.cuda.Event:
    ring = _dw_ready_ring_events[dev_idx]
    cursor = _dw_ready_ring_cursors[dev_idx]
    ev = ring[cursor]
    _dw_ready_ring_cursors[dev_idx] = (cursor + 1) % len(ring)
    return ev


def _next_dw_ready_event(dev: torch.device) -> torch.cuda.Event:
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    get_ep_overlap_stream(dev)
    with _overlap_stream_lock:
        return _next_dw_ready_event_locked(dev_idx)


def sync_ep_overlap_stream_on_backward_exit(device: torch.device) -> None:
    """Register a one-shot autograd final callback syncing the current stream with ``get_ep_overlap_stream(device)``."""
    task_id = torch._C._current_graph_task_id()
    if task_id == -1:
        return
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (task_id, dev_idx)
    with _overlap_stream_lock:
        if key in _dw_sync_queued_tasks:
            return
        _dw_sync_queued_tasks.add(key)

    def _sync_cb() -> None:
        with _overlap_stream_lock:
            _dw_sync_queued_tasks.discard(key)
            _async_dw_pending_params.pop(dev_idx, None)
            deferred = _deferred_dw.pop(dev_idx, None)
            stream = _overlap_streams.get(dev_idx)
        cur = torch.cuda.current_stream(dev_idx)
        if deferred is not None and deferred[0] == task_id:
            _launch_async_dw_item(*deferred[1:], default_stream=cur)
            stream = _overlap_streams.get(dev_idx)
        if stream is not None:
            cur.wait_stream(stream)

    torch.autograd.Variable._execution_engine.queue_callback(_sync_cb)


def _resolve_async_dw_target(mat_b: torch.Tensor | None) -> nn.Parameter | None:
    """Return the leaf expert weight ``nn.Parameter`` (bf16 direct or fp32 via ``ToCopyBackward0``), else ``None``."""
    if mat_b is None or not mat_b.requires_grad:
        return None
    if mat_b.is_leaf:
        if (
            type(mat_b) is nn.Parameter
            and not hasattr(mat_b, "_local_tensor")
            and not mat_b._backward_hooks
            and not getattr(mat_b, "_post_accumulate_grad_hooks", None)
        ):
            return mat_b
        return None
    if mat_b.retains_grad or mat_b._backward_hooks or getattr(mat_b, "_post_accumulate_grad_hooks", None):
        return None
    gfn = mat_b.grad_fn
    if gfn is None or type(gfn).__name__ != "ToCopyBackward0":
        return None
    nxt = gfn.next_functions
    if len(nxt) != 1 or nxt[0][0] is None or type(nxt[0][0]).__name__ != "AccumulateGrad":
        return None
    target = getattr(nxt[0][0], "variable", None)
    if (
        type(target) is nn.Parameter
        and target.is_leaf
        and target.requires_grad
        and target.dtype == torch.float32
        and target.shape == mat_b.shape
        and target.device == mat_b.device
        and not hasattr(target, "_local_tensor")
        and not target._backward_hooks
        and not getattr(target, "_post_accumulate_grad_hooks", None)
    ):
        return target
    return None


def _sync_if_async_dw_pending(mat_b: torch.Tensor | None) -> None:
    if not _async_dw_pending_params or mat_b is None or not mat_b.is_cuda:
        return
    target = _resolve_async_dw_target(mat_b)
    key_id = id(target) if target is not None else id(mat_b)
    dev_idx = mat_b.device.index if mat_b.device.index is not None else torch.cuda.current_device()
    cur_task_id = torch._C._current_graph_task_id()
    with _overlap_stream_lock:
        pending = _async_dw_pending_params.get(dev_idx)
        if not pending or key_id not in pending:
            return
        pending.discard(key_id)
        deferred = _deferred_dw.pop(dev_idx, None)
        stream = _overlap_streams.get(dev_idx)
    cur = torch.cuda.current_stream(dev_idx)
    if deferred is not None and deferred[0] == cur_task_id and cur_task_id != -1:
        _launch_async_dw_item(*deferred[1:], default_stream=cur)
        stream = _overlap_streams.get(dev_idx)
    if stream is not None:
        cur.wait_stream(stream)


def _resolve_async_grouped_mm_dw_target(
    mat_b: torch.Tensor | None,
    mat_a: torch.Tensor | None,
    grad_output: torch.Tensor,
    offs: torch.Tensor | None,
    *,
    allow_async_dw: bool,
) -> nn.Parameter | None:
    if not (
        allow_async_dw
        and offs is not None
        and mat_a is not None
        and mat_b is not None
        and mat_a.is_cuda
        and mat_a.shape[0] >= _ASYNC_DW_MIN_ROWS
        and mat_b.ndim == 3
        and mat_b.shape[0] >= 2
        and mat_b.dtype == mat_a.dtype == grad_output.dtype
        and uses_ep_async_dw()
        and not torch.compiler.is_compiling()
        and not is_cuda_stream_capturing()
        and not torch.are_deterministic_algorithms_enabled()
        and not torch.is_anomaly_enabled()
        and torch._C._current_graph_task_id() != -1
    ):
        return None
    return _resolve_async_dw_target(mat_b)


def _launch_async_dw_item(
    target_param: nn.Parameter,
    mat_a: torch.Tensor,
    grad_output: torch.Tensor,
    offs: torch.Tensor,
    counts: tuple[int, ...] | None,
    ready_ev: torch.cuda.Event | None,
    *,
    default_stream: torch.cuda.Stream,
) -> None:
    dev = mat_a.device
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    overlap_stream = get_ep_overlap_stream(dev)
    with _overlap_stream_lock:
        ring = _dw_ring_events[dev_idx]
        cursor = _dw_ring_cursors[dev_idx]
        ev = ring[cursor]
        _dw_ring_cursors[dev_idx] = (cursor + 1) % _ASYNC_DW_RING_SIZE

    default_stream.wait_event(ev)
    if ready_ev is not None:
        overlap_stream.wait_event(ready_ev)
    else:
        ev_in = _next_dw_ready_event(dev)
        ev_in.record(default_stream)
        overlap_stream.wait_event(ev_in)
    mat_a.record_stream(overlap_stream)
    grad_output.record_stream(overlap_stream)
    offs.record_stream(overlap_stream)
    valid_counts = (
        counts is not None
        and len(counts) == target_param.shape[0]
        and len(counts) <= _SLICE_MM_MAX_EXPERTS
        and sum(counts) == mat_a.shape[0]
    )
    n_counts = len(counts) if valid_counts and counts is not None else 0
    extra_wide_dw = (
        valid_counts
        and min(mat_a.shape[1], grad_output.shape[1]) >= _SLICE_MM_EXTRA_WIDE_DIM
        and mat_a.shape[0]
        >= (
            _ASYNC_DW_EXTRA_WIDE_LOW_E_ROWS_PER_EXPERT
            if n_counts <= _ASYNC_DW_EXTRA_WIDE_LOW_E_MAX
            else _SLICE_MM_EXTRA_WIDE_ROWS_PER_EXPERT
        )
        * n_counts
    )
    use_slice_dw = (
        valid_counts
        and target_param.dtype == mat_a.dtype
        and ((n_counts <= _ASYNC_DW_SLICE_MAX_EXPERTS and mat_a.shape[0] >= _ASYNC_DW_SLICE_MIN_ROWS) or extra_wide_dw)
    )
    use_fp32_slice_dw = (
        not use_slice_dw
        and extra_wide_dw
        and target_param.dtype == torch.float32
        and mat_a.dtype in (torch.bfloat16, torch.float16)
    )
    with torch.cuda.stream(overlap_stream):
        if use_slice_dw or use_fp32_slice_dw:
            assert counts is not None
            # Sort non-empty slices by descending row count so skewed hot experts launch split-K GEMMs first.
            non_empty: list[tuple[int, int, int, int]] = []
            empty_experts: list[int] = []
            start = 0
            for expert_idx, count in enumerate(counts):
                if count > 0:
                    end = start + count
                    non_empty.append((count, expert_idx, start, end))
                    start = end
                else:
                    empty_experts.append(expert_idx)
            non_empty.sort(reverse=True)
            with torch.amp.autocast("cuda", enabled=False):
                if use_slice_dw:
                    if target_param.grad is None:
                        dw = torch.empty(target_param.shape, dtype=mat_a.dtype, device=dev)
                        for _count, expert_idx, s_i, e_i in non_empty:
                            torch.mm(mat_a[s_i:e_i].t(), grad_output[s_i:e_i], out=dw[expert_idx])
                        for expert_idx in empty_experts:
                            dw[expert_idx].zero_()
                        target_param.grad = dw
                        dw.record_stream(default_stream)
                    else:
                        target_param.grad.record_stream(overlap_stream)
                        for _count, expert_idx, s_i, e_i in non_empty:
                            target_param.grad[expert_idx].addmm_(mat_a[s_i:e_i].t(), grad_output[s_i:e_i])
                else:
                    if target_param.grad is None:
                        grad_fp32 = torch.empty(target_param.shape, dtype=torch.float32, device=dev)
                        for _count, expert_idx, s_i, e_i in non_empty:
                            torch.mm(
                                mat_a[s_i:e_i].t(),
                                grad_output[s_i:e_i],
                                out_dtype=torch.float32,
                                out=grad_fp32[expert_idx],
                            )
                        for expert_idx in empty_experts:
                            grad_fp32[expert_idx].zero_()
                        target_param.grad = grad_fp32
                        grad_fp32.record_stream(default_stream)
                    else:
                        target_param.grad.record_stream(overlap_stream)
                        for _count, expert_idx, s_i, e_i in non_empty:
                            torch.addmm(
                                target_param.grad[expert_idx],
                                mat_a[s_i:e_i].t(),
                                grad_output[s_i:e_i],
                                out_dtype=torch.float32,
                                out=target_param.grad[expert_idx],
                            )
        else:
            dw = F.grouped_mm(mat_a.transpose(-2, -1), grad_output, offs=offs)
            if target_param.dtype == torch.float32:
                if target_param.grad is None:
                    grad_fp32 = dw.to(torch.float32)
                    target_param.grad = grad_fp32
                    grad_fp32.record_stream(default_stream)
                else:
                    target_param.grad.record_stream(overlap_stream)
                    target_param.grad.add_(dw)
            else:
                if target_param.grad is None:
                    target_param.grad = dw
                else:
                    target_param.grad.record_stream(overlap_stream)
                    target_param.grad.add_(dw)
                dw.record_stream(default_stream)
        ev.record(overlap_stream)


def _enqueue_async_grouped_mm_dw(
    mat_a: torch.Tensor,
    target_param: nn.Parameter,
    grad_output: torch.Tensor,
    offs: torch.Tensor,
    *,
    counts: tuple[int, ...] | None = None,
    defer_first: bool = False,
) -> None:
    """Schedule expert ``dW`` on ``overlap_stream``; defers a layer's first GEMM (``dW_down``) by one op so
    ``dX_gate_up`` gets 100% of SMs before ``DeepEP DispatchBwd``, then flushes both back-to-back."""
    dev = mat_a.device
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    default_stream = torch.cuda.current_stream(dev)
    sync_ep_overlap_stream_on_backward_exit(dev)

    task_id = torch._C._current_graph_task_id()
    get_ep_overlap_stream(dev)
    with _overlap_stream_lock:
        _async_dw_pending_params.setdefault(dev_idx, set()).add(id(target_param))
        prev_deferred = _deferred_dw.pop(dev_idx, None)
        if prev_deferred is not None and prev_deferred[0] != task_id:
            prev_deferred = None
        if prev_deferred is None and defer_first:
            ready_ev = _next_dw_ready_event_locked(dev_idx)
            ready_ev.record(default_stream)
            _deferred_dw[dev_idx] = (task_id, target_param, mat_a, grad_output, offs, counts, ready_ev)
            return

    if prev_deferred is not None:
        _launch_async_dw_item(*prev_deferred[1:], default_stream=default_stream)
    _launch_async_dw_item(target_param, mat_a, grad_output, offs, counts, None, default_stream=default_stream)


def _materialize_broadcast_grad(grad_output: torch.Tensor) -> torch.Tensor:
    if 0 not in grad_output.stride():
        return grad_output
    if grad_output.numel() == 0:
        # ``contiguous()`` keeps a 0-element broadcast grad's [0, 0] strides, and the kernel validates strides even
        # at M == 0, which an EP rank routed zero tokens reaches.
        return torch.empty(grad_output.shape, dtype=grad_output.dtype, device=grad_output.device)
    return grad_output.contiguous()


def grouped_mm_grads(mat_a, mat_b, grad_output, offs, needs_a: bool, needs_b: bool):
    """``grad_output`` and the operands must already share a dtype, as mixed-dtype ``grouped_mm`` raises."""
    if not needs_a and not needs_b:
        return None, None
    grad_output = _materialize_broadcast_grad(grad_output)
    grad_a = F.grouped_mm(grad_output, mat_b.transpose(-2, -1), offs=offs) if needs_a else None
    grad_b = F.grouped_mm(mat_a.transpose(-2, -1), grad_output, offs=offs) if needs_b else None
    return grad_a, grad_b


def _slice_grouped_mm_forward(mat_a: torch.Tensor, mat_b: torch.Tensor, counts: tuple[int, ...]) -> torch.Tensor:
    """Shared by autograd and no-grad paths so R2 recompute and training produce bit-identical outputs."""
    out = torch.empty((mat_a.shape[0], mat_b.shape[-1]), dtype=mat_a.dtype, device=mat_a.device)
    if mat_a.shape[0] == 0:
        return out
    with torch.amp.autocast("cuda", enabled=False):
        start = 0
        for expert_idx, count in enumerate(counts):
            if count > 0:
                end = start + count
                torch.mm(mat_a[start:end], mat_b[expert_idx], out=out[start:end])
                start = end
    return out


def _slice_grouped_mm_backward(
    grad_output: torch.Tensor,
    mat_a: torch.Tensor | None,
    mat_b: torch.Tensor | None,
    counts: tuple[int, ...],
    mat_b_shape: torch.Size,
    mat_b_dtype: torch.dtype,
    mat_b_device: torch.device,
    needs_a: bool,
    needs_b: bool,
    offs: torch.Tensor | None = None,
    allow_async_dw: bool = False,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    if not needs_a and not needs_b:
        return None, None
    grad_output = _materialize_broadcast_grad(grad_output)
    grad_a = (
        torch.empty((grad_output.shape[0], mat_b_shape[1]), dtype=grad_output.dtype, device=grad_output.device)
        if needs_a
        else None
    )
    use_grouped_dw = needs_b and offs is not None and grad_output.shape[0] > 0 and mat_a is not None
    grad_b = (
        None
        if use_grouped_dw
        else (torch.empty(mat_b_shape, dtype=mat_b_dtype, device=mat_b_device) if needs_b else None)
    )
    if grad_output.shape[0] == 0:
        if grad_b is not None:
            _sync_if_async_dw_pending(mat_b)
            grad_b.zero_()
    else:
        with torch.amp.autocast("cuda", enabled=False):
            if grad_a is not None or grad_b is not None:
                if grad_b is not None:
                    _sync_if_async_dw_pending(mat_b)
                start = 0
                for expert_idx, count in enumerate(counts):
                    if count > 0:
                        end = start + count
                        go_slice = grad_output[start:end]
                        if grad_a is not None:
                            torch.mm(go_slice, mat_b[expert_idx].t(), out=grad_a[start:end])
                        if grad_b is not None:
                            torch.mm(mat_a[start:end].t(), go_slice, out=grad_b[expert_idx])
                        start = end
                    elif grad_b is not None:
                        grad_b[expert_idx].zero_()
        if use_grouped_dw:
            assert mat_a is not None and offs is not None
            async_target = _resolve_async_grouped_mm_dw_target(
                mat_b, mat_a, grad_output, offs, allow_async_dw=allow_async_dw
            )
            if async_target is not None:
                _enqueue_async_grouped_mm_dw(
                    mat_a, async_target, grad_output, offs, counts=counts, defer_first=needs_a
                )
                grad_b = None
            else:
                _sync_if_async_dw_pending(mat_b)
                grad_b = F.grouped_mm(mat_a.transpose(-2, -1), grad_output, offs=offs)
    return grad_a, grad_b


class _SliceGroupedMMFunction(Function):
    """Contiguous per-expert ``torch.mm`` over host-known ``counts`` for forward and ``dX``, with single-launch
    ``F.grouped_mm`` (and optional side-stream overlap) for ``dW`` when ``offs`` is available."""

    @staticmethod
    def forward(
        ctx,
        mat_a: torch.Tensor,
        mat_b: torch.Tensor,
        counts: tuple[int, ...],
        offs: torch.Tensor | None = None,
        allow_async_dw: bool = False,
    ) -> torch.Tensor:
        if offs is not None and offs.dtype != torch.int32:
            offs = offs.to(torch.int32)
        ctx.save_for_backward(
            mat_a if mat_b.requires_grad else None,
            mat_b if (mat_a.requires_grad or (allow_async_dw and mat_b.requires_grad)) else None,
            offs,
        )
        ctx.counts = counts
        ctx.allow_async_dw = allow_async_dw
        ctx.mat_b_shape = mat_b.shape
        ctx.mat_b_dtype = mat_b.dtype
        ctx.mat_b_device = mat_b.device
        return _slice_grouped_mm_forward(mat_a, mat_b, counts)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        mat_a, mat_b, offs = ctx.saved_tensors
        grad_a, grad_b = _slice_grouped_mm_backward(
            grad_output,
            mat_a,
            mat_b,
            ctx.counts,
            ctx.mat_b_shape,
            ctx.mat_b_dtype,
            ctx.mat_b_device,
            ctx.needs_input_grad[0],
            ctx.needs_input_grad[1],
            offs=offs,
            allow_async_dw=ctx.allow_async_dw,
        )
        return grad_a, grad_b, None, None, None


class _HybridSliceGroupedMMFunction(Function):
    """Uses ``F.grouped_mm`` for forward (and ``dW``) and per-expert ``torch.mm`` slices for backward ``dX``, keeping
    no-grad and grad forwards bit-identical."""

    @staticmethod
    def forward(
        ctx,
        mat_a: torch.Tensor,
        mat_b: torch.Tensor,
        offs,
        counts: tuple[int, ...],
        allow_async_dw: bool = False,
    ) -> torch.Tensor:
        if offs is not None and offs.dtype != torch.int32:
            offs = offs.to(torch.int32)
        ctx.save_for_backward(
            mat_a if mat_b.requires_grad else None,
            mat_b if (mat_a.requires_grad or (allow_async_dw and mat_b.requires_grad)) else None,
            offs,
        )
        ctx.counts = counts
        ctx.allow_async_dw = allow_async_dw
        ctx.mat_b_shape = mat_b.shape
        ctx.mat_b_dtype = mat_b.dtype
        ctx.mat_b_device = mat_b.device
        return F.grouped_mm(mat_a, mat_b, offs=offs)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        mat_a, mat_b, offs = ctx.saved_tensors
        grad_a, grad_b = _slice_grouped_mm_backward(
            grad_output,
            mat_a,
            mat_b,
            ctx.counts,
            ctx.mat_b_shape,
            ctx.mat_b_dtype,
            ctx.mat_b_device,
            ctx.needs_input_grad[0],
            ctx.needs_input_grad[1],
            offs=offs,
            allow_async_dw=ctx.allow_async_dw,
        )
        return grad_a, grad_b, None, None, None


class _GroupedMMFunction(Function):
    """``aten::_grouped_mm`` registers no autocast kernel, so the output carries ``mat_a``'s dtype even
    inside the expert compute's ``autocast`` scope, and ``backward`` hands ``grad_output`` on uncast."""

    @staticmethod
    def forward(
        ctx,
        mat_a,
        mat_b,
        offs,
        allow_async_dw: bool = False,
        counts: tuple[int, ...] | None = None,
    ):
        if offs is not None and offs.dtype != torch.int32:
            offs = offs.to(torch.int32)
        ctx.save_for_backward(
            mat_a if mat_b.requires_grad else None,
            mat_b if (mat_a.requires_grad or (allow_async_dw and mat_b.requires_grad)) else None,
            offs,
        )
        ctx.allow_async_dw = allow_async_dw
        ctx.counts = counts
        return F.grouped_mm(mat_a, mat_b, offs=offs)

    @staticmethod
    def backward(ctx, grad_output):
        mat_a, mat_b, offs = ctx.saved_tensors
        needs_a, needs_b = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        async_target = (
            _resolve_async_grouped_mm_dw_target(mat_b, mat_a, grad_output, offs, allow_async_dw=ctx.allow_async_dw)
            if needs_b
            else None
        )
        if async_target is not None:
            go_m = _materialize_broadcast_grad(grad_output)
            grad_a = F.grouped_mm(go_m, mat_b.transpose(-2, -1), offs=offs) if needs_a else None
            _enqueue_async_grouped_mm_dw(mat_a, async_target, go_m, offs, counts=ctx.counts, defer_first=needs_a)
            return grad_a, None, None, None, None
        if needs_b:
            _sync_if_async_dw_pending(mat_b)
        grad_mat_a, grad_mat_b = grouped_mm_grads(mat_a, mat_b, grad_output, offs, needs_a, needs_b)
        return grad_mat_a, grad_mat_b, None, None, None


def _can_use_slice_mm(mat_a: torch.Tensor, mat_b: torch.Tensor, recv_counts: tuple[int, ...] | None) -> bool:
    if (
        recv_counts is None
        or not uses_ep_slice_mm()
        or not mat_a.is_cuda
        or mat_a.ndim != 2
        or mat_b.ndim != 3
        or mat_a.dtype != mat_b.dtype
    ):
        return False
    n_experts = len(recv_counts)
    if (
        n_experts >= _HYBRID_SLICE_MM_MIN_EXPERTS
        and min(mat_b.shape[1], mat_b.shape[2]) < _SLICE_MM_WIDE_EXPERT_MIN_DIM
    ):
        return False
    if n_experts <= _SLICE_MM_FEW_EXPERTS_MAX and mat_b.shape[-1] >= _SLICE_MM_FEW_EXPERTS_MIN_WIDTH:
        min_rows = _SLICE_MM_FEW_EXPERTS_MIN_ROWS
    elif n_experts >= _HYBRID_SLICE_MM_MIN_EXPERTS and min(mat_b.shape[1], mat_b.shape[2]) >= _SLICE_MM_EXTRA_WIDE_DIM:
        min_rows = max(_SLICE_MM_MIN_ROWS, _SLICE_MM_EXTRA_WIDE_ROWS_PER_EXPERT * n_experts)
    else:
        min_rows = max(_SLICE_MM_MIN_ROWS, _SLICE_MM_MIN_ROWS_PER_EXPERT * n_experts)
    return (
        n_experts == mat_b.shape[0]
        and n_experts <= _SLICE_MM_MAX_EXPERTS
        and mat_a.shape[0] >= min_rows
        and sum(recv_counts) == mat_a.shape[0]
    )


def _uses_hybrid_slice_mm(mat_a: torch.Tensor, recv_counts: tuple[int, ...], offs) -> bool:
    return (
        offs is not None
        and len(recv_counts) >= _HYBRID_SLICE_MM_MIN_EXPERTS
        and mat_a.shape[0] < _HYBRID_SLICE_MM_MAX_ROWS
    )


class _ReplaySliceGroupedMMFunction(Function):
    """Replay Pass-1 ``grouped_mm`` output during Pass-2 recompute using exact per-expert slice backward."""

    @staticmethod
    def forward(
        ctx,
        mat_a: torch.Tensor,
        mat_b: torch.Tensor,
        saved_out: torch.Tensor,
        counts: tuple[int, ...],
        offs: torch.Tensor | None = None,
        allow_async_dw: bool = False,
    ) -> torch.Tensor:
        if offs is not None and offs.dtype != torch.int32:
            offs = offs.to(torch.int32)
        ctx.save_for_backward(
            mat_a if mat_b.requires_grad else None,
            mat_b if (mat_a.requires_grad or (allow_async_dw and mat_b.requires_grad)) else None,
            offs,
        )
        ctx.counts = counts
        ctx.allow_async_dw = allow_async_dw
        ctx.mat_b_shape = mat_b.shape
        ctx.mat_b_dtype = mat_b.dtype
        ctx.mat_b_device = mat_b.device
        out = saved_out.detach()
        if out.device.type == "cuda":
            out.record_stream(torch.cuda.current_stream(out.device))
        return out.view_as(out)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        mat_a, mat_b, offs = ctx.saved_tensors
        grad_a, grad_b = _slice_grouped_mm_backward(
            grad_output,
            mat_a,
            mat_b,
            ctx.counts,
            ctx.mat_b_shape,
            ctx.mat_b_dtype,
            ctx.mat_b_device,
            ctx.needs_input_grad[0],
            ctx.needs_input_grad[1],
            offs=offs,
            allow_async_dw=ctx.allow_async_dw,
        )
        return grad_a, grad_b, None, None, None, None


class _ReplayGroupedMMFunction(Function):
    """Replay Pass-1 ``grouped_mm`` output during Pass-2 recompute while keeping exact ``grouped_mm_grads`` backward."""

    @staticmethod
    def forward(
        ctx,
        mat_a: torch.Tensor,
        mat_b: torch.Tensor,
        offs,
        saved_out: torch.Tensor,
        allow_async_dw: bool = False,
        counts: tuple[int, ...] | None = None,
    ) -> torch.Tensor:
        if offs is not None and offs.dtype != torch.int32:
            offs = offs.to(torch.int32)
        ctx.save_for_backward(
            mat_a if mat_b.requires_grad else None,
            mat_b if (mat_a.requires_grad or (allow_async_dw and mat_b.requires_grad)) else None,
            offs,
        )
        ctx.allow_async_dw = allow_async_dw
        ctx.counts = counts
        out = saved_out.detach()
        if out.device.type == "cuda":
            out.record_stream(torch.cuda.current_stream(out.device))
        return out.view_as(out)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        mat_a, mat_b, offs = ctx.saved_tensors
        needs_a, needs_b = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        async_target = (
            _resolve_async_grouped_mm_dw_target(mat_b, mat_a, grad_output, offs, allow_async_dw=ctx.allow_async_dw)
            if needs_b
            else None
        )
        if async_target is not None:
            go_m = _materialize_broadcast_grad(grad_output)
            grad_a = F.grouped_mm(go_m, mat_b.transpose(-2, -1), offs=offs) if needs_a else None
            _enqueue_async_grouped_mm_dw(mat_a, async_target, go_m, offs, counts=ctx.counts, defer_first=needs_a)
            return grad_a, None, None, None, None, None
        if needs_b:
            _sync_if_async_dw_pending(mat_b)
        grad_mat_a, grad_mat_b = grouped_mm_grads(mat_a, mat_b, grad_output, offs, needs_a, needs_b)
        return grad_mat_a, grad_mat_b, None, None, None, None


def _release_replay_entries(entries: Any) -> None:
    if isinstance(entries, list):
        for item in entries:
            if item is not None and item[7] is not None:
                item[7].release()


@contextlib.contextmanager
def grouped_mm_output_replay(
    slot: dict[str, Any],
    *,
    is_recompute: bool,
    reserve_fn: Callable[[torch.device, int], Any] | None = None,
    call_reserve_fn: Callable[[int, torch.device, int], Any] | None = None,
):
    """Stash Pass-1 ``grouped_mm`` outputs inside ``slot`` under ``reserve_fn``/``call_reserve_fn`` and replay them
    in Pass-2 recompute."""
    prev = getattr(_grouped_mm_replay_tls, "state", None)
    if is_recompute:
        entries = slot.get("gmm_outputs")
        state: dict[str, Any] = {"entries": entries if isinstance(entries, list) else [], "idx": 0, "recompute": True}
    else:
        _release_replay_entries(slot.pop("gmm_outputs", None))
        entries = []
        slot["gmm_outputs"] = entries
        state = {
            "entries": entries,
            "reserve_fn": reserve_fn,
            "call_reserve_fn": call_reserve_fn,
            "recompute": False,
        }
    _grouped_mm_replay_tls.state = state
    try:
        yield
    except BaseException:
        if not is_recompute:
            _release_replay_entries(slot.pop("gmm_outputs", None))
        raise
    finally:
        _grouped_mm_replay_tls.state = prev
        if is_recompute:
            _release_replay_entries(slot.pop("gmm_outputs", None))


def _run_grouped_mm_eager(mat_a, mat_b, *, offs=None, recv_counts: tuple[int, ...] | None = None):
    allow_async_dw = recv_counts is not None
    if _can_use_slice_mm(mat_a, mat_b, recv_counts):
        assert recv_counts is not None
        if _uses_hybrid_slice_mm(mat_a, recv_counts, offs):
            if not torch.is_grad_enabled() or not (mat_a.requires_grad or mat_b.requires_grad):
                if offs is not None and offs.dtype != torch.int32:
                    offs = offs.to(torch.int32)
                return F.grouped_mm(mat_a, mat_b, offs=offs)
            return _HybridSliceGroupedMMFunction.apply(mat_a, mat_b, offs, recv_counts, allow_async_dw)
        if not torch.is_grad_enabled() or not (mat_a.requires_grad or mat_b.requires_grad):
            return _slice_grouped_mm_forward(mat_a, mat_b, recv_counts)
        return _SliceGroupedMMFunction.apply(mat_a, mat_b, recv_counts, offs, allow_async_dw)
    if not torch.is_grad_enabled() or not (mat_a.requires_grad or mat_b.requires_grad):
        if offs is not None and offs.dtype != torch.int32:
            offs = offs.to(torch.int32)
        return F.grouped_mm(mat_a, mat_b, offs=offs)
    return _GroupedMMFunction.apply(mat_a, mat_b, offs, allow_async_dw, recv_counts)


def grouped_mm(mat_a, mat_b, *, offs=None, recv_counts: tuple[int, ...] | None = None):
    replay_state = getattr(_grouped_mm_replay_tls, "state", None)
    if replay_state is not None:
        if replay_state["recompute"]:
            entries = replay_state["entries"]
            idx = replay_state["idx"]
            replay_state["idx"] = idx + 1
            if idx < len(entries):
                item = entries[idx]
                entries[idx] = None
                if item is not None:
                    saved_out, a_shape, b_shape, a_dtype, b_dtype, out_dev, saved_counts, lease = item
                    if lease is not None:
                        lease.release()
                    if (
                        torch.is_grad_enabled()
                        and (mat_a.requires_grad or mat_b.requires_grad)
                        and mat_a.shape == a_shape
                        and mat_b.shape == b_shape
                        and mat_a.dtype == a_dtype
                        and mat_b.dtype == b_dtype
                        and mat_a.device == out_dev
                        and mat_b.device == out_dev
                        and recv_counts == saved_counts
                    ):
                        if _can_use_slice_mm(mat_a, mat_b, recv_counts):
                            assert recv_counts is not None
                            return _ReplaySliceGroupedMMFunction.apply(
                                mat_a, mat_b, saved_out, recv_counts, offs, True
                            )
                        return _ReplayGroupedMMFunction.apply(
                            mat_a, mat_b, offs, saved_out, recv_counts is not None, recv_counts
                        )
        elif not torch.is_grad_enabled():
            out = _run_grouped_mm_eager(mat_a, mat_b, offs=offs, recv_counts=recv_counts)
            call_reserve_fn = replay_state.get("call_reserve_fn")
            reserve_fn = replay_state["reserve_fn"]
            if (call_reserve_fn is not None or reserve_fn is not None) and out.is_cuda and out.nbytes > 0:
                if call_reserve_fn is not None:
                    lease = call_reserve_fn(len(replay_state["entries"]), out.device, out.nbytes)
                else:
                    lease = reserve_fn(out.device, out.nbytes)
                if lease is not None:
                    replay_state["entries"].append(
                        (
                            out.detach(),
                            mat_a.shape,
                            mat_b.shape,
                            mat_a.dtype,
                            mat_b.dtype,
                            out.device,
                            recv_counts,
                            lease,
                        )
                    )
                    return out
            replay_state["entries"].append(None)
            return out
    return _run_grouped_mm_eager(mat_a, mat_b, offs=offs, recv_counts=recv_counts)


def is_grouped_mm_replay_active() -> bool:
    """True inside an active :func:`grouped_mm_output_replay` context (Pass-1 stash or Pass-2 replay)."""
    return getattr(_grouped_mm_replay_tls, "state", None) is not None


def pop_grouped_mm_replay_output(
    expected_a_shape: tuple[int, ...],
    mat_b: torch.Tensor,
    a_dtype: torch.dtype,
    a_device: torch.device,
    *,
    recv_counts: tuple[int, ...] | None = None,
) -> torch.Tensor | None:
    """Advance Pass-2 ``grouped_mm_output_replay`` by one call and return the cached output on a valid hit."""
    replay_state = getattr(_grouped_mm_replay_tls, "state", None)
    if replay_state is None or not replay_state["recompute"]:
        return None
    entries = replay_state["entries"]
    idx = replay_state["idx"]
    replay_state["idx"] = idx + 1
    if idx >= len(entries):
        return None
    item = entries[idx]
    entries[idx] = None
    if item is None:
        return None
    saved_out, a_shape, b_shape, saved_a_dtype, b_dtype, out_dev, saved_counts, lease = item
    if lease is not None:
        lease.release()
    if (
        torch.is_grad_enabled()
        and expected_a_shape == a_shape
        and mat_b.shape == b_shape
        and a_dtype == saved_a_dtype
        and mat_b.dtype == b_dtype
        and a_device == out_dev
        and mat_b.device == out_dev
        and recv_counts == saved_counts
    ):
        return saved_out
    return None


def grouped_mm_forward_no_grad(
    mat_a: torch.Tensor,
    mat_b: torch.Tensor,
    *,
    offs: torch.Tensor | None = None,
    recv_counts: tuple[int, ...] | None = None,
) -> torch.Tensor:
    """Forward grouped GEMM without autograd recording, matching :func:`grouped_mm` backend selection."""
    if _can_use_slice_mm(mat_a, mat_b, recv_counts) and not _uses_hybrid_slice_mm(mat_a, recv_counts, offs):
        assert recv_counts is not None
        return _slice_grouped_mm_forward(mat_a, mat_b, recv_counts)
    if offs is not None and offs.dtype != torch.int32:
        offs = offs.to(torch.int32)
    return F.grouped_mm(mat_a, mat_b, offs=offs)


def grouped_mm_backward_dx(
    grad_output: torch.Tensor,
    mat_b: torch.Tensor,
    *,
    offs: torch.Tensor | None = None,
    recv_counts: tuple[int, ...] | None = None,
) -> torch.Tensor:
    """Compute freshly allocated contiguous ``dX = grad_output @ mat_b^T`` using the matching grouped/slice backend."""
    go_m = _materialize_broadcast_grad(grad_output)
    if _can_use_slice_mm(go_m, mat_b, recv_counts):
        assert recv_counts is not None
        grad_a, _ = _slice_grouped_mm_backward(
            go_m,
            None,
            mat_b,
            recv_counts,
            mat_b.shape,
            mat_b.dtype,
            mat_b.device,
            True,
            False,
            offs=offs,
            allow_async_dw=False,
        )
        assert grad_a is not None
        return grad_a
    if offs is not None and offs.dtype != torch.int32:
        offs = offs.to(torch.int32)
    return F.grouped_mm(go_m, mat_b.transpose(-2, -1), offs=offs).contiguous()


def grouped_mm_backward_dw(
    mat_a: torch.Tensor,
    mat_b: torch.Tensor,
    grad_output: torch.Tensor,
    *,
    offs: torch.Tensor | None = None,
    recv_counts: tuple[int, ...] | None = None,
    allow_async_dw: bool = False,
    defer_first: bool = False,
) -> torch.Tensor | None:
    """Compute ``dW = mat_a^T @ grad_output``, enqueueing asynchronously on the EP overlap stream when eligible."""
    go_m = _materialize_broadcast_grad(grad_output)
    if offs is not None and offs.dtype != torch.int32:
        offs = offs.to(torch.int32)
    async_target = _resolve_async_grouped_mm_dw_target(mat_b, mat_a, go_m, offs, allow_async_dw=allow_async_dw)
    if async_target is not None:
        _enqueue_async_grouped_mm_dw(mat_a, async_target, go_m, offs, counts=recv_counts, defer_first=defer_first)
        return None
    if _can_use_slice_mm(mat_a, mat_b, recv_counts) and offs is None:
        assert recv_counts is not None
        _, grad_b = _slice_grouped_mm_backward(
            go_m,
            mat_a,
            mat_b,
            recv_counts,
            mat_b.shape,
            mat_b.dtype,
            mat_b.device,
            False,
            True,
            offs=None,
            allow_async_dw=False,
        )
        return grad_b
    _sync_if_async_dw_pending(mat_b)
    _, grad_b = grouped_mm_grads(mat_a, mat_b, go_m, offs, False, True)
    return grad_b
