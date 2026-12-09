"""``torch.nn.functional.grouped_mm`` with a backward that materializes the broadcast (zero-stride) grads SM100+
rejects (``"Invalid strides/sizes, got [0, 0, 0]"``) and offsets cast to the int32 the kernel requires."""

import contextlib
import threading
from collections.abc import Callable
from typing import Any

import torch
import torch.nn.functional as F
from torch.autograd import Function

from halo.env import uses_ep_slice_mm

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
_SLICE_MM_MIN_ROWS_PER_EXPERT = 3072
_SLICE_MM_FEW_EXPERTS_MAX = 4
_SLICE_MM_FEW_EXPERTS_MIN_ROWS = 4096
_SLICE_MM_FEW_EXPERTS_MIN_WIDTH = 1024
_SLICE_MM_WIDE_FEW_EXPERTS_MAX = 8
_SLICE_MM_WIDE_FEW_EXPERTS_MIN_ROWS = 12288
_HYBRID_SLICE_MM_MIN_EXPERTS = 9
_HYBRID_SLICE_MM_MAX_ROWS = 131072
_SLICE_MM_WIDE_EXPERT_MIN_DIM = 1536
_grouped_mm_replay_tls = threading.local()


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
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    if not needs_a and not needs_b:
        return None, None
    grad_output = _materialize_broadcast_grad(grad_output)
    grad_a = (
        torch.empty((grad_output.shape[0], mat_b_shape[1]), dtype=grad_output.dtype, device=grad_output.device)
        if needs_a
        else None
    )
    grad_b = torch.empty(mat_b_shape, dtype=mat_b_dtype, device=mat_b_device) if needs_b else None
    if grad_output.shape[0] == 0:
        if grad_b is not None:
            grad_b.zero_()
    else:
        with torch.amp.autocast("cuda", enabled=False):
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
    return grad_a, grad_b


class _SliceGroupedMMFunction(Function):
    """Contiguous per-expert ``torch.mm`` over host-known ``counts``, avoiding ``grouped_mm`` tile regressions at
    large row counts with few local experts. Empty experts receive exact zero weight gradients."""

    @staticmethod
    def forward(ctx, mat_a: torch.Tensor, mat_b: torch.Tensor, counts: tuple[int, ...]) -> torch.Tensor:
        ctx.save_for_backward(
            mat_a if mat_b.requires_grad else None,
            mat_b if mat_a.requires_grad else None,
        )
        ctx.counts = counts
        ctx.mat_b_shape = mat_b.shape
        ctx.mat_b_dtype = mat_b.dtype
        ctx.mat_b_device = mat_b.device
        return _slice_grouped_mm_forward(mat_a, mat_b, counts)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        mat_a, mat_b = ctx.saved_tensors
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
        )
        return grad_a, grad_b, None


class _HybridSliceGroupedMMFunction(Function):
    """Uses ``F.grouped_mm`` for forward (faster at 8 < E <= 32 and M < 131072) and per-expert ``torch.mm`` slices
    for backward dX/dW, keeping no-grad and grad forwards bit-identical."""

    @staticmethod
    def forward(ctx, mat_a: torch.Tensor, mat_b: torch.Tensor, offs, counts: tuple[int, ...]) -> torch.Tensor:
        if offs is not None and offs.dtype != torch.int32:
            offs = offs.to(torch.int32)
        ctx.save_for_backward(
            mat_a if mat_b.requires_grad else None,
            mat_b if mat_a.requires_grad else None,
        )
        ctx.counts = counts
        ctx.mat_b_shape = mat_b.shape
        ctx.mat_b_dtype = mat_b.dtype
        ctx.mat_b_device = mat_b.device
        return F.grouped_mm(mat_a, mat_b, offs=offs)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        mat_a, mat_b = ctx.saved_tensors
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
        )
        return grad_a, grad_b, None, None


class _GroupedMMFunction(Function):
    """``aten::_grouped_mm`` registers no autocast kernel, so the output carries ``mat_a``'s dtype even
    inside the expert compute's ``autocast`` scope, and ``backward`` hands ``grad_output`` on uncast."""

    @staticmethod
    def forward(ctx, mat_a, mat_b, offs):
        if offs is not None and offs.dtype != torch.int32:
            offs = offs.to(torch.int32)
        ctx.save_for_backward(
            mat_a if mat_b.requires_grad else None,
            mat_b if mat_a.requires_grad else None,
            offs,
        )
        return F.grouped_mm(mat_a, mat_b, offs=offs)

    @staticmethod
    def backward(ctx, grad_output):
        mat_a, mat_b, offs = ctx.saved_tensors
        grad_mat_a, grad_mat_b = grouped_mm_grads(
            mat_a, mat_b, grad_output, offs, ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        )
        return grad_mat_a, grad_mat_b, None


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
    elif (
        n_experts <= _SLICE_MM_WIDE_FEW_EXPERTS_MAX
        and min(mat_b.shape[1], mat_b.shape[2]) >= _SLICE_MM_WIDE_EXPERT_MIN_DIM
    ):
        min_rows = _SLICE_MM_WIDE_FEW_EXPERTS_MIN_ROWS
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
        ctx, mat_a: torch.Tensor, mat_b: torch.Tensor, saved_out: torch.Tensor, counts: tuple[int, ...]
    ) -> torch.Tensor:
        ctx.save_for_backward(
            mat_a if mat_b.requires_grad else None,
            mat_b if mat_a.requires_grad else None,
        )
        ctx.counts = counts
        ctx.mat_b_shape = mat_b.shape
        ctx.mat_b_dtype = mat_b.dtype
        ctx.mat_b_device = mat_b.device
        out = saved_out.detach()
        if out.is_cuda:
            out.record_stream(torch.cuda.current_stream(out.device))
        return out.view_as(out)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        mat_a, mat_b = ctx.saved_tensors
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
        )
        return grad_a, grad_b, None, None


class _ReplayGroupedMMFunction(Function):
    """Replay Pass-1 ``grouped_mm`` output during Pass-2 recompute while keeping exact ``grouped_mm_grads`` backward."""

    @staticmethod
    def forward(ctx, mat_a: torch.Tensor, mat_b: torch.Tensor, offs, saved_out: torch.Tensor) -> torch.Tensor:
        if offs is not None and offs.dtype != torch.int32:
            offs = offs.to(torch.int32)
        ctx.save_for_backward(
            mat_a if mat_b.requires_grad else None,
            mat_b if mat_a.requires_grad else None,
            offs,
        )
        out = saved_out.detach()
        if out.is_cuda:
            out.record_stream(torch.cuda.current_stream(out.device))
        return out.view_as(out)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        mat_a, mat_b, offs = ctx.saved_tensors
        grad_mat_a, grad_mat_b = grouped_mm_grads(
            mat_a, mat_b, grad_output, offs, ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        )
        return grad_mat_a, grad_mat_b, None, None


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
    if _can_use_slice_mm(mat_a, mat_b, recv_counts):
        assert recv_counts is not None
        if _uses_hybrid_slice_mm(mat_a, recv_counts, offs):
            if not torch.is_grad_enabled() or not (mat_a.requires_grad or mat_b.requires_grad):
                if offs is not None and offs.dtype != torch.int32:
                    offs = offs.to(torch.int32)
                return F.grouped_mm(mat_a, mat_b, offs=offs)
            return _HybridSliceGroupedMMFunction.apply(mat_a, mat_b, offs, recv_counts)
        if not torch.is_grad_enabled() or not (mat_a.requires_grad or mat_b.requires_grad):
            return _slice_grouped_mm_forward(mat_a, mat_b, recv_counts)
        return _SliceGroupedMMFunction.apply(mat_a, mat_b, recv_counts)
    if not torch.is_grad_enabled() or not (mat_a.requires_grad or mat_b.requires_grad):
        if offs is not None and offs.dtype != torch.int32:
            offs = offs.to(torch.int32)
        return F.grouped_mm(mat_a, mat_b, offs=offs)
    return _GroupedMMFunction.apply(mat_a, mat_b, offs)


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
                            return _ReplaySliceGroupedMMFunction.apply(mat_a, mat_b, saved_out, recv_counts)
                        return _ReplayGroupedMMFunction.apply(mat_a, mat_b, offs, saved_out)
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
