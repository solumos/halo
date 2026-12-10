"""Terminal-op forward skips for scoped reentrant activation-checkpoint recompute, and memoized chaining-safe hook
checks shared across model families."""

from __future__ import annotations

import contextlib
import functools
import threading
from collections.abc import Callable

import torch
import torch.utils.checkpoint as torch_checkpoint
from torch import nn
from torch.autograd.function import once_differentiable

from halo.env import uses_ep_async_dw
from halo.hardware import is_cuda_stream_capturing
from halo.kernels.rms_norm import rms_norm_scale_with_rstd
from halo.models.adaptive_checkpointing import is_adaptive_probe_active

NO_RNG_CKPT_ATTR = "_halo_no_rng_ckpt"
_SAFE_HOOKS_CACHE_ATTR = "_halo_chaining_safe_hooks_cache"
_NN_MODULE = nn.modules.module
_PLAIN_REPLAY_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
# Above 16k tokens, running shared_experts on a side stream fragments the CUDA caching allocator across streams
# on tight-HBM EP4 layers; <=16k keeps full forward/backward overlap with zero allocator bloat.
SHARED_OVERLAP_MAX_TOKENS = 16384

# Per-thread target id of the terminal nn.Linear skipping its forward GEMM in reentrant checkpoint recompute.
_skip_terminal_tls = threading.local()
# Per-thread override for ``_FusedGluMLP`` Pass-1 replay reservation (e.g. Mistral 4 ``(3, 8)`` cap ratio).
_glu_replay_reserve_tls = threading.local()
# Per-device dedicated CUDA streams and thread-local handoff for EP ``shared_experts`` overlap.
_shared_overlap_stream_lock = threading.Lock()
_shared_overlap_streams: dict[int, torch.cuda.Stream] = {}
_shared_sync_queued_params: dict[tuple[int, int], list[nn.Parameter]] = {}
_shared_overlap_tls = threading.local()
# Per-thread RMSNorm source handoff so uncheckpointed dual-linear MLP projections drop saving normed ``x``.
_rms_norm_src_tls = threading.local()


@contextlib.contextmanager
def scoped_rms_norm_source(
    norm_out: torch.Tensor | None,
    residual: torch.Tensor | None,
    weight: torch.Tensor | None,
    rstd: torch.Tensor | None,
    *,
    casting_mode: str = "llama",
    offset: float = 0.0,
):
    """Expose ``(residual, weight, rstd)`` in TLS so a downstream :class:`FusedPackedDualLinear` or
    :class:`FusedDualLinear` can drop saving ``norm_out`` and recompute it via ``rms_norm_scale_with_rstd``."""
    if (
        norm_out is None
        or residual is None
        or weight is None
        or rstd is None
        or not torch.is_grad_enabled()
        or not norm_out.is_cuda
        or residual.device != norm_out.device
        or weight.device != norm_out.device
        or rstd.device != norm_out.device
        or not norm_out.is_contiguous()
        or not residual.is_contiguous()
        or not weight.is_contiguous()
        or not rstd.is_contiguous()
        or hasattr(weight, "_local_tensor")
        or type(weight.data) is not torch.Tensor
        or torch.compiler.is_compiling()
        or torch.is_anomaly_enabled()
        or is_cuda_stream_capturing()
    ):
        yield
        return
    prev = getattr(_rms_norm_src_tls, "src", None)
    _rms_norm_src_tls.src = (
        norm_out.data_ptr(),
        norm_out._version,
        norm_out.shape,
        norm_out.dtype,
        residual.detach(),
        weight,
        rstd.detach(),
        casting_mode,
        float(offset),
    )
    try:
        yield
    finally:
        _rms_norm_src_tls.src = prev


def _pop_rms_norm_source(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, str, float] | None:
    src = getattr(_rms_norm_src_tls, "src", None)
    if src is None:
        return None
    norm_ptr, norm_ver, norm_shape, norm_dtype, res, weight, rstd, casting_mode, offset = src
    if (
        x.data_ptr() != norm_ptr
        or x._version != norm_ver
        or x.shape != norm_shape
        or x.dtype != norm_dtype
        or x.device != res.device
        or not x.is_contiguous()
    ):
        return None
    _rms_norm_src_tls.src = None
    return res, weight, rstd, casting_mode, offset


def get_glu_replay_reserve_fn() -> Callable | None:
    """Return the active thread-local Pass-1 GLU replay reservation callable, or ``None`` for default budgeting."""
    return getattr(_glu_replay_reserve_tls, "reserve_fn", None)


@contextlib.contextmanager
def scoped_glu_replay_reserve(reserve_fn: Callable | None):
    """Temporarily override the Pass-1 replay reservation callable used by Liger ``_FusedGluMLP``."""
    prev = getattr(_glu_replay_reserve_tls, "reserve_fn", None)
    _glu_replay_reserve_tls.reserve_fn = reserve_fn
    try:
        yield
    finally:
        _glu_replay_reserve_tls.reserve_fn = prev


def _has_module_hooks(module: nn.Module) -> bool:
    return bool(
        module._forward_hooks
        or module._forward_pre_hooks
        or module._backward_hooks
        or module._backward_pre_hooks
        or module._state_dict_hooks
        or module._state_dict_pre_hooks
    )


_SHARED_EVENT_RING_SIZE = 32
_shared_overlap_events: dict[int, list[torch.cuda.Event]] = {}
_shared_overlap_cursors: dict[int, int] = {}


def _next_shared_event(device: torch.device) -> torch.cuda.Event:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    with _shared_overlap_stream_lock:
        ring = _shared_overlap_events.get(dev_idx)
        if ring is None:
            ring = [torch.cuda.Event() for _ in range(_SHARED_EVENT_RING_SIZE)]
            _shared_overlap_events[dev_idx] = ring
            _shared_overlap_cursors[dev_idx] = 0
        cursor = _shared_overlap_cursors[dev_idx]
        ev = ring[cursor]
        _shared_overlap_cursors[dev_idx] = (cursor + 1) % _SHARED_EVENT_RING_SIZE
        return ev


def get_shared_overlap_stream(device: torch.device) -> torch.cuda.Stream:
    """Return the dedicated per-device CUDA stream for EP ``shared_experts`` overlap."""
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    stream = _shared_overlap_streams.get(dev_idx)
    if stream is not None:
        return stream
    with _shared_overlap_stream_lock:
        stream = _shared_overlap_streams.get(dev_idx)
        if stream is None:
            stream = torch.cuda.Stream(device=dev_idx)
            _shared_overlap_streams[dev_idx] = stream
        return stream


def has_active_shared_overlap() -> bool:
    """True when an outer :func:`scoped_shared_overlap` owns side-stream overlap for the current layer."""
    return getattr(_shared_overlap_tls, "state", None) is not None


def sync_shared_overlap_stream_on_backward_exit(device: torch.device, params: tuple[nn.Parameter, ...] = ()) -> None:
    """Queue a backward-exit callback syncing the current stream with the per-device shared-overlap stream."""
    task_id = torch._C._current_graph_task_id()
    if task_id == -1:
        return
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (task_id, dev_idx)
    with _shared_overlap_stream_lock:
        queued = _shared_sync_queued_params.get(key)
        if queued is not None:
            if params:
                queued.extend(params)
            return
        _shared_sync_queued_params[key] = list(params)

    def _sync_cb() -> None:
        with _shared_overlap_stream_lock:
            cb_params = _shared_sync_queued_params.pop(key, ())
            stream = _shared_overlap_streams.get(dev_idx)
        if stream is not None:
            cur = torch.cuda.current_stream(dev_idx)
            cur.wait_stream(stream)
            for p in cb_params:
                if p.grad is not None:
                    p.grad.record_stream(cur)

    torch.autograd.Variable._execution_engine.queue_callback(_sync_cb)


def supports_shared_experts_overlap(
    shared_mod: nn.Module | None,
    x: torch.Tensor,
    *,
    expected_types: tuple[type, ...],
) -> bool:
    """True when ``shared_mod`` can overlap on a dedicated CUDA stream alongside EP routed experts."""
    if (
        shared_mod is None
        or not isinstance(shared_mod, expected_types)
        or not x.is_cuda
        or x.numel() == 0
        or (x.ndim >= 2 and x.shape[-1] > 0 and (x.numel() // x.shape[-1]) > SHARED_OVERLAP_MAX_TOKENS)
        or not uses_ep_async_dw()
        or torch.compiler.is_compiling()
        or torch.is_anomaly_enabled()
        or torch.is_inference_mode_enabled()
        or torch.are_deterministic_algorithms_enabled()
        or is_cuda_stream_capturing()
        or is_adaptive_probe_active()
        or _NN_MODULE._global_forward_hooks
        or _NN_MODULE._global_forward_pre_hooks
        or _NN_MODULE._global_backward_hooks
        or _NN_MODULE._global_backward_pre_hooks
        or _has_module_hooks(shared_mod)
    ):
        return False
    for sub in shared_mod.modules():
        if sub is not shared_mod and _has_module_hooks(sub):
            return False
        if (isinstance(sub, nn.modules.dropout._DropoutNd) and sub.p > 0) or getattr(
            sub, "stochastic_rounding", False
        ):
            return False
    for p in shared_mod.parameters():
        if type(p.data) is not torch.Tensor or hasattr(p, "_local_tensor"):
            return False
        if getattr(p, "_backward_hooks", None) or getattr(p, "_post_accumulate_grad_hooks", None):
            return False
        if p.grad is not None and type(p.grad) is not torch.Tensor:
            return False
    return True


def run_with_shared_overlap(module: nn.Module, x: torch.Tensor, body_fn: Callable, *args) -> torch.Tensor:
    """Consume a prelaunched ``shared_experts`` output or run ``body_fn`` on the dedicated overlap stream."""
    ov = getattr(_shared_overlap_tls, "state", None)
    if ov is not None and ov[1] == id(module):
        kind = ov[0]
        if kind == "precomputed":
            _shared_overlap_tls.state = None
            _, _, orig_x_id, shared_out, _side, ev_fwd = ov
            cur = torch.cuda.current_stream(x.device)
            cur.wait_event(ev_fwd)
            if id(x) == orig_x_id:
                shared_out.record_stream(cur)
                return shared_out
            return body_fn(module, x, *args)
        if kind == "recompute_stream":
            _shared_overlap_tls.state = None
            _, _, side = ov
            cur = torch.cuda.current_stream(x.device)
            ev_in = _next_shared_event(x.device)
            ev_in.record(cur)
            side.wait_event(ev_in)
            x.record_stream(side)
            for p in module.parameters():
                if p.grad is not None:
                    p.grad.record_stream(side)
            ev_fwd = _next_shared_event(x.device)
            try:
                with torch.cuda.stream(side):
                    out = body_fn(module, x, *args)
            finally:
                ev_fwd.record(side)
                cur.wait_event(ev_fwd)
            out.record_stream(cur)
            return out
    return body_fn(module, x, *args)


@contextlib.contextmanager
def scoped_shared_overlap(
    shared_mod: nn.Module | None,
    hidden_states: torch.Tensor,
    sync_t: torch.Tensor,
    *,
    is_prelaunch_fwd: bool,
    is_recomp_bwd: bool,
):
    """Prelaunch ``shared_mod`` on the dedicated overlap stream (Pass 1 / uncheckpointed) or route its Pass-2
    recompute onto that stream, syncing backward on ``sync_t`` and at backward exit."""
    sync_ok = (not torch.is_grad_enabled()) or sync_t.requires_grad
    if shared_mod is None or not sync_ok or not (is_prelaunch_fwd or is_recomp_bwd):
        yield
        return
    prev_ov = getattr(_shared_overlap_tls, "state", None)
    ov_ev: torch.cuda.Event | None = None
    ov_side = get_shared_overlap_stream(hidden_states.device)
    try:
        if is_prelaunch_fwd:
            cur = torch.cuda.current_stream(hidden_states.device)
            ev_in = _next_shared_event(hidden_states.device)
            ev_in.record(cur)
            ov_side.wait_event(ev_in)
            hidden_states.record_stream(ov_side)
            for p in shared_mod.parameters():
                if p.grad is not None:
                    p.grad.record_stream(ov_side)
            ov_ev = _next_shared_event(hidden_states.device)
            try:
                with torch.cuda.stream(ov_side):
                    pre_shared_out = shared_mod(hidden_states)
                ov_ev.record(ov_side)
            except BaseException:
                ov_ev.record(ov_side)
                cur.wait_event(ov_ev)
                raise
            _shared_overlap_tls.state = (
                "precomputed",
                id(shared_mod),
                id(hidden_states),
                pre_shared_out,
                ov_side,
                ov_ev,
            )
        else:
            _shared_overlap_tls.state = ("recompute_stream", id(shared_mod), ov_side)
        if torch.is_grad_enabled():
            _ov_side = ov_side
            _ov_dev = hidden_states.device
            _ov_params = tuple(shared_mod.parameters())

            def _sync_shared_bwd(grad, _s=_ov_side, _d=_ov_dev, _ps=_ov_params):
                cur = torch.cuda.current_stream(_d)
                ev_bwd = _next_shared_event(_d)
                ev_bwd.record(_s)
                cur.wait_event(ev_bwd)
                for p in _ps:
                    if p.grad is not None:
                        p.grad.record_stream(cur)
                sync_shared_overlap_stream_on_backward_exit(_d, _ps)
                return grad

            sync_t.register_hook(_sync_shared_bwd)
        yield
    finally:
        leftover = getattr(_shared_overlap_tls, "state", None)
        if leftover is not None and leftover is not prev_ov and ov_ev is not None:
            torch.cuda.current_stream(hidden_states.device).wait_event(ov_ev)
        _shared_overlap_tls.state = prev_ov


class SkipFwdLinear(torch.autograd.Function):
    """Terminal bias-free linear for reentrant checkpoint recompute: skips the discarded forward GEMM while computing
    exact ``dx = dy @ W`` and ``dW = dy.T @ x`` in backward."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(x, weight)
        return torch.empty((*x.shape[:-1], weight.shape[0]), dtype=x.dtype, device=x.device)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        x, weight = ctx.saved_tensors
        in_features = weight.shape[1]
        out_features = weight.shape[0]
        if x.numel() == 0:
            dx = torch.empty_like(x) if ctx.needs_input_grad[0] else None
            dw = torch.zeros_like(weight) if ctx.needs_input_grad[1] else None
            return dx, dw
        with torch.amp.autocast(weight.device.type, enabled=False):
            g2d = grad_output.reshape(-1, out_features)
            if 0 in g2d.stride():
                g2d = g2d.contiguous()
            if g2d.dtype != weight.dtype:
                g2d = g2d.to(weight.dtype)
            dx = torch.mm(g2d, weight).view_as(x) if ctx.needs_input_grad[0] else None
            if ctx.needs_input_grad[1]:
                x2d = x.reshape(-1, in_features)
                if 0 in x2d.stride():
                    x2d = x2d.contiguous()
                dw = torch.mm(g2d.t(), x2d)
            else:
                dw = None
        return dx, dw


class SkipFwdLinearZeroAlloc(torch.autograd.Function):
    """Zero-allocation bias-free linear skip for Pass-2 recompute when the downstream op replays a Pass-1 output and
    never reads this op's forward buffer (e.g. ``o_proj`` feeding replayed ``post_attention_layernorm``)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        save_x = ctx.needs_input_grad[1]
        if save_x:
            ctx.save_for_backward(x, weight)
        else:
            ctx.save_for_backward(weight)
        ctx.saved_x = save_x
        ctx.x_shape = x.shape
        ctx.x_numel = x.numel()
        ctx.x_dtype = x.dtype
        ctx.x_device = x.device
        return torch.empty((1,), dtype=x.dtype, device=x.device).expand(*x.shape[:-1], weight.shape[0])

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        if ctx.saved_x:
            return SkipFwdLinear.backward(ctx, grad_output)
        (weight,) = ctx.saved_tensors
        if not ctx.needs_input_grad[0]:
            return None, None
        if ctx.x_numel == 0:
            return torch.empty(ctx.x_shape, dtype=ctx.x_dtype, device=ctx.x_device), None
        with torch.amp.autocast(weight.device.type, enabled=False):
            g2d = grad_output.reshape(-1, weight.shape[0])
            if 0 in g2d.stride():
                g2d = g2d.contiguous()
            if g2d.dtype != weight.dtype:
                g2d = g2d.to(weight.dtype)
            dx = torch.mm(g2d, weight).view(ctx.x_shape)
            if dx.dtype != ctx.x_dtype:
                dx = dx.to(ctx.x_dtype)
        return dx, None


class NonReentrantSkipFwdLinear(torch.autograd.Function):
    """Same-arity terminal bias-free linear for non-reentrant checkpoint recompute: Pass 1 runs ``F.linear`` while
    Pass 2 skips the discarded forward GEMM, saving the identical ``(x, weight)`` pair in both passes."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, skip_fwd: bool) -> torch.Tensor:
        ctx.save_for_backward(x, weight)
        if skip_fwd:
            return torch.empty((*x.shape[:-1], weight.shape[0]), dtype=x.dtype, device=x.device)
        with torch.amp.autocast(weight.device.type, enabled=False):
            return torch.nn.functional.linear(x, weight)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        dx, dw = SkipFwdLinear.backward(ctx, grad_output)
        return dx, dw, None


class NonReentrantReplayLinear(torch.autograd.Function):
    """Same-arity bias-free linear for non-reentrant checkpoint recompute: Pass 1 runs ``F.linear`` while Pass 2
    replays ``replay_out`` without a forward GEMM, saving the identical ``(x, weight)`` pair in both passes."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        replay_out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        ctx.save_for_backward(x, weight)
        if replay_out is not None:
            out = replay_out.detach()
            if out.is_cuda:
                out.record_stream(torch.cuda.current_stream(out.device))
            return out.view_as(out)
        with torch.amp.autocast(weight.device.type, enabled=False):
            return torch.nn.functional.linear(x, weight)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        dx, dw = SkipFwdLinear.backward(ctx, grad_output)
        return dx, dw, None


class ReplayLinear(torch.autograd.Function):
    """Pass-2 recompute replay for a bias-free linear projection (zero fwd GEMM, exact bwd on live FSDP2 weight)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, saved_out: torch.Tensor) -> torch.Tensor:
        save_x = ctx.needs_input_grad[1]
        if save_x:
            ctx.save_for_backward(x, weight)
        else:
            ctx.save_for_backward(weight)
        ctx.saved_x = save_x
        ctx.x_shape = x.shape
        ctx.x_numel = x.numel()
        ctx.x_dtype = x.dtype
        ctx.x_device = x.device
        out = saved_out.detach()
        if out.is_cuda:
            out.record_stream(torch.cuda.current_stream(out.device))
        return out.view_as(out)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        if ctx.saved_x:
            dx, dw = SkipFwdLinear.backward(ctx, grad_out)
            return dx, dw, None
        (weight,) = ctx.saved_tensors
        if not ctx.needs_input_grad[0]:
            return None, None, None
        if ctx.x_numel == 0:
            return torch.empty(ctx.x_shape, dtype=ctx.x_dtype, device=ctx.x_device), None, None
        with torch.amp.autocast(weight.device.type, enabled=False):
            g2d = grad_out.reshape(-1, weight.shape[0])
            if 0 in g2d.stride():
                g2d = g2d.contiguous()
            if g2d.dtype != weight.dtype:
                g2d = g2d.to(weight.dtype)
            dx = torch.mm(g2d, weight).view(ctx.x_shape)
            if dx.dtype != ctx.x_dtype:
                dx = dx.to(ctx.x_dtype)
        return dx, None, None


class ReplayBiasedLinear(torch.autograd.Function):
    """Pass-2 recompute replay for a plain ``nn.Linear`` with optional bias: skips the forward GEMM and executes the
    exact ``torch.mm`` + bias-sum backward against live FSDP2 weights, dropping ``x`` when weights are frozen."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        saved_out: torch.Tensor,
    ) -> torch.Tensor:
        save_x = ctx.needs_input_grad[1]
        if save_x:
            ctx.save_for_backward(x, weight)
        else:
            ctx.save_for_backward(weight)
        ctx.saved_x = save_x
        ctx.x_shape = x.shape
        ctx.x_numel = x.numel()
        ctx.x_dtype = x.dtype
        ctx.x_device = x.device
        ctx.bias_dtype = bias.dtype if bias is not None else None
        out = saved_out.detach()
        if out.is_cuda:
            out.record_stream(torch.cuda.current_stream(out.device))
        return out.view_as(out)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        needs_x, needs_w, needs_b = ctx.needs_input_grad[:3]
        if ctx.saved_x:
            x, weight = ctx.saved_tensors
        else:
            x = None
            (weight,) = ctx.saved_tensors
        if not (needs_x or needs_w or (needs_b and ctx.bias_dtype is not None)):
            return None, None, None, None
        if ctx.x_numel == 0:
            dx = torch.empty(ctx.x_shape, dtype=ctx.x_dtype, device=ctx.x_device) if needs_x else None
            dw = torch.zeros_like(weight) if needs_w else None
            if needs_b and ctx.bias_dtype is not None:
                if grad_out.numel() > 0:
                    db = grad_out.reshape(-1, weight.shape[0]).sum(dim=0).to(ctx.bias_dtype)
                else:
                    db = torch.zeros(weight.shape[0], dtype=ctx.bias_dtype, device=weight.device)
            else:
                db = None
            return dx, dw, db, None
        with torch.amp.autocast(weight.device.type, enabled=False):
            g2d = grad_out.reshape(-1, weight.shape[0])
            if 0 in g2d.stride():
                g2d = g2d.contiguous()
            if g2d.dtype != weight.dtype:
                g2d = g2d.to(weight.dtype)
            dx: torch.Tensor | None = None
            if needs_x:
                dx = torch.mm(g2d, weight).view(ctx.x_shape)
                if dx.dtype != ctx.x_dtype:
                    dx = dx.to(ctx.x_dtype)
            dw: torch.Tensor | None = None
            if needs_w and x is not None:
                x2d = x.reshape(-1, x.shape[-1])
                if 0 in x2d.stride():
                    x2d = x2d.contiguous()
                if x2d.dtype != weight.dtype:
                    x2d = x2d.to(weight.dtype)
                dw = torch.mm(g2d.t(), x2d)
            db: torch.Tensor | None = None
            if needs_b and ctx.bias_dtype is not None:
                db = g2d.sum(dim=0)
                if db.dtype != ctx.bias_dtype:
                    db = db.to(ctx.bias_dtype)
        return dx, dw, db, None


def _dual_linear_backward_impl(
    x: torch.Tensor | None,
    w1: torch.Tensor,
    w2: torch.Tensor,
    g1: torch.Tensor | None,
    g2: torch.Tensor | None,
    needs_x: bool,
    needs_w1: bool,
    needs_w2: bool,
    *,
    x_shape: tuple[int, ...] | None = None,
    x_dtype: torch.dtype | None = None,
    x_numel: int | None = None,
    x_device: torch.device | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    if (g1 is None and g2 is None) or not (needs_x or needs_w1 or needs_w2):
        return None, None, None
    numel = x.numel() if x is not None else int(x_numel or 0)
    shape = x.shape if x is not None else x_shape
    dtype = x.dtype if x is not None else x_dtype
    device = x.device if x is not None else x_device
    assert shape is not None and dtype is not None and device is not None
    if numel == 0:
        return (
            torch.empty(shape, dtype=dtype, device=device) if needs_x else None,
            torch.zeros_like(w1) if needs_w1 else None,
            torch.zeros_like(w2) if needs_w2 else None,
        )
    with torch.amp.autocast(w1.device.type, enabled=False):
        g1_2d = (g1.to(w1.dtype) if g1.dtype != w1.dtype else g1).reshape(-1, w1.shape[0]) if g1 is not None else None
        if g1_2d is not None and 0 in g1_2d.stride():
            g1_2d = g1_2d.contiguous()
        g2_2d = (g2.to(w2.dtype) if g2.dtype != w2.dtype else g2).reshape(-1, w2.shape[0]) if g2 is not None else None
        if g2_2d is not None and 0 in g2_2d.stride():
            g2_2d = g2_2d.contiguous()
        dx: torch.Tensor | None = None
        if needs_x:
            if g1_2d is not None:
                dx = torch.mm(g1_2d, w1)
            if g2_2d is not None:
                if dx is None:
                    dx = torch.mm(g2_2d, w2)
                else:
                    torch.addmm(dx, g2_2d, w2, out=dx)
            if dx is not None:
                dx = dx.view(shape)
                if dx.dtype != dtype:
                    dx = dx.to(dtype)
        x2d: torch.Tensor | None = None
        if needs_w1 or needs_w2:
            assert x is not None
            x_c = x.to(w1.dtype) if x.dtype != w1.dtype else x
            x2d = x_c.reshape(-1, x_c.shape[-1])
            if 0 in x2d.stride():
                x2d = x2d.contiguous()
        dw1 = torch.mm(g1_2d.t(), x2d) if (needs_w1 and g1_2d is not None and x2d is not None) else None
        dw2 = torch.mm(g2_2d.t(), x2d) if (needs_w2 and g2_2d is not None and x2d is not None) else None
    return dx, dw1, dw2


class FusedDualLinear(torch.autograd.Function):
    """Fused forward+backward for two bias-free linears sharing ``x`` (single ``mm`` + in-place ``addmm`` ``dx`` and
    L2-hot back-to-back ``dW`` on live FSDP2 weights, avoiding duplicate ``dx`` allocation and add)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        ctx.set_materialize_grads(False)
        norm_src = _pop_rms_norm_source(x) if torch.is_grad_enabled() else None
        ctx.has_norm_src = norm_src is not None
        if norm_src is not None:
            res, norm_w, rstd, casting_mode, offset = norm_src
            if res.is_cuda:
                cur_stream = torch.cuda.current_stream(res.device)
                res.record_stream(cur_stream)
                rstd.record_stream(cur_stream)
                norm_w.record_stream(cur_stream)
            ctx.x_shape = x.shape
            ctx.x_dtype = x.dtype
            ctx.x_numel = x.numel()
            ctx.x_device = x.device
            ctx.norm_casting_mode = casting_mode
            ctx.norm_offset = offset
            ctx.save_for_backward(res, norm_w, rstd, w1, w2)
        else:
            ctx.save_for_backward(x, w1, w2)
        with torch.amp.autocast(w1.device.type, enabled=False):
            return torch.nn.functional.linear(x, w1), torch.nn.functional.linear(x, w2)

    @staticmethod
    @once_differentiable
    def backward(ctx, g1: torch.Tensor | None, g2: torch.Tensor | None):
        needs_x, needs_w1, needs_w2 = ctx.needs_input_grad[0], ctx.needs_input_grad[1], ctx.needs_input_grad[2]
        if not ctx.has_norm_src:
            x, w1, w2 = ctx.saved_tensors
            return _dual_linear_backward_impl(x, w1, w2, g1, g2, needs_x, needs_w1, needs_w2)
        res, norm_w, rstd, w1, w2 = ctx.saved_tensors
        if res.is_cuda:
            bwd_stream = torch.cuda.current_stream(res.device)
            res.record_stream(bwd_stream)
            rstd.record_stream(bwd_stream)
            norm_w.record_stream(bwd_stream)
        if not (needs_x or needs_w1 or needs_w2) or (g1 is None and g2 is None):
            return None, None, None
        x_rec: torch.Tensor | None = None
        if (needs_w1 or needs_w2) and ctx.x_numel > 0:
            x_rec = rms_norm_scale_with_rstd(
                res,
                norm_w,
                rstd,
                casting_mode=ctx.norm_casting_mode,
                offset=ctx.norm_offset,
                out_dtype=ctx.x_dtype,
            )
        try:
            return _dual_linear_backward_impl(
                x_rec,
                w1,
                w2,
                g1,
                g2,
                needs_x,
                needs_w1,
                needs_w2,
                x_shape=ctx.x_shape,
                x_dtype=ctx.x_dtype,
                x_numel=ctx.x_numel,
                x_device=ctx.x_device,
            )
        finally:
            del x_rec


def can_alias_cat_dim0(*tensors: torch.Tensor) -> bool:
    """True when ``>= 2`` 1-D or 2-D plain tensors sit back-to-back in one storage so dim-0 concat needs no copy."""
    if len(tensors) < 2:
        return False
    first = tensors[0]
    ndim = first.ndim
    if (
        ndim not in (1, 2)
        or type(first.data) is not torch.Tensor
        or hasattr(first, "_local_tensor")
        or not first.is_contiguous()
        or first.numel() <= 0
    ):
        return False
    storage = first.untyped_storage()
    storage_ptr = storage.data_ptr()
    expected_ptr = first.data_ptr() + first.nbytes
    total_numel = first.numel()
    tail_shape = first.shape[1:]
    dtype = first.dtype
    device = first.device
    for t in tensors[1:]:
        if (
            t.ndim != ndim
            or type(t.data) is not torch.Tensor
            or hasattr(t, "_local_tensor")
            or not t.is_contiguous()
            or t.numel() <= 0
            or t.shape[1:] != tail_shape
            or t.dtype != dtype
            or t.device != device
            or t.untyped_storage().data_ptr() != storage_ptr
            or t.data_ptr() != expected_ptr
        ):
            return False
        expected_ptr += t.nbytes
        total_numel += t.numel()
    return storage.nbytes() >= (first.storage_offset() + total_numel) * first.element_size()


def try_alias_cat_dim0_no_grad(*tensors: torch.Tensor) -> torch.Tensor | None:
    """Zero-copy dim-0 concatenation view under ``no_grad`` when 1-D or 2-D tensors sit back-to-back."""
    if torch.is_grad_enabled() or not can_alias_cat_dim0(*tensors):
        return None
    first = tensors[0]
    total_dim0 = sum(t.shape[0] for t in tensors)
    out = torch.empty((0,), dtype=first.dtype, device=first.device)
    out.set_(
        first.untyped_storage(),
        first.storage_offset(),
        (total_dim0, *first.shape[1:]),
        (first.shape[1], 1) if first.ndim == 2 else (1,),
    )
    return out


def _packed_dual_linear_backward(
    x: torch.Tensor | None,
    w1: torch.Tensor,
    w2: torch.Tensor,
    grad_out: torch.Tensor | None,
    needs_x: bool,
    needs_w1: bool,
    needs_w2: bool,
    *,
    x_shape: tuple[int, ...] | None = None,
    x_dtype: torch.dtype | None = None,
    x_numel: int | None = None,
    x_nbytes: int | None = None,
    x_device: torch.device | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    if grad_out is None or not (needs_x or needs_w1 or needs_w2):
        return None, None, None
    numel = x.numel() if x is not None else int(x_numel or 0)
    shape = x.shape if x is not None else x_shape
    dtype = x.dtype if x is not None else x_dtype
    nbytes = x.nbytes if x is not None else int(x_nbytes or 0)
    device = x.device if x is not None else x_device
    assert shape is not None and dtype is not None and device is not None
    if numel == 0:
        return (
            torch.empty(shape, dtype=dtype, device=device) if needs_x else None,
            torch.zeros_like(w1) if needs_w1 else None,
            torch.zeros_like(w2) if needs_w2 else None,
        )
    d1, d2 = w1.shape[0], w2.shape[0]
    with torch.amp.autocast(w1.device.type, enabled=False):
        go_2d = (grad_out.to(w1.dtype) if grad_out.dtype != w1.dtype else grad_out).reshape(-1, d1 + d2)
        if 0 in go_2d.stride():
            go_2d = go_2d.contiguous()
        dx: torch.Tensor | None = None
        if needs_x:
            w_cat = try_alias_cat_dim0_no_grad(w1, w2)
            if w_cat is None and nbytes > 2 * (w1.nbytes + w2.nbytes):
                w_cat = torch.cat((w1, w2), dim=0)
            if w_cat is not None:
                dx = torch.mm(go_2d, w_cat).view(shape)
                del w_cat
            else:
                g1, g2 = go_2d.split((d1, d2), dim=-1)
                dx_2d = torch.mm(g1, w1)
                torch.addmm(dx_2d, g2, w2, out=dx_2d)
                dx = dx_2d.view(shape)
            if dx.dtype != dtype:
                dx = dx.to(dtype)
        dw1: torch.Tensor | None = None
        dw2: torch.Tensor | None = None
        if needs_w1 or needs_w2:
            assert x is not None
            x_c = x.to(w1.dtype) if x.dtype != w1.dtype else x
            x2d = x_c.reshape(-1, x_c.shape[-1])
            if 0 in x2d.stride():
                x2d = x2d.contiguous()
            if needs_w1 and needs_w2:
                dw_cat = torch.mm(go_2d.t(), x2d)
                dw1, dw2 = dw_cat.split((d1, d2), dim=0)
            elif needs_w1:
                dw1 = torch.mm(go_2d[:, :d1].t(), x2d)
            else:
                dw2 = torch.mm(go_2d[:, d1:].t(), x2d)
    return dx, dw1, dw2


class FusedPackedDualLinear(torch.autograd.Function):
    """Fused packed forward+backward for two bias-free linears sharing ``x``, emitting one ``[..., d1 + d2]`` tensor
    for packed GLU kernels while saving only original ``(x, w1, w2)`` (FSDP2-reshard safe)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor) -> torch.Tensor:
        ctx.set_materialize_grads(False)
        norm_src = _pop_rms_norm_source(x) if torch.is_grad_enabled() else None
        ctx.has_norm_src = norm_src is not None
        if norm_src is not None:
            res, norm_w, rstd, casting_mode, offset = norm_src
            if res.is_cuda:
                cur_stream = torch.cuda.current_stream(res.device)
                res.record_stream(cur_stream)
                rstd.record_stream(cur_stream)
                norm_w.record_stream(cur_stream)
            ctx.x_shape = x.shape
            ctx.x_dtype = x.dtype
            ctx.x_numel = x.numel()
            ctx.x_nbytes = x.nbytes
            ctx.x_device = x.device
            ctx.norm_casting_mode = casting_mode
            ctx.norm_offset = offset
            ctx.save_for_backward(res, norm_w, rstd, w1, w2)
        else:
            ctx.save_for_backward(x, w1, w2)
        m1, m2 = w1.shape[0], w2.shape[0]
        if x.numel() == 0:
            return x.new_empty((*x.shape[:-1], m1 + m2))
        with torch.amp.autocast(w1.device.type, enabled=False):
            w_cat = try_alias_cat_dim0_no_grad(w1, w2)
            if w_cat is None:
                if (
                    x.is_cuda
                    and x.nbytes <= 2 * (w1.nbytes + w2.nbytes)
                    and w1.dtype == x.dtype
                    and w2.dtype == x.dtype
                    and w1.is_contiguous()
                    and w2.is_contiguous()
                    and (m1 % 8) == 0
                    and (m2 % 8) == 0
                ):
                    x_2d = x.reshape(-1, x.shape[-1])
                    if 0 in x_2d.stride():
                        x_2d = x_2d.contiguous()
                    out_2d = x.new_empty((x_2d.shape[0], m1 + m2))
                    torch.mm(x_2d, w1.t(), out=out_2d[:, :m1])
                    torch.mm(x_2d, w2.t(), out=out_2d[:, m1:])
                    return out_2d.view(*x.shape[:-1], m1 + m2)
                w_cat = torch.cat((w1, w2), dim=0)
            out = torch.nn.functional.linear(x, w_cat)
            del w_cat
            return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor | None):
        needs_x, needs_w1, needs_w2 = ctx.needs_input_grad[0], ctx.needs_input_grad[1], ctx.needs_input_grad[2]
        if not ctx.has_norm_src:
            x, w1, w2 = ctx.saved_tensors
            return _packed_dual_linear_backward(x, w1, w2, grad_out, needs_x, needs_w1, needs_w2)
        res, norm_w, rstd, w1, w2 = ctx.saved_tensors
        if res.is_cuda:
            bwd_stream = torch.cuda.current_stream(res.device)
            res.record_stream(bwd_stream)
            rstd.record_stream(bwd_stream)
            norm_w.record_stream(bwd_stream)
        if grad_out is None or not (needs_x or needs_w1 or needs_w2):
            return None, None, None
        x_rec: torch.Tensor | None = None
        if (needs_w1 or needs_w2) and ctx.x_numel > 0:
            x_rec = rms_norm_scale_with_rstd(
                res,
                norm_w,
                rstd,
                casting_mode=ctx.norm_casting_mode,
                offset=ctx.norm_offset,
                out_dtype=ctx.x_dtype,
            )
        try:
            return _packed_dual_linear_backward(
                x_rec,
                w1,
                w2,
                grad_out,
                needs_x,
                needs_w1,
                needs_w2,
                x_shape=ctx.x_shape,
                x_dtype=ctx.x_dtype,
                x_numel=ctx.x_numel,
                x_nbytes=ctx.x_nbytes,
                x_device=ctx.x_device,
            )
        finally:
            del x_rec


class ReplayPackedDualLinear(torch.autograd.Function):
    """Pass-2 zero-GEMM replay for packed ``[gate, up]`` feeding ``glu.packed`` with single-GEMM ``dx`` and ``dW``."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, saved_gu: torch.Tensor) -> torch.Tensor:
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(x, w1, w2)
        gu = saved_gu.detach()
        if gu.is_cuda:
            gu.record_stream(torch.cuda.current_stream(gu.device))
        return gu.view_as(gu)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor | None):
        x, w1, w2 = ctx.saved_tensors
        dx, dw1, dw2 = _packed_dual_linear_backward(
            x, w1, w2, grad_out, ctx.needs_input_grad[0], ctx.needs_input_grad[1], ctx.needs_input_grad[2]
        )
        return dx, dw1, dw2, None


class ReplayDualLinear(torch.autograd.Function):
    """Pass-2 recompute replay for two bias-free linears sharing ``x`` (zero fwd GEMMs, fused ``mm`` + ``addmm``
    ``dx`` and L2-hot back-to-back ``dW`` on live FSDP2 weights)."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        saved_o1: torch.Tensor,
        saved_o2: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(x, w1, w2)
        o1 = saved_o1.detach()
        o2 = saved_o2.detach()
        if o1.is_cuda:
            stream = torch.cuda.current_stream(o1.device)
            o1.record_stream(stream)
            o2.record_stream(stream)
        return o1.view_as(o1), o2.view_as(o2)

    @staticmethod
    @once_differentiable
    def backward(ctx, g1: torch.Tensor | None, g2: torch.Tensor | None):
        x, w1, w2 = ctx.saved_tensors
        dx, dw1, dw2 = _dual_linear_backward_impl(
            x, w1, w2, g1, g2, ctx.needs_input_grad[0], ctx.needs_input_grad[1], ctx.needs_input_grad[2]
        )
        return dx, dw1, dw2, None, None


class ReplayTripleLinear(torch.autograd.Function):
    """Pass-2 recompute replay for three bias-free linears sharing ``x`` (zero fwd GEMMs, fused ``mm`` + ``addmm``
    ``dx`` and L2-hot back-to-back ``dW`` on live FSDP2 weights)."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        w3: torch.Tensor,
        saved_o1: torch.Tensor,
        saved_o2: torch.Tensor,
        saved_o3: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(x, w1, w2, w3)
        o1, o2, o3 = saved_o1.detach(), saved_o2.detach(), saved_o3.detach()
        if o1.is_cuda:
            stream = torch.cuda.current_stream(o1.device)
            o1.record_stream(stream)
            o2.record_stream(stream)
            o3.record_stream(stream)
        return o1.view_as(o1), o2.view_as(o2), o3.view_as(o3)

    @staticmethod
    @once_differentiable
    def backward(ctx, g1: torch.Tensor | None, g2: torch.Tensor | None, g3: torch.Tensor | None):
        x, w1, w2, w3 = ctx.saved_tensors
        needs_x, needs_w1, needs_w2, needs_w3 = ctx.needs_input_grad[:4]
        if x.numel() == 0:
            return (
                torch.empty_like(x) if needs_x else None,
                torch.zeros_like(w1) if needs_w1 else None,
                torch.zeros_like(w2) if needs_w2 else None,
                torch.zeros_like(w3) if needs_w3 else None,
                None,
                None,
                None,
            )
        with torch.amp.autocast(w1.device.type, enabled=False):
            g2ds: list[torch.Tensor | None] = []
            dx: torch.Tensor | None = None
            for grad, w in ((g1, w1), (g2, w2), (g3, w3)):
                if grad is None:
                    g2ds.append(None)
                    continue
                g2d = (grad.to(w.dtype) if grad.dtype != w.dtype else grad).reshape(-1, w.shape[0])
                if 0 in g2d.stride():
                    g2d = g2d.contiguous()
                g2ds.append(g2d)
                if needs_x:
                    if dx is None:
                        dx = torch.mm(g2d, w)
                    else:
                        torch.addmm(dx, g2d, w, out=dx)
            if dx is not None:
                dx = dx.view_as(x)
            x2d = x.reshape(-1, x.shape[-1]) if (needs_w1 or needs_w2 or needs_w3) else None
            if x2d is not None and 0 in x2d.stride():
                x2d = x2d.contiguous()
            dw1 = torch.mm(g2ds[0].t(), x2d) if (needs_w1 and g2ds[0] is not None) else None
            dw2 = torch.mm(g2ds[1].t(), x2d) if (needs_w2 and g2ds[1] is not None) else None
            dw3 = torch.mm(g2ds[2].t(), x2d) if (needs_w3 and g2ds[2] is not None) else None
        return dx, dw1, dw2, dw3, None, None, None


def is_plain_replay_linear(linear: nn.Module, x: torch.Tensor) -> bool:
    """True when ``linear`` is a hook-free, bias-free plain CUDA ``nn.Linear`` eligible for Pass-2 weight replay."""
    if (
        type(linear) is not nn.Linear
        or linear.bias is not None
        or type(x) is not torch.Tensor
        or "forward" in linear.__dict__
        or linear._forward_hooks
        or linear._forward_pre_hooks
        or linear._backward_hooks
        or linear._backward_pre_hooks
        or _NN_MODULE._global_forward_hooks
        or _NN_MODULE._global_forward_pre_hooks
        or _NN_MODULE._global_backward_hooks
        or _NN_MODULE._global_backward_pre_hooks
    ):
        return False
    w = linear.weight
    w_type = type(w)
    if (
        (w_type is not nn.Parameter and w_type is not torch.Tensor)
        or hasattr(w, "_local_tensor")
        or type(w.data) is not torch.Tensor
        or not w.is_cuda
        or not x.is_cuda
        or w.device != x.device
        or w.dtype != x.dtype
        or w.dtype not in _PLAIN_REPLAY_DTYPES
        or not w.is_contiguous()
        or is_cuda_stream_capturing()
    ):
        return False
    return not (torch.is_autocast_enabled("cuda") and w.dtype != torch.get_autocast_dtype("cuda"))


def is_plain_replay_biased_linear(linear: nn.Module, x: torch.Tensor) -> bool:
    """True when ``linear`` is a hook-free plain CUDA ``nn.Linear`` (with optional plain bias) eligible for Pass-2
    replay via :class:`ReplayBiasedLinear`."""
    if (
        type(linear) is not nn.Linear
        or type(x) is not torch.Tensor
        or "forward" in linear.__dict__
        or linear._forward_hooks
        or linear._forward_pre_hooks
        or linear._backward_hooks
        or linear._backward_pre_hooks
        or _NN_MODULE._global_forward_hooks
        or _NN_MODULE._global_forward_pre_hooks
        or _NN_MODULE._global_backward_hooks
        or _NN_MODULE._global_backward_pre_hooks
    ):
        return False
    w = linear.weight
    w_type = type(w)
    if (
        (w_type is not nn.Parameter and w_type is not torch.Tensor)
        or hasattr(w, "_local_tensor")
        or type(w.data) is not torch.Tensor
        or not w.is_cuda
        or not x.is_cuda
        or w.device != x.device
        or not w.is_contiguous()
        or w.dtype != x.dtype
        or w.dtype not in _PLAIN_REPLAY_DTYPES
        or is_cuda_stream_capturing()
    ):
        return False
    b = linear.bias
    if b is not None:
        b_type = type(b)
        if (
            (b_type is not nn.Parameter and b_type is not torch.Tensor)
            or hasattr(b, "_local_tensor")
            or type(b.data) is not torch.Tensor
            or not b.is_cuda
            or b.device != x.device
            or b.dtype not in _PLAIN_REPLAY_DTYPES
        ):
            return False
    return not (torch.is_autocast_enabled("cuda") and w.dtype != torch.get_autocast_dtype("cuda"))


class SkipFwdAdd(torch.autograd.Function):
    """Terminal residual add for reentrant checkpoint recompute: skips the discarded elementwise add while routing
    ``grad_output`` directly to both inputs in backward."""

    @staticmethod
    def forward(ctx, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch.empty_like(a)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        return (
            grad_output if ctx.needs_input_grad[0] else None,
            grad_output if ctx.needs_input_grad[1] else None,
        )


def is_non_chaining_hook(hook) -> bool:
    """True when ``hook`` is not known safe for tuple-chaining and recompute-terminal skipping."""
    owner = getattr(hook, "__self__", None)
    mod = getattr(owner, "__module__", None) or getattr(hook, "__module__", "")
    # FSDP2 hooks (torch + Halo's unit/lockstep wrappers) are tuple-safe, and transformers' output_capturing hook is
    # a no-op when output_hidden_states / output_attentions / output_router_logits are False (checked before chaining).
    return not (
        mod.startswith(("torch.distributed.", "halo.distributed.fsdp")) or mod == "transformers.utils.output_capturing"
    )


def _hooks_match(hook_map: dict, cached_pairs: tuple[tuple[int, int], ...]) -> bool:
    if len(hook_map) != len(cached_pairs):
        return False
    for k, vid in cached_pairs:
        val = hook_map.get(k)
        if val is None or id(val) != vid:
            return False
    return True


def has_only_chaining_safe_hooks(module: nn.Module) -> bool:
    """Memoized per-module check that no global hooks or non-FSDP/non-capturing module hooks are installed."""
    if (
        _NN_MODULE._global_forward_pre_hooks
        or _NN_MODULE._global_forward_hooks
        or _NN_MODULE._global_backward_pre_hooks
        or _NN_MODULE._global_backward_hooks
    ):
        return False
    fwd = module._forward_hooks
    fpre = module._forward_pre_hooks
    bwd = module._backward_hooks
    bpre = module._backward_pre_hooks
    if not (fwd or fpre or bwd or bpre):
        return True
    cached = module.__dict__.get(_SAFE_HOOKS_CACHE_ATTR)
    if cached is not None:
        c_fwd, c_fpre, c_bwd, c_bpre, safe = cached
        if (
            _hooks_match(fwd, c_fwd)
            and _hooks_match(fpre, c_fpre)
            and _hooks_match(bwd, c_bwd)
            and _hooks_match(bpre, c_bpre)
        ):
            return safe
    c_fwd = tuple((k, id(v)) for k, v in fwd.items()) if fwd else ()
    c_fpre = tuple((k, id(v)) for k, v in fpre.items()) if fpre else ()
    c_bwd = tuple((k, id(v)) for k, v in bwd.items()) if bwd else ()
    c_bpre = tuple((k, id(v)) for k, v in bpre.items()) if bpre else ()
    safe = all(not is_non_chaining_hook(hook) for hook_map in (fwd, fpre, bwd, bpre) for hook in hook_map.values())
    setattr(module, _SAFE_HOOKS_CACHE_ATTR, (c_fwd, c_fpre, c_bwd, c_bpre, safe))
    return safe


def is_recompute_skip_target(module: nn.Module) -> bool:
    """True when ``module`` is the active thread's targeted terminal linear for recompute forward skip."""
    return getattr(_skip_terminal_tls, "target_id", 0) == id(module)


def set_recompute_skip_target_id(target_id: int) -> int:
    """Set this thread's terminal recompute skip target id and return the previous id."""
    prev = getattr(_skip_terminal_tls, "target_id", 0)
    _skip_terminal_tls.target_id = target_id
    return prev


def _is_plain_skip_linear(proj: nn.Module, x: torch.Tensor) -> bool:
    return (
        type(proj) is nn.Linear
        and "forward" not in proj.__dict__
        and proj.bias is None
        and not (
            proj._forward_hooks
            or proj._forward_pre_hooks
            or proj._backward_hooks
            or proj._backward_pre_hooks
            or _NN_MODULE._global_forward_hooks
            or _NN_MODULE._global_forward_pre_hooks
            or _NN_MODULE._global_backward_hooks
            or _NN_MODULE._global_backward_pre_hooks
        )
        and type(x) is torch.Tensor
        and type(proj.weight) in (torch.Tensor, nn.Parameter)
        and not hasattr(proj.weight, "_local_tensor")
        and type(proj.weight.data) is torch.Tensor
        and x.device == proj.weight.device
        and x.dtype == proj.weight.dtype
        and not (torch.is_autocast_enabled(x.device.type) and x.dtype != torch.get_autocast_dtype(x.device.type))
        and (x.requires_grad or proj.weight.requires_grad)
    )


def linear_or_skip_recompute(proj: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Skip ``proj``'s discarded forward GEMM when targeted by an active reentrant recompute block."""
    if getattr(_skip_terminal_tls, "target_id", 0) == id(proj) and _is_plain_skip_linear(proj, x):
        return SkipFwdLinear.apply(x, proj.weight)
    return proj(x)


def linear_or_skip_non_reentrant(proj: nn.Module, x: torch.Tensor, *, skip_fwd: bool) -> torch.Tensor:
    """Same-arity terminal linear for non-reentrant checkpointing: computes ``F.linear`` in Pass 1 and skips it in
    Pass 2 when ``proj`` is a hook-free, bias-free plain ``nn.Linear``."""
    if torch.is_grad_enabled() and _is_plain_skip_linear(proj, x):
        return NonReentrantSkipFwdLinear.apply(x, proj.weight, skip_fwd)
    return proj(x)


def linear_or_replay_non_reentrant(
    proj: nn.Module, x: torch.Tensor, *, replay_out: torch.Tensor | None = None
) -> torch.Tensor:
    """Same-arity bias-free linear for non-reentrant checkpointing: computes ``F.linear`` in Pass 1 and replays
    ``replay_out`` in Pass 2 when ``proj`` is a hook-free, bias-free plain ``nn.Linear``."""
    if torch.is_grad_enabled() and _is_plain_skip_linear(proj, x):
        return NonReentrantReplayLinear.apply(x, proj.weight, replay_out)
    return proj(x)


def add_or_skip_recompute(residual: torch.Tensor, delta: torch.Tensor, *, skip_terminal: bool) -> torch.Tensor:
    """Skip ``residual + delta`` when ``skip_terminal`` marks a discarded reentrant recompute output."""
    if (
        skip_terminal
        and type(residual) is torch.Tensor
        and type(delta) is torch.Tensor
        and residual.shape == delta.shape
        and residual.dtype == delta.dtype
        and residual.device == delta.device
        and (residual.requires_grad or delta.requires_grad)
    ):
        return SkipFwdAdd.apply(residual, delta)
    return residual + delta


def is_rng_free_layer(layer: nn.Module) -> bool:
    """True when ``layer`` and its subtree have zero dropout, jitter noise, stochastic rounding, or unsafe hooks."""
    if nn.modules.module._global_forward_hooks or nn.modules.module._global_forward_pre_hooks:
        return False
    for attr_name in ("self_attn", "mixer"):
        sub = getattr(layer, attr_name, None)
        if getattr(sub, "attention_dropout", 0.0) != 0 or getattr(sub, "router_jitter_noise", 0.0) != 0:
            return False
    mlp = getattr(layer, "mlp", None)
    if getattr(mlp, "router_jitter_noise", 0.0) != 0:
        return False
    for mod in layer.modules():
        if isinstance(mod, nn.modules.dropout._DropoutNd) and mod.p > 0:
            return False
        if getattr(mod, "stochastic_rounding", False):
            return False
        for hook_map in (mod._forward_hooks, mod._forward_pre_hooks):
            for hook in hook_map.values():
                if is_non_chaining_hook(hook):
                    return False
    return True


def install_rng_free_ckpt(layer: nn.Module) -> None:
    """Idempotent. Wrap an RNG-free layer's default checkpoint callable with ``preserve_rng_state=False`` so reentrant
    GC skips per-layer CPU/CUDA RNG state save/restore without overriding explicit caller kwargs."""
    if torch.compiler.is_compiling() or not getattr(layer, "gradient_checkpointing", False):
        return
    ckpt = getattr(layer, "_gradient_checkpointing_func", None)
    if not callable(ckpt) or getattr(ckpt, NO_RNG_CKPT_ATTR, False):
        return
    inner = ckpt
    while hasattr(inner, "__wrapped__"):
        inner = inner.__wrapped__
    is_default_ckpt = inner is torch_checkpoint.checkpoint or (
        isinstance(inner, functools.partial)
        and inner.func is torch_checkpoint.checkpoint
        and "preserve_rng_state" not in inner.keywords
    )
    if not is_default_ckpt or not is_rng_free_layer(layer):
        return

    @functools.wraps(ckpt)
    def _ckpt_no_rng(*args, **kwargs):
        if (
            "preserve_rng_state" not in kwargs
            and not nn.modules.module._global_forward_hooks
            and not nn.modules.module._global_forward_pre_hooks
            and has_only_chaining_safe_hooks(layer)
        ):
            kwargs["preserve_rng_state"] = False
        return ckpt(*args, **kwargs)

    if hasattr(ckpt, "_ep_scoped"):
        _ckpt_no_rng._ep_scoped = ckpt._ep_scoped
    setattr(_ckpt_no_rng, NO_RNG_CKPT_ATTR, True)
    layer._gradient_checkpointing_func = _ckpt_no_rng
