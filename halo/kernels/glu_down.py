"""Fused ``down_proj(act(gate) * up)`` autograd functions for SiLU and tanh-GELU MLPs, dropping the ``act``
activation between forward and backward and skipping both GLU and ``down_proj`` on Pass-2 terminal recompute."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra.libdevice import tanh

from halo.kernels.fused_glu import GluCombine, fused_glu_enabled
from halo.kernels.triton_launch import launch_triton_kernel, try_direct_launch

_SILU = 0
_GELU_TANH = 1
_GELU_SQRT_2_OVER_PI = tl.constexpr(0.7978845608028654)
_GELU_TANH_COEFF = tl.constexpr(0.044715)
_GLU_DOWN_CHUNK_MIN_ROWS = 32768
_GLU_DOWN_CHUNK_ROWS = 16384
_SUPPORTED_COMBINES = frozenset({"silu", "gelu_tanh"})


def _as_rows(t: torch.Tensor) -> torch.Tensor:
    if t.stride(-1) != 1:
        t = t.contiguous()
    return t.reshape(math.prod(t.shape[:-1]), t.shape[-1])


def _glu_down_launch(n_rows: int, width: int) -> tuple[tuple[int, int], dict]:
    candidates = (1024, 512, 256)
    block_m = next((b for b in candidates if width % b == 0), None)
    if block_m is None:
        block_m = min(candidates, key=lambda b: (triton.cdiv(width, b) * b, -b))
    rows = min(8, 4096 // block_m)
    return (triton.cdiv(n_rows, rows), triton.cdiv(width, block_m)), {
        "BLOCK_M": block_m,
        "ROWS": rows,
        "EVEN_W": (width % block_m) == 0,
    }


@triton.jit
def _gelu_tanh_terms(gate):
    tanh_inner = tanh(_GELU_SQRT_2_OVER_PI * (gate + _GELU_TANH_COEFF * gate * gate * gate))
    return 0.5 * gate * (1.0 + tanh_inner), tanh_inner


@triton.jit(do_not_specialize=["n_rows"])
def _glu_down_fwd_kernel(
    gate_ptr,
    up_ptr,
    out_ptr,
    n_rows,
    width,
    stride_gate,
    stride_up,
    ACTIVATION: tl.constexpr,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
    EVEN_W: tl.constexpr = False,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    col_mask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        row_in = row < n_rows
        mask = row_in if EVEN_W else (col_mask & row_in)
        gate = tl.load(gate_ptr + row * stride_gate + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(
            tl.float32
        )
        up = tl.load(up_ptr + row * stride_up + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(
            tl.float32
        )
        if ACTIVATION == 0:
            out = gate * tl.sigmoid(gate) * up
        else:
            activated, _ = _gelu_tanh_terms(gate)
            out = activated * up
        tl.store(out_ptr + row * width + cols, out, mask=mask, eviction_policy="evict_first")


@triton.jit(do_not_specialize=["n_rows"])
def _glu_down_bwd_kernel(
    gate_ptr,
    up_ptr,
    dout_ptr,
    dgate_ptr,
    dup_ptr,
    act_ptr,
    n_rows,
    width,
    stride_gate,
    stride_up,
    stride_dgate,
    stride_dup,
    ACTIVATION: tl.constexpr,
    EMIT_ACT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
    EVEN_W: tl.constexpr = False,
):
    """Single-read GLU backward for SiLU / tanh-GELU, optionally emitting ``act`` alongside ``(dgate, dup)``."""
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    col_mask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        row_in = row < n_rows
        mask = row_in if EVEN_W else (col_mask & row_in)
        gate = tl.load(gate_ptr + row * stride_gate + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(
            tl.float32
        )
        up = tl.load(up_ptr + row * stride_up + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(
            tl.float32
        )
        dout = tl.load(dout_ptr + row * width + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(
            tl.float32
        )
        if ACTIVATION == 0:
            sigmoid = tl.sigmoid(gate)
            activated = gate * sigmoid
            dgate = dout * up * (sigmoid * (1.0 + gate * (1.0 - sigmoid)))
            dup = dout * activated
        else:
            activated, tanh_inner = _gelu_tanh_terms(gate)
            inner_grad = _GELU_SQRT_2_OVER_PI * (1.0 + 3.0 * _GELU_TANH_COEFF * (gate * gate))
            activation_grad = 0.5 * (1.0 + tanh_inner) + 0.5 * gate * (1.0 - tanh_inner * tanh_inner) * inner_grad
            dgate = dout * up * activation_grad
            dup = dout * activated
        tl.store(dgate_ptr + row * stride_dgate + cols, dgate, mask=mask, eviction_policy="evict_first")
        tl.store(dup_ptr + row * stride_dup + cols, dup, mask=mask, eviction_policy="evict_first")
        if EMIT_ACT:
            tl.store(act_ptr + row * width + cols, activated * up, mask=mask, eviction_policy="evict_first")


def _launch_glu_fwd(gate: torch.Tensor, up: torch.Tensor, activation: int) -> torch.Tensor:
    n_rows, width = gate.shape
    out = torch.empty((n_rows, width), device=gate.device, dtype=gate.dtype)
    if n_rows == 0 or width == 0:
        return out
    stride_gate, stride_up = gate.stride(0), up.stride(0)
    (gx, gy), tile = _glu_down_launch(n_rows, width)
    dev_idx = (
        -1
        if gate.device.type != "cuda"
        else (torch.cuda.current_device() if gate.device.index is None else gate.device.index)
    )
    align_or = ((gate.data_ptr() | up.data_ptr() | out.data_ptr()) & 15) | (
        (n_rows | width | stride_gate | stride_up) >> 31
    )
    key = (_glu_down_fwd_kernel, dev_idx, gate.dtype, up.dtype, width, stride_gate, stride_up, activation)
    args = (gate, up, out, n_rows, width, stride_gate, stride_up)
    if not try_direct_launch(_glu_down_fwd_kernel, gx, gy, 1, key, dev_idx, align_or, args):
        launch_triton_kernel(
            _glu_down_fwd_kernel, (gx, gy), key, dev_idx, align_or, args, {"ACTIVATION": activation, **tile}
        )
    return out


def _launch_glu_bwd(
    gate: torch.Tensor,
    up: torch.Tensor,
    grad_out: torch.Tensor,
    dgate: torch.Tensor,
    dup: torch.Tensor,
    act_out: torch.Tensor | None,
    activation: int,
) -> None:
    n_rows, width = gate.shape
    if n_rows == 0 or width == 0:
        return
    emit_act = act_out is not None
    act_buf = act_out if emit_act else dgate
    dout = grad_out.contiguous().view(n_rows, width)
    stride_gate, stride_up = gate.stride(0), up.stride(0)
    stride_dgate, stride_dup = dgate.stride(0), dup.stride(0)
    (gx, gy), tile = _glu_down_launch(n_rows, width)
    dev_idx = (
        -1
        if gate.device.type != "cuda"
        else (torch.cuda.current_device() if gate.device.index is None else gate.device.index)
    )
    align_or = (
        (gate.data_ptr() | up.data_ptr() | dout.data_ptr() | dgate.data_ptr() | dup.data_ptr() | act_buf.data_ptr())
        & 15
    ) | ((n_rows | width | stride_gate | stride_up | stride_dgate | stride_dup) >> 31)
    key = (
        _glu_down_bwd_kernel,
        dev_idx,
        gate.dtype,
        up.dtype,
        dout.dtype,
        dgate.dtype,
        dup.dtype,
        act_buf.dtype,
        width,
        stride_gate,
        stride_up,
        stride_dgate,
        stride_dup,
        activation,
        emit_act,
    )
    args = (gate, up, dout, dgate, dup, act_buf, n_rows, width, stride_gate, stride_up, stride_dgate, stride_dup)
    if not try_direct_launch(_glu_down_bwd_kernel, gx, gy, 1, key, dev_idx, align_or, args):
        launch_triton_kernel(
            _glu_down_bwd_kernel,
            (gx, gy),
            key,
            dev_idx,
            align_or,
            args,
            {"ACTIVATION": activation, "EMIT_ACT": emit_act, **tile},
        )


def _glu_down_backward_body(
    gate: torch.Tensor,
    up: torch.Tensor,
    w_down: torch.Tensor,
    grad_out: torch.Tensor,
    dgate: torch.Tensor | None,
    dup: torch.Tensor | None,
    activation: int,
    *,
    need_gu: bool,
    need_w: bool,
) -> torch.Tensor | None:
    n_rows, width = gate.shape
    out_dim = w_down.shape[0]
    if n_rows == 0 or width == 0:
        return torch.zeros_like(w_down) if need_w else None
    with torch.amp.autocast(w_down.device.type, enabled=False):
        w_mm = w_down if w_down.dtype == gate.dtype else w_down.to(gate.dtype)
        go_2d = (grad_out.to(gate.dtype) if grad_out.dtype != gate.dtype else grad_out).reshape(n_rows, out_dim)
        if 0 in go_2d.stride():
            go_2d = go_2d.contiguous()
        dw: torch.Tensor | None = None
        if n_rows >= _GLU_DOWN_CHUNK_MIN_ROWS:
            for start in range(0, n_rows, _GLU_DOWN_CHUNK_ROWS):
                end = min(start + _GLU_DOWN_CHUNK_ROWS, n_rows)
                go_c = go_2d[start:end]
                g_c = gate[start:end]
                u_c = up[start:end]
                if need_gu:
                    d_act = torch.mm(go_c, w_mm)
                    assert dgate is not None and dup is not None
                    if need_w:
                        act_c = torch.empty_like(d_act)
                        _launch_glu_bwd(g_c, u_c, d_act, dgate[start:end], dup[start:end], act_c, activation)
                        del d_act
                        if dw is None:
                            dw = torch.mm(go_c.t(), act_c)
                        else:
                            torch.addmm(dw, go_c.t(), act_c, out=dw)
                        del act_c
                    else:
                        _launch_glu_bwd(g_c, u_c, d_act, dgate[start:end], dup[start:end], None, activation)
                        del d_act
                elif need_w:
                    act_c = _launch_glu_fwd(g_c, u_c, activation)
                    if dw is None:
                        dw = torch.mm(go_c.t(), act_c)
                    else:
                        torch.addmm(dw, go_c.t(), act_c, out=dw)
                    del act_c
        elif need_gu:
            d_act = torch.mm(go_2d, w_mm)
            assert dgate is not None and dup is not None
            if need_w:
                act_buf = torch.empty_like(d_act)
                _launch_glu_bwd(gate, up, d_act, dgate, dup, act_buf, activation)
                del d_act
                dw = torch.mm(go_2d.t(), act_buf)
                del act_buf
            else:
                _launch_glu_bwd(gate, up, d_act, dgate, dup, None, activation)
                del d_act
        elif need_w:
            act_buf = _launch_glu_fwd(gate, up, activation)
            dw = torch.mm(go_2d.t(), act_buf)
            del act_buf
        if dw is not None and dw.dtype != w_down.dtype:
            dw = dw.to(w_down.dtype)
    return dw


class _FusedGluDownProj(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        gate: torch.Tensor,
        up: torch.Tensor,
        w_down: torch.Tensor,
        activation: int,
        skip_fwd: bool,
    ) -> torch.Tensor:
        shape = gate.shape
        gate2d, up2d = _as_rows(gate), _as_rows(up)
        ctx.save_for_backward(gate2d, up2d, w_down)
        ctx.activation = activation
        ctx.shape = shape
        out_dim = w_down.shape[0]
        if skip_fwd:
            return torch.empty((1,), device=gate.device, dtype=gate.dtype).expand(*shape[:-1], out_dim)
        if gate2d.numel() == 0:
            return torch.empty((*shape[:-1], out_dim), device=gate.device, dtype=gate.dtype)
        with torch.amp.autocast(w_down.device.type, enabled=False):
            act = _launch_glu_fwd(gate2d, up2d, activation)
            w_mm = w_down if w_down.dtype == act.dtype else w_down.to(act.dtype)
            out = torch.mm(act, w_mm.t())
            del act
        return out.view(*shape[:-1], out_dim)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        gate2d, up2d, w_down = ctx.saved_tensors
        need_g, need_u, need_w = ctx.needs_input_grad[0], ctx.needs_input_grad[1], ctx.needs_input_grad[2]
        need_gu = need_g or need_u
        if not (need_gu or need_w):
            return None, None, None, None, None
        dgate = torch.empty_like(gate2d, memory_format=torch.contiguous_format) if need_gu else None
        dup = torch.empty_like(up2d, memory_format=torch.contiguous_format) if need_gu else None
        dw = _glu_down_backward_body(
            gate2d, up2d, w_down, grad_out, dgate, dup, ctx.activation, need_gu=need_gu, need_w=need_w
        )
        return (
            dgate.view(ctx.shape) if (need_g and dgate is not None) else None,
            dup.view(ctx.shape) if (need_u and dup is not None) else None,
            dw,
            None,
            None,
        )


class _FusedPackedGluDownProj(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        gate_up: torch.Tensor,
        w_down: torch.Tensor,
        activation: int,
        skip_fwd: bool,
    ) -> torch.Tensor:
        shape = gate_up.shape
        rows2d = _as_rows(gate_up)
        width = shape[-1] // 2
        ctx.save_for_backward(rows2d, w_down)
        ctx.activation = activation
        ctx.shape = shape
        out_dim = w_down.shape[0]
        if skip_fwd:
            return torch.empty((1,), device=gate_up.device, dtype=gate_up.dtype).expand(*shape[:-1], out_dim)
        if rows2d.numel() == 0:
            return torch.empty((*shape[:-1], out_dim), device=gate_up.device, dtype=gate_up.dtype)
        with torch.amp.autocast(w_down.device.type, enabled=False):
            act = _launch_glu_fwd(rows2d[:, :width], rows2d[:, width:], activation)
            w_mm = w_down if w_down.dtype == act.dtype else w_down.to(act.dtype)
            out = torch.mm(act, w_mm.t())
            del act
        return out.view(*shape[:-1], out_dim)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        rows2d, w_down = ctx.saved_tensors
        need_gu, need_w = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        if not (need_gu or need_w):
            return None, None, None, None
        width = rows2d.shape[-1] // 2
        grad = torch.empty(rows2d.shape, device=rows2d.device, dtype=rows2d.dtype) if need_gu else None
        dw = _glu_down_backward_body(
            rows2d[:, :width],
            rows2d[:, width:],
            w_down,
            grad_out,
            grad[:, :width] if grad is not None else None,
            grad[:, width:] if grad is not None else None,
            ctx.activation,
            need_gu=need_gu,
            need_w=need_w,
        )
        return (grad.view(ctx.shape) if grad is not None else None, dw, None, None)


def supports_fused_glu_down_proj(combine: object) -> bool:
    """True when ``combine`` is a SiLU or tanh-GELU :class:`GluCombine` and fused GLU kernels are enabled."""
    return fused_glu_enabled() and isinstance(combine, GluCombine) and combine.name in _SUPPORTED_COMBINES


def fused_glu_down_proj(
    gate: torch.Tensor, up: torch.Tensor, w_down: torch.Tensor, combine: GluCombine, *, skip_fwd: bool = False
) -> torch.Tensor:
    """``F.linear(act(gate) * up, w_down)`` dropping ``act`` between forward and backward."""
    act_id = _SILU if combine.name == "silu" else _GELU_TANH
    return _FusedGluDownProj.apply(gate, up, w_down, act_id, skip_fwd)


def fused_packed_glu_down_proj(
    gate_up: torch.Tensor, w_down: torch.Tensor, combine: GluCombine, *, skip_fwd: bool = False
) -> torch.Tensor:
    """Packed ``[gate | up]`` ``F.linear(act(gate) * up, w_down)`` dropping ``act`` between forward and backward."""
    act_id = _SILU if combine.name == "silu" else _GELU_TANH
    return _FusedPackedGluDownProj.apply(gate_up, w_down, act_id, skip_fwd)
