"""Fused Triton gating kernels for Inkling 2: ``Inkling2SoftcappedSwiGLU`` (supporting strided ``gate_up.chunk(2)``
inputs with zero copy) and ``Inkling2GatedOutputProjection`` sigmoid gate multiplication, each computing in fp32
and saving only the input-dtype tensors for backward."""

from __future__ import annotations

import contextlib
import math
import threading
from collections.abc import Callable
from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra.libdevice import tanh as _exact_tanh

from halo.kernels.fused_glu import GluCombine, fused_glu_enabled
from halo.kernels.triton_launch import launch_triton_kernel, try_direct_launch

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_SIGMOID_BLOCK = 2048


@triton.jit
def _fast_tanh(x):
    return tl.inline_asm_elementwise(
        "tanh.approx.f32 $0, $1;", "=f,f", [x.to(tl.float32)], dtype=tl.float32, is_pure=True, pack=1
    )


def _glu_launch(n_rows: int, cols: int) -> tuple[int, int, int, int, int, bool]:
    """Keyed on width alone so load-time warmup compiles the binary full dispatches run. ``TILE_R=4, BLOCK_M=256`` at
    ``num_warps=4`` assigns one warp per 256-col row (8 bf16 elements/thread = 128-bit coalesced loads/stores),
    ``ROWS=4`` (16 rows/CTA) halves CTA count, and ``256`` divides Inkling 2's 2304 width evenly (``EVEN_W=True``)."""
    block_m, tile_r, rows = 256, 4, 4
    return (
        triton.cdiv(n_rows, tile_r * rows),
        triton.cdiv(cols, block_m),
        block_m,
        tile_r,
        rows,
        (cols % block_m) == 0,
    )


def _flatten_row_strided(x: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Return a 2D ``[n_rows, cols]`` view when leading dims are contiguous with a constant row stride, else copy."""
    cols = x.shape[-1]
    if x.ndim == 2 and x.stride(1) == 1:
        return x, x.stride(0)
    if x.ndim >= 2 and x.stride(-1) == 1:
        row_stride = x.stride(-2)
        expected = row_stride
        mergeable = True
        for dim in range(x.ndim - 2, 0, -1):
            expected *= x.shape[dim]
            if x.shape[dim - 1] > 1 and x.stride(dim - 1) != expected:
                mergeable = False
                break
        if mergeable:
            view = x.view(math.prod(x.shape[:-1]), cols)
            return view, view.stride(0)
    c = x.contiguous().view(math.prod(x.shape[:-1]), cols)
    return c, c.stride(0)


@triton.jit(do_not_specialize=["n_rows"])
def _softcapped_swiglu_fwd_kernel(
    g_ptr,
    u_ptr,
    o_ptr,
    n_rows,
    cols,
    stride_g,
    stride_u,
    stride_o,
    gate_softcap,
    up_softcap,
    inv_gate_softcap,
    inv_up_softcap,
    BLOCK_M: tl.constexpr,
    TILE_R: tl.constexpr,
    ROWS: tl.constexpr,
    EVEN_W: tl.constexpr,
    USE_FAST_TANH: tl.constexpr,
    SAME_IN_STRIDE: tl.constexpr = False,
):
    row0 = tl.program_id(0).to(tl.int64) * (TILE_R * ROWS)
    col = tl.program_id(1).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    r_offs = tl.arange(0, TILE_R)
    cap_prod = gate_softcap * up_softcap
    if EVEN_W and row0 + TILE_R * ROWS <= n_rows:
        # Runtime range(ROWS) loop keeps 1 tile live (~64 VGPRs, 0 spills); stepping 1D [TILE_R] int64 row offsets
        # avoids per-step IMAD.WIDE and 2D pointer registers while staying int64-safe above 2^31 elements.
        base_rows = row0 + r_offs
        g_row = base_rows * stride_g
        o_row = base_rows * stride_o
        step_g = tl.full([], TILE_R, tl.int64) * stride_g
        step_o = tl.full([], TILE_R, tl.int64) * stride_o
        if not SAME_IN_STRIDE:
            u_row = base_rows * stride_u
            step_u = tl.full([], TILE_R, tl.int64) * stride_u
        for _ in range(ROWS):
            g_off = g_row[:, None] + col[None, :]
            g = tl.load(g_ptr + g_off, eviction_policy="evict_first").to(tl.float32)
            u_off = g_off if SAME_IN_STRIDE else (u_row[:, None] + col[None, :])
            u = tl.load(u_ptr + u_off, eviction_policy="evict_first").to(tl.float32)
            tg = _fast_tanh(g * inv_gate_softcap) if USE_FAST_TANH else _exact_tanh(g * inv_gate_softcap)
            tu = _fast_tanh(u * inv_up_softcap) if USE_FAST_TANH else _exact_tanh(u * inv_up_softcap)
            out = (tg * cap_prod) * tl.sigmoid(g) * tu
            tl.store(o_ptr + (o_row[:, None] + col[None, :]), out.to(o_ptr.dtype.element_ty))
            g_row += step_g
            o_row += step_o
            if not SAME_IN_STRIDE:
                u_row += step_u
        return
    col_mask = col < cols
    for step in range(ROWS):
        rows = row0 + step * TILE_R + r_offs
        row_mask = rows < n_rows
        mask = row_mask[:, None] if EVEN_W else (row_mask[:, None] & col_mask[None, :])
        g_off = rows[:, None] * stride_g + col[None, :]
        g = tl.load(g_ptr + g_off, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        u_off = g_off if SAME_IN_STRIDE else (rows[:, None] * stride_u + col[None, :])
        u = tl.load(u_ptr + u_off, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        tg = _fast_tanh(g * inv_gate_softcap) if USE_FAST_TANH else _exact_tanh(g * inv_gate_softcap)
        tu = _fast_tanh(u * inv_up_softcap) if USE_FAST_TANH else _exact_tanh(u * inv_up_softcap)
        out = (tg * cap_prod) * tl.sigmoid(g) * tu
        tl.store(
            o_ptr + rows[:, None] * stride_o + col[None, :],
            out.to(o_ptr.dtype.element_ty),
            mask=mask,
        )


@triton.jit(do_not_specialize=["n_rows"])
def _softcapped_swiglu_bwd_kernel(
    g_ptr,
    u_ptr,
    dy_ptr,
    dg_ptr,
    du_ptr,
    n_rows,
    cols,
    stride_g,
    stride_u,
    stride_dy,
    stride_dg,
    stride_du,
    gate_softcap,
    up_softcap,
    inv_gate_softcap,
    inv_up_softcap,
    WRITE_G: tl.constexpr,
    WRITE_U: tl.constexpr,
    BLOCK_M: tl.constexpr,
    TILE_R: tl.constexpr,
    ROWS: tl.constexpr,
    EVEN_W: tl.constexpr,
    USE_FAST_TANH: tl.constexpr,
    SAME_GU_STRIDE: tl.constexpr = False,
):
    row0 = tl.program_id(0).to(tl.int64) * (TILE_R * ROWS)
    col = tl.program_id(1).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    r_offs = tl.arange(0, TILE_R)
    if EVEN_W and row0 + TILE_R * ROWS <= n_rows:
        base_rows = row0 + r_offs
        gu_row = base_rows * stride_g
        dy_row = base_rows * stride_dy
        step_gu = tl.full([], TILE_R, tl.int64) * stride_g
        step_dy = tl.full([], TILE_R, tl.int64) * stride_dy
        if not SAME_GU_STRIDE:
            u_row = base_rows * stride_u
            dg_row = base_rows * stride_dg
            du_row = base_rows * stride_du
            step_u = tl.full([], TILE_R, tl.int64) * stride_u
            step_dg = tl.full([], TILE_R, tl.int64) * stride_dg
            step_du = tl.full([], TILE_R, tl.int64) * stride_du
        for _ in range(ROWS):
            gu_off = gu_row[:, None] + col[None, :]
            g = tl.load(g_ptr + gu_off, eviction_policy="evict_first").to(tl.float32)
            u_off = gu_off if SAME_GU_STRIDE else (u_row[:, None] + col[None, :])
            u = tl.load(u_ptr + u_off, eviction_policy="evict_first").to(tl.float32)
            dy = tl.load(dy_ptr + (dy_row[:, None] + col[None, :]), eviction_policy="evict_first").to(tl.float32)
            tg = _fast_tanh(g * inv_gate_softcap) if USE_FAST_TANH else _exact_tanh(g * inv_gate_softcap)
            sg = tl.sigmoid(g)
            tu = _fast_tanh(u * inv_up_softcap) if USE_FAST_TANH else _exact_tanh(u * inv_up_softcap)
            dy_sg = dy * sg
            g_capped = tg * gate_softcap
            if WRITE_G:
                u_capped = tu * up_softcap
                dg = (dy_sg * u_capped) * ((1.0 - tg * tg) + g_capped * (1.0 - sg))
                dg_off = gu_off if SAME_GU_STRIDE else (dg_row[:, None] + col[None, :])
                tl.store(dg_ptr + dg_off, dg.to(dg_ptr.dtype.element_ty))
            if WRITE_U:
                du = (dy_sg * g_capped) * (1.0 - tu * tu)
                du_off = gu_off if SAME_GU_STRIDE else (du_row[:, None] + col[None, :])
                tl.store(du_ptr + du_off, du.to(du_ptr.dtype.element_ty))
            gu_row += step_gu
            dy_row += step_dy
            if not SAME_GU_STRIDE:
                u_row += step_u
                dg_row += step_dg
                du_row += step_du
        return
    col_mask = col < cols
    for step in range(ROWS):
        rows = row0 + step * TILE_R + r_offs
        row_mask = rows < n_rows
        mask = row_mask[:, None] if EVEN_W else (row_mask[:, None] & col_mask[None, :])
        gu_off = rows[:, None] * stride_g + col[None, :]
        g = tl.load(g_ptr + gu_off, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        u_off = gu_off if SAME_GU_STRIDE else (rows[:, None] * stride_u + col[None, :])
        u = tl.load(u_ptr + u_off, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        dy = tl.load(
            dy_ptr + rows[:, None] * stride_dy + col[None, :],
            mask=mask,
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        tg = _fast_tanh(g * inv_gate_softcap) if USE_FAST_TANH else _exact_tanh(g * inv_gate_softcap)
        sg = tl.sigmoid(g)
        tu = _fast_tanh(u * inv_up_softcap) if USE_FAST_TANH else _exact_tanh(u * inv_up_softcap)
        dy_sg = dy * sg
        g_capped = tg * gate_softcap
        if WRITE_G:
            u_capped = tu * up_softcap
            dg = (dy_sg * u_capped) * ((1.0 - tg * tg) + g_capped * (1.0 - sg))
            dg_off = gu_off if SAME_GU_STRIDE else (rows[:, None] * stride_dg + col[None, :])
            tl.store(dg_ptr + dg_off, dg.to(dg_ptr.dtype.element_ty), mask=mask)
        if WRITE_U:
            du = (dy_sg * g_capped) * (1.0 - tu * tu)
            du_off = gu_off if SAME_GU_STRIDE else (rows[:, None] * stride_du + col[None, :])
            tl.store(du_ptr + du_off, du.to(du_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_elem"])
def _sigmoid_gate_mul_fwd_kernel(a_ptr, g_ptr, o_ptr, n_elem, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elem
    a = tl.load(a_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    g = tl.load(g_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    out = a * tl.sigmoid(g)
    tl.store(o_ptr + offs, out.to(o_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_elem"])
def _sigmoid_gate_mul_bwd_kernel(
    a_ptr,
    g_ptr,
    dy_ptr,
    da_ptr,
    dg_ptr,
    n_elem,
    WRITE_A: tl.constexpr,
    WRITE_G: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elem
    g = tl.load(g_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    dy = tl.load(dy_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    s = tl.sigmoid(g)
    dy_s = dy * s
    if WRITE_A:
        tl.store(da_ptr + offs, dy_s.to(da_ptr.dtype.element_ty), mask=mask)
    if WRITE_G:
        a = tl.load(a_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        tl.store(
            dg_ptr + offs,
            (dy_s * a * (1.0 - s)).to(dg_ptr.dtype.element_ty),
            mask=mask,
        )


def _launch_softcapped_swiglu_fwd(
    g2d: torch.Tensor,
    u2d: torch.Tensor,
    stride_g: int,
    stride_u: int,
    gate_softcap: float,
    up_softcap: float,
) -> torch.Tensor:
    n_rows, cols = g2d.shape
    out = torch.empty((n_rows, cols), dtype=g2d.dtype, device=g2d.device)
    if n_rows > 0 and cols > 0:
        gx, gy, block_m, tile_r, rows, even_w = _glu_launch(n_rows, cols)
        out_stride = out.stride(0)
        dev_idx = g2d.device.index if g2d.device.type == "cuda" else -1
        use_fast_tanh = g2d.dtype != torch.float32
        same_in_stride = stride_g == stride_u
        align_or = (
            (g2d.data_ptr() | u2d.data_ptr() | out.data_ptr() | cols | stride_g | stride_u | out_stride) & 15
        ) | ((n_rows | cols | stride_g | stride_u | out_stride) >> 31)
        key = (
            _softcapped_swiglu_fwd_kernel,
            dev_idx,
            g2d.dtype,
            u2d.dtype,
            out.dtype,
            block_m,
            tile_r,
            rows,
            even_w,
            use_fast_tanh,
            same_in_stride,
        )
        args = (
            g2d,
            u2d,
            out,
            n_rows,
            cols,
            stride_g,
            stride_u,
            out_stride,
            gate_softcap,
            up_softcap,
            1.0 / gate_softcap,
            1.0 / up_softcap,
        )
        if not try_direct_launch(_softcapped_swiglu_fwd_kernel, gx, gy, 1, key, dev_idx, align_or, args):
            launch_triton_kernel(
                _softcapped_swiglu_fwd_kernel,
                (gx, gy),
                key,
                dev_idx,
                align_or,
                args,
                {
                    "BLOCK_M": block_m,
                    "TILE_R": tile_r,
                    "ROWS": rows,
                    "EVEN_W": even_w,
                    "USE_FAST_TANH": use_fast_tanh,
                    "SAME_IN_STRIDE": same_in_stride,
                    "num_warps": 4,
                },
            )
    return out


def _launch_softcapped_swiglu_bwd(
    g2d: torch.Tensor,
    u2d: torch.Tensor,
    dy2d: torch.Tensor,
    dg_arg: torch.Tensor,
    du_arg: torch.Tensor,
    stride_g: int,
    stride_u: int,
    stride_dy: int,
    stride_dg: int,
    stride_du: int,
    gate_softcap: float,
    up_softcap: float,
    *,
    write_g: bool,
    write_u: bool,
) -> None:
    n_rows, cols = g2d.shape
    if n_rows > 0 and cols > 0:
        gx, gy, block_m, tile_r, rows, even_w = _glu_launch(n_rows, cols)
        dev_idx = g2d.device.index if g2d.device.type == "cuda" else -1
        use_fast_tanh = g2d.dtype != torch.float32
        same_gu_stride = stride_g == stride_u and stride_g == stride_dg and stride_g == stride_du
        align_or = (
            (
                g2d.data_ptr()
                | u2d.data_ptr()
                | dy2d.data_ptr()
                | dg_arg.data_ptr()
                | du_arg.data_ptr()
                | cols
                | stride_g
                | stride_u
                | stride_dy
                | stride_dg
                | stride_du
            )
            & 15
        ) | ((n_rows | cols | stride_g | stride_u | stride_dy | stride_dg | stride_du) >> 31)
        key = (
            _softcapped_swiglu_bwd_kernel,
            dev_idx,
            g2d.dtype,
            u2d.dtype,
            dy2d.dtype,
            dg_arg.dtype,
            du_arg.dtype,
            write_g,
            write_u,
            block_m,
            tile_r,
            rows,
            even_w,
            use_fast_tanh,
            same_gu_stride,
        )
        args = (
            g2d,
            u2d,
            dy2d,
            dg_arg,
            du_arg,
            n_rows,
            cols,
            stride_g,
            stride_u,
            stride_dy,
            stride_dg,
            stride_du,
            gate_softcap,
            up_softcap,
            1.0 / gate_softcap,
            1.0 / up_softcap,
        )
        if not try_direct_launch(_softcapped_swiglu_bwd_kernel, gx, gy, 1, key, dev_idx, align_or, args):
            launch_triton_kernel(
                _softcapped_swiglu_bwd_kernel,
                (gx, gy),
                key,
                dev_idx,
                align_or,
                args,
                {
                    "WRITE_G": write_g,
                    "WRITE_U": write_u,
                    "BLOCK_M": block_m,
                    "TILE_R": tile_r,
                    "ROWS": rows,
                    "EVEN_W": even_w,
                    "USE_FAST_TANH": use_fast_tanh,
                    "SAME_GU_STRIDE": same_gu_stride,
                    "num_warps": 4,
                },
            )


def _launch_sigmoid_gate_mul_fwd(
    attn_output: torch.Tensor, gate_logits: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    a = attn_output.contiguous()
    g = gate_logits.contiguous()
    out = torch.empty_like(a)
    n_elem = a.numel()
    if n_elem > 0:
        grid_x = triton.cdiv(n_elem, _SIGMOID_BLOCK)
        dev_idx = (a.device.index or 0) if a.is_cuda else -1
        align_or = ((a.data_ptr() | g.data_ptr() | out.data_ptr()) & 15) | (n_elem >> 31)
        key = (_sigmoid_gate_mul_fwd_kernel, dev_idx, a.dtype, g.dtype, _SIGMOID_BLOCK)
        args = (a, g, out, n_elem)
        if not try_direct_launch(_sigmoid_gate_mul_fwd_kernel, grid_x, 1, 1, key, dev_idx, align_or, args):
            launch_triton_kernel(
                _sigmoid_gate_mul_fwd_kernel,
                (grid_x,),
                key,
                dev_idx,
                align_or,
                args,
                {"BLOCK": _SIGMOID_BLOCK, "num_warps": 8},
            )
    return out, a, g


class _FusedSoftcappedSwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor, gate_softcap: float, up_softcap: float) -> torch.Tensor:
        orig_shape = gate.shape
        g2d, stride_g = _flatten_row_strided(gate)
        u2d, stride_u = _flatten_row_strided(up)
        out = _launch_softcapped_swiglu_fwd(g2d, u2d, stride_g, stride_u, gate_softcap, up_softcap)
        ctx.save_for_backward(g2d, u2d)
        ctx.orig_shape = orig_shape
        ctx.gate_softcap = gate_softcap
        ctx.up_softcap = up_softcap
        return out.view(orig_shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        g2d, u2d = ctx.saved_tensors
        need_g, need_u = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        if not (need_g or need_u):
            return None, None, None, None
        n_rows, cols = g2d.shape
        dy2d, stride_dy = _flatten_row_strided(grad_output)
        dg = torch.empty((n_rows, cols), dtype=g2d.dtype, device=g2d.device) if need_g else None
        du = torch.empty((n_rows, cols), dtype=u2d.dtype, device=u2d.device) if need_u else None
        _launch_softcapped_swiglu_bwd(
            g2d,
            u2d,
            dy2d,
            dg if dg is not None else dy2d,
            du if du is not None else dy2d,
            g2d.stride(0),
            u2d.stride(0),
            stride_dy,
            dg.stride(0) if dg is not None else stride_dy,
            du.stride(0) if du is not None else stride_dy,
            ctx.gate_softcap,
            ctx.up_softcap,
            write_g=need_g,
            write_u=need_u,
        )
        return (
            None if dg is None else dg.view(ctx.orig_shape),
            None if du is None else du.view(ctx.orig_shape),
            None,
            None,
        )


_skip_packed_fwd_tls = threading.local()


@contextlib.contextmanager
def scoped_skip_softcapped_swiglu_fwd(predicate: Callable[[torch.Tensor], bool]):
    """One-shot Pass-2 scope skipping dead :class:`_FusedPackedSoftcappedSwiGLU` forward work when the downstream
    frozen-bank ``down_proj`` will replay its Pass-1 output and never read the activation tensor."""
    prev = getattr(_skip_packed_fwd_tls, "box", None)
    _skip_packed_fwd_tls.box = [predicate]
    try:
        yield
    finally:
        _skip_packed_fwd_tls.box = prev


class _SkipFwdPackedSoftcappedSwiGLU(torch.autograd.Function):
    """Zero-alloc Pass-2 skip for :class:`_FusedPackedSoftcappedSwiGLU` when the returned activation is unread by a
    downstream replayed frozen-bank ``down_proj`` (exact same ``ctx.save_for_backward`` and backward kernel)."""

    @staticmethod
    def forward(ctx, gate_up: torch.Tensor, gate_softcap: float, up_softcap: float) -> torch.Tensor:
        orig_shape = gate_up.shape
        cols = orig_shape[-1] // 2
        gu2d, _ = _flatten_row_strided(gate_up)
        ctx.save_for_backward(gu2d)
        ctx.orig_shape = orig_shape
        ctx.gate_softcap = gate_softcap
        ctx.up_softcap = up_softcap
        return torch.zeros((1,), dtype=gate_up.dtype, device=gate_up.device).expand(*orig_shape[:-1], cols)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        return _FusedPackedSoftcappedSwiGLU.backward(ctx, grad_output)


class _FusedPackedSoftcappedSwiGLU(torch.autograd.Function):
    """Packed ``[*, 2*cols]`` variant writing backward gradients directly into one contiguous ``[*, 2*cols]`` buffer
    so ``chunk(2)``'s ``SplitBackward`` never allocates a duplicate ``torch.cat`` buffer."""

    @staticmethod
    def forward(ctx, gate_up: torch.Tensor, gate_softcap: float, up_softcap: float) -> torch.Tensor:
        orig_shape = gate_up.shape
        cols = orig_shape[-1] // 2
        gu2d, stride_gu = _flatten_row_strided(gate_up)
        g2d, u2d = gu2d[:, :cols], gu2d[:, cols:]
        out = _launch_softcapped_swiglu_fwd(g2d, u2d, stride_gu, stride_gu, gate_softcap, up_softcap)
        ctx.save_for_backward(gu2d)
        ctx.orig_shape = orig_shape
        ctx.gate_softcap = gate_softcap
        ctx.up_softcap = up_softcap
        return out.view(*orig_shape[:-1], cols)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None, None
        (gu2d,) = ctx.saved_tensors
        n_rows, two_cols = gu2d.shape
        cols = two_cols // 2
        g2d, u2d = gu2d[:, :cols], gu2d[:, cols:]
        dy2d, stride_dy = _flatten_row_strided(grad_output)
        dgu = torch.empty((n_rows, two_cols), dtype=gu2d.dtype, device=gu2d.device)
        _launch_softcapped_swiglu_bwd(
            g2d,
            u2d,
            dy2d,
            dgu[:, :cols],
            dgu[:, cols:],
            gu2d.stride(0),
            gu2d.stride(0),
            stride_dy,
            dgu.stride(0),
            dgu.stride(0),
            ctx.gate_softcap,
            ctx.up_softcap,
            write_g=True,
            write_u=True,
        )
        return dgu.view(ctx.orig_shape), None, None


class _FusedSigmoidGateMul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, attn_output: torch.Tensor, gate_logits: torch.Tensor) -> torch.Tensor:
        out, a, g = _launch_sigmoid_gate_mul_fwd(attn_output, gate_logits)
        ctx.save_for_backward(a, g)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        a, g = ctx.saved_tensors
        need_a, need_g = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        if not (need_a or need_g):
            return None, None
        dy = grad_output.contiguous()
        da = torch.empty_like(a) if need_a else None
        dg = torch.empty_like(g) if need_g else None
        n_elem = a.numel()
        if n_elem > 0:
            grid_x = triton.cdiv(n_elem, _SIGMOID_BLOCK)
            dev_idx = (a.device.index or 0) if a.is_cuda else -1
            da_arg = da if da is not None else dy
            dg_arg = dg if dg is not None else dy
            align_or = ((a.data_ptr() | g.data_ptr() | dy.data_ptr() | da_arg.data_ptr() | dg_arg.data_ptr()) & 15) | (
                n_elem >> 31
            )
            key = (
                _sigmoid_gate_mul_bwd_kernel,
                dev_idx,
                a.dtype,
                g.dtype,
                dy.dtype,
                da_arg.dtype,
                dg_arg.dtype,
                need_a,
                need_g,
                _SIGMOID_BLOCK,
            )
            args = (a, g, dy, da_arg, dg_arg, n_elem)
            if not try_direct_launch(_sigmoid_gate_mul_bwd_kernel, grid_x, 1, 1, key, dev_idx, align_or, args):
                launch_triton_kernel(
                    _sigmoid_gate_mul_bwd_kernel,
                    (grid_x,),
                    key,
                    dev_idx,
                    align_or,
                    args,
                    {"WRITE_A": need_a, "WRITE_G": need_g, "BLOCK": _SIGMOID_BLOCK, "num_warps": 8},
                )
        return da, dg


def supports_fused_softcapped_swiglu(gate: torch.Tensor, up: torch.Tensor) -> bool:
    """Whether :func:`fused_softcapped_swiglu` takes ``(gate, up)``."""
    return (
        fused_glu_enabled()
        and gate.device.type == "cuda"
        and up.device == gate.device
        and gate.dtype in _SUPPORTED_DTYPES
        and up.dtype == gate.dtype
        and gate.shape == up.shape
        and gate.ndim >= 2
        and gate.shape[-1] > 0
    )


def fused_softcapped_swiglu(
    gate: torch.Tensor, up: torch.Tensor, gate_softcap: float, up_softcap: float
) -> torch.Tensor:
    """``(gate_softcap * tanh(gate / gate_softcap)) * sigmoid(gate) * (up_softcap * tanh(up / up_softcap))`` in fp32,
    returned in ``gate.dtype``."""
    gs, us = float(gate_softcap), float(up_softcap)
    if not torch.is_grad_enabled() or not (gate.requires_grad or up.requires_grad):
        orig_shape = gate.shape
        g2d, stride_g = _flatten_row_strided(gate)
        u2d, stride_u = _flatten_row_strided(up)
        return _launch_softcapped_swiglu_fwd(g2d, u2d, stride_g, stride_u, gs, us).view(orig_shape)
    return _FusedSoftcappedSwiGLU.apply(gate, up, gs, us)


def fused_packed_softcapped_swiglu(gate_up: torch.Tensor, gate_softcap: float, up_softcap: float) -> torch.Tensor:
    """Packed ``[*, 2*M]`` softcapped SwiGLU with single-buffer backward gradient output."""
    gs, us = float(gate_softcap), float(up_softcap)
    if not torch.is_grad_enabled() or not gate_up.requires_grad:
        orig_shape = gate_up.shape
        cols = orig_shape[-1] // 2
        gu2d, stride_gu = _flatten_row_strided(gate_up)
        return _launch_softcapped_swiglu_fwd(gu2d[:, :cols], gu2d[:, cols:], stride_gu, stride_gu, gs, us).view(
            *orig_shape[:-1], cols
        )
    return _FusedPackedSoftcappedSwiGLU.apply(gate_up, gs, us)


def softcapped_swiglu_eager(
    gate: torch.Tensor, up: torch.Tensor, gate_softcap: float, up_softcap: float
) -> torch.Tensor:
    """Reference fp32 (or fp64 when inputs are fp64) softcapped SwiGLU cast back to ``gate.dtype``."""
    input_dtype = gate.dtype
    compute_dtype = torch.float64 if input_dtype == torch.float64 else torch.float32
    g, u = gate.to(compute_dtype), up.to(compute_dtype)
    return (
        torch.tanh(g / gate_softcap) * gate_softcap * torch.sigmoid(g) * (torch.tanh(u / up_softcap) * up_softcap)
    ).to(input_dtype)


@dataclass(frozen=True)
class SoftcappedSwiGLUCombine(GluCombine):
    """``GluCombine`` specialization for Inkling 2's softcapped SwiGLU so EP's ``_glu_combine_packed`` reads packed
    ``[gate | up]`` in place and emits a single-buffer backward gradient without ``chunk(2)`` copies."""

    gate_softcap: float = 0.0
    up_softcap: float = 0.0

    def __post_init__(self) -> None:
        if self.gate_softcap <= 0.0 or self.up_softcap <= 0.0:
            raise ValueError(
                f"SoftcappedSwiGLUCombine requires positive gate_softcap and up_softcap, got "
                f"({self.gate_softcap}, {self.up_softcap})"
            )

    @property
    def name(self) -> str:
        return "softcapped_swiglu"

    def _eager(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        return softcapped_swiglu_eager(gate, up, self.gate_softcap, self.up_softcap)

    def __call__(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        if supports_fused_softcapped_swiglu(gate, up):
            return fused_softcapped_swiglu(gate, up, self.gate_softcap, self.up_softcap)
        return self._eager(gate, up)

    def packed(self, gate_up: torch.Tensor) -> torch.Tensor:
        if (
            fused_glu_enabled()
            and gate_up.device.type == "cuda"
            and gate_up.dtype in _SUPPORTED_DTYPES
            and gate_up.ndim >= 2
            and gate_up.shape[-1] > 0
            and gate_up.shape[-1] % 2 == 0
        ):
            skip_box = getattr(_skip_packed_fwd_tls, "box", None)
            if skip_box is not None and skip_box[0] is not None:
                pred = skip_box[0]
                skip_box[0] = None
                if (
                    torch.is_grad_enabled()
                    and gate_up.requires_grad
                    and not torch.is_anomaly_enabled()
                    and pred(gate_up)
                ):
                    return _SkipFwdPackedSoftcappedSwiGLU.apply(gate_up, self.gate_softcap, self.up_softcap)
            return fused_packed_softcapped_swiglu(gate_up, self.gate_softcap, self.up_softcap)
        gate, up = gate_up.chunk(2, dim=-1)
        return self(gate, up)


def supports_fused_sigmoid_gate_mul(attn_output: torch.Tensor, gate_logits: torch.Tensor) -> bool:
    """Whether :func:`fused_sigmoid_gate_mul` takes ``(attn_output, gate_logits)``."""
    return (
        attn_output.device.type == "cuda"
        and gate_logits.device == attn_output.device
        and attn_output.dtype in _SUPPORTED_DTYPES
        and gate_logits.dtype in _SUPPORTED_DTYPES
        and attn_output.shape == gate_logits.shape
    )


def fused_sigmoid_gate_mul(attn_output: torch.Tensor, gate_logits: torch.Tensor) -> torch.Tensor:
    """``(attn_output.float() * sigmoid(gate_logits.float())).to(attn_output.dtype)`` in one fused pass."""
    if not torch.is_grad_enabled() or not (attn_output.requires_grad or gate_logits.requires_grad):
        return _launch_sigmoid_gate_mul_fwd(attn_output, gate_logits)[0]
    return _FusedSigmoidGateMul.apply(attn_output, gate_logits)


def warm_sigmoid_gate_mul_kernel(device: torch.device, dtype: torch.dtype) -> None:
    """Precompile only the fused sigmoid-gate-mul kernel (fwd + bwd) without compiling Inkling 2's softcapped SwiGLU."""
    if device.type != "cuda" or dtype not in _SUPPORTED_DTYPES:
        return
    with torch.enable_grad():
        a = torch.zeros((2, 16), device=device, dtype=dtype, requires_grad=True)
        gl = torch.zeros((2, 16), device=device, dtype=dtype, requires_grad=True)
        torch.autograd.grad(fused_sigmoid_gate_mul(a, gl).sum(), (a, gl))


def warm_inkling2_glu_kernels(device: torch.device, dtype: torch.dtype) -> None:
    """Precompile Inkling 2's softcapped SwiGLU and sigmoid-gate-mul kernels (fwd + bwd) at load."""
    if device.type != "cuda" or dtype not in _SUPPORTED_DTYPES:
        return
    with torch.enable_grad():
        if fused_glu_enabled():
            for cols in (16, 256):
                gu = torch.zeros((2, 2 * cols), device=device, dtype=dtype, requires_grad=True)
                g, u = gu.chunk(2, dim=-1)
                torch.autograd.grad(fused_softcapped_swiglu(g, u, 4.0, 25.0).sum(), gu)
                gu_p = torch.zeros((2, 2 * cols), device=device, dtype=dtype, requires_grad=True)
                torch.autograd.grad(fused_packed_softcapped_swiglu(gu_p, 4.0, 25.0).sum(), gu_p)
    warm_sigmoid_gate_mul_kernel(device, dtype)
