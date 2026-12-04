"""Fused Triton per-group gated RMSNorm (gate before norm: ``weight * rms_norm_per_group(x * silu(gate))``).
Computes forward in one read/write pass and backward (``dx``, ``dgate``, atomic-free ``dweight``) in one fused
split-reduction pass, serving Nemotron-H's ``NemotronHRMSNormGated`` with one binary per group width."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.env import env_flag

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_MAX_BLOCK = 1024
_MAX_BWD_ROW_BLOCKS = 128


def uses_grouped_gated_rmsnorm_kernel() -> bool:
    """Read per call so tests and A/B runs can toggle the fused gated norm without re-patching."""
    return env_flag("HALO_GROUPED_GATED_RMSNORM", True)


def _block(group_size: int) -> int:
    return min(_MAX_BLOCK, triton.next_power_of_2(max(group_size, 1)))


def _require_grouped_shape(hidden: int, group_size: int) -> int:
    if group_size < 1 or hidden < 1 or hidden % group_size != 0:
        raise ValueError(f"hidden size {hidden} is not divisible by group_size {group_size}")
    return hidden // group_size


def _as_row_strided(tensor: torch.Tensor, hidden: int) -> tuple[torch.Tensor, int]:
    """Return ``(tensor, row_stride)`` without copying when rows are uniformly strided and cols are contiguous."""
    if tensor.ndim >= 2 and tensor.stride(-1) == 1:
        row_stride = tensor.stride(-2)
        expected = tensor.shape[-2] * row_stride
        for dim in range(tensor.ndim - 3, -1, -1):
            if tensor.shape[dim] > 1 and tensor.stride(dim) != expected:
                break
            expected *= tensor.shape[dim]
        else:
            return tensor, row_stride
    return tensor.contiguous(), hidden


@triton.jit(do_not_specialize=["n_rows", "n_groups", "group_size", "gate_stride_row", "eps"])
def _grouped_gated_rmsnorm_fwd_kernel(
    x_ptr,
    gate_ptr,
    weight_ptr,
    out_ptr,
    rstd_ptr,
    n_rows,
    n_groups,
    group_size,
    gate_stride_row,
    eps,
    HAS_GATE: tl.constexpr,
    SINGLE_TILE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    row = pid // n_groups
    group = pid % n_groups
    base = (row * n_groups + group) * group_size
    w_base = group * group_size
    g_base = row * gate_stride_row + w_base

    if SINGLE_TILE:
        cols = tl.arange(0, BLOCK)
        mask = cols < group_size
        x = tl.load(x_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
        if HAS_GATE:
            g = tl.load(gate_ptr + g_base + cols, mask=mask, other=0.0).to(tl.float32)
            u = x * (g * tl.sigmoid(g))
        else:
            u = x
        rstd = tl.rsqrt(tl.sum(u * u, axis=0) / group_size + eps)
        tl.store(rstd_ptr + pid, rstd)
        w = tl.load(weight_ptr + w_base + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + base + cols, (u * rstd * w).to(out_ptr.dtype.element_ty), mask=mask)
    else:
        squares = tl.zeros((BLOCK,), dtype=tl.float32)
        for start in range(0, group_size, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            mask = cols < group_size
            x = tl.load(x_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
            if HAS_GATE:
                g = tl.load(gate_ptr + g_base + cols, mask=mask, other=0.0).to(tl.float32)
                u = x * (g * tl.sigmoid(g))
            else:
                u = x
            squares += u * u
        rstd = tl.rsqrt(tl.sum(squares, axis=0) / group_size + eps)
        tl.store(rstd_ptr + pid, rstd)
        for start in range(0, group_size, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            mask = cols < group_size
            x = tl.load(x_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
            if HAS_GATE:
                g = tl.load(gate_ptr + g_base + cols, mask=mask, other=0.0).to(tl.float32)
                u = x * (g * tl.sigmoid(g))
            else:
                u = x
            w = tl.load(weight_ptr + w_base + cols, mask=mask, other=0.0).to(tl.float32)
            tl.store(out_ptr + base + cols, (u * rstd * w).to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_rows", "n_groups", "group_size", "gate_stride_row", "rows_per_block"])
def _grouped_gated_rmsnorm_bwd_single_kernel(
    dy_ptr,
    x_ptr,
    gate_ptr,
    weight_ptr,
    rstd_ptr,
    dx_ptr,
    dgate_ptr,
    dw_part_ptr,
    n_rows,
    n_groups,
    group_size,
    gate_stride_row,
    rows_per_block,
    HAS_GATE: tl.constexpr,
    NEEDS_DW: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Single-tile path for ``group_size <= BLOCK``: computes ``dx``, ``dgate`` and partial ``dw`` in one pass."""
    group = tl.program_id(0).to(tl.int64)
    rb_i32 = tl.program_id(1)
    row_start = rb_i32 * rows_per_block
    row_end = tl.minimum(row_start + rows_per_block, n_rows)

    cols = tl.arange(0, BLOCK)
    mask = cols < group_size
    w_base = group * group_size
    w = tl.load(weight_ptr + w_base + cols, mask=mask, other=0.0).to(tl.float32)
    dw_acc = tl.zeros((BLOCK,), dtype=tl.float32)

    hidden = n_groups * group_size
    for row in range(row_start, row_end):
        r64 = row.to(tl.int64)
        base = r64 * hidden + w_base
        rstd = tl.load(rstd_ptr + r64 * n_groups + group)
        dy = tl.load(dy_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
        if HAS_GATE:
            g_base = r64 * gate_stride_row + w_base
            g = tl.load(gate_ptr + g_base + cols, mask=mask, other=0.0).to(tl.float32)
            sig = tl.sigmoid(g)
            silu_g = g * sig
            u = x * silu_g
        else:
            u = x

        u_norm = u * rstd
        if NEEDS_DW:
            dw_acc += dy * u_norm

        v = dy * w
        c = tl.sum(v * u_norm, axis=0) / group_size
        du = rstd * (v - u_norm * c)

        if HAS_GATE:
            dx = du * silu_g
            dsilu = sig * (1.0 + g * (1.0 - sig))
            dg = du * x * dsilu
            tl.store(dx_ptr + base + cols, dx.to(dx_ptr.dtype.element_ty), mask=mask)
            tl.store(dgate_ptr + base + cols, dg.to(dgate_ptr.dtype.element_ty), mask=mask)
        else:
            tl.store(dx_ptr + base + cols, du.to(dx_ptr.dtype.element_ty), mask=mask)

    if NEEDS_DW:
        rb = rb_i32.to(tl.int64)
        tl.store(dw_part_ptr + rb * hidden + w_base + cols, dw_acc, mask=mask)


@triton.jit(do_not_specialize=["n_rows", "n_groups", "group_size", "gate_stride_row"])
def _grouped_gated_rmsnorm_bwd_wide_kernel(
    dy_ptr,
    x_ptr,
    gate_ptr,
    weight_ptr,
    rstd_ptr,
    dx_ptr,
    dgate_ptr,
    n_rows,
    n_groups,
    group_size,
    gate_stride_row,
    HAS_GATE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Multi-tile fallback for ``group_size > BLOCK``."""
    pid = tl.program_id(0).to(tl.int64)
    row = pid // n_groups
    group = pid % n_groups
    base = (row * n_groups + group) * group_size
    w_base = group * group_size
    g_base = row * gate_stride_row + w_base
    rstd = tl.load(rstd_ptr + pid)

    dot = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(0, group_size, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        mask = cols < group_size
        dy = tl.load(dy_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(weight_ptr + w_base + cols, mask=mask, other=0.0).to(tl.float32)
        if HAS_GATE:
            g = tl.load(gate_ptr + g_base + cols, mask=mask, other=0.0).to(tl.float32)
            u = x * (g * tl.sigmoid(g))
        else:
            u = x
        dot += (dy * w) * (u * rstd)
    c = tl.sum(dot, axis=0) / group_size

    for start in range(0, group_size, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        mask = cols < group_size
        dy = tl.load(dy_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(weight_ptr + w_base + cols, mask=mask, other=0.0).to(tl.float32)
        if HAS_GATE:
            g = tl.load(gate_ptr + g_base + cols, mask=mask, other=0.0).to(tl.float32)
            sig = tl.sigmoid(g)
            silu_g = g * sig
            u = x * silu_g
        else:
            u = x
        u_norm = u * rstd
        du = rstd * (dy * w - u_norm * c)
        if HAS_GATE:
            dx = du * silu_g
            dg = du * x * (sig * (1.0 + g * (1.0 - sig)))
            tl.store(dx_ptr + base + cols, dx.to(dx_ptr.dtype.element_ty), mask=mask)
            tl.store(dgate_ptr + base + cols, dg.to(dgate_ptr.dtype.element_ty), mask=mask)
        else:
            tl.store(dx_ptr + base + cols, du.to(dx_ptr.dtype.element_ty), mask=mask)


class _GroupedGatedRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        gate: torch.Tensor | None,
        weight: torch.Tensor,
        group_size: int,
        eps: float,
    ) -> torch.Tensor:
        orig_shape = x.shape
        hidden = orig_shape[-1]
        n_groups = _require_grouped_shape(hidden, group_size)
        n_rows = x.numel() // hidden
        x_2d = x.contiguous().view(n_rows, hidden)
        gate_strided, gate_stride_row = _as_row_strided(gate, hidden) if gate is not None else (None, hidden)
        weight_c = weight.contiguous()
        out_dtype = torch.promote_types(x_2d.dtype, weight_c.dtype)
        out = torch.empty((n_rows, hidden), device=x.device, dtype=out_dtype)
        rstd = torch.empty((n_rows, n_groups), device=x.device, dtype=torch.float32)

        if n_rows > 0:
            block = _block(group_size)
            _grouped_gated_rmsnorm_fwd_kernel[(n_rows * n_groups,)](
                x_2d,
                gate_strided if gate_strided is not None else x_2d,
                weight_c,
                out,
                rstd,
                n_rows,
                n_groups,
                group_size,
                gate_stride_row,
                eps,
                HAS_GATE=gate_strided is not None,
                SINGLE_TILE=group_size <= block,
                BLOCK=block,
                num_warps=4,
            )

        ctx.save_for_backward(x_2d, gate_strided, weight_c, rstd)
        ctx.group_size = group_size
        ctx.orig_shape = orig_shape
        return out.view(orig_shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, gate_strided, weight_c, rstd = ctx.saved_tensors
        group_size = ctx.group_size
        orig_shape = ctx.orig_shape
        n_rows, hidden = x_2d.shape
        n_groups = hidden // group_size
        has_gate = gate_strided is not None
        gate_strided, gate_stride_row = _as_row_strided(gate_strided, hidden) if has_gate else (None, hidden)
        needs_dw = ctx.needs_input_grad[2]

        dy_2d = grad_out.contiguous().view(n_rows, hidden)
        dx = torch.empty_like(x_2d)
        dgate = torch.empty((n_rows, hidden), device=x_2d.device, dtype=gate_strided.dtype) if has_gate else None
        dw: torch.Tensor | None = None

        if n_rows == 0:
            if needs_dw:
                dw = torch.zeros_like(weight_c)
            return dx.view(orig_shape), dgate.view(orig_shape) if dgate is not None else None, dw, None, None

        block = _block(group_size)
        if group_size <= _MAX_BLOCK:
            n_row_blocks = min(n_rows, _MAX_BWD_ROW_BLOCKS)
            rows_per_block = triton.cdiv(n_rows, n_row_blocks)
            n_row_blocks = triton.cdiv(n_rows, rows_per_block)
            dw_part = (
                torch.empty((n_row_blocks, hidden), device=x_2d.device, dtype=torch.float32) if needs_dw else x_2d
            )
            _grouped_gated_rmsnorm_bwd_single_kernel[(n_groups, n_row_blocks)](
                dy_2d,
                x_2d,
                gate_strided if has_gate else x_2d,
                weight_c,
                rstd,
                dx,
                dgate if dgate is not None else dx,
                dw_part,
                n_rows,
                n_groups,
                group_size,
                gate_stride_row,
                rows_per_block,
                HAS_GATE=has_gate,
                NEEDS_DW=needs_dw,
                BLOCK=block,
                num_warps=4,
            )
            if needs_dw:
                dw = dw_part.sum(dim=0).to(weight_c.dtype)
        else:
            _grouped_gated_rmsnorm_bwd_wide_kernel[(n_rows * n_groups,)](
                dy_2d,
                x_2d,
                gate_strided if has_gate else x_2d,
                weight_c,
                rstd,
                dx,
                dgate if dgate is not None else dx,
                n_rows,
                n_groups,
                group_size,
                gate_stride_row,
                HAS_GATE=has_gate,
                BLOCK=block,
                num_warps=4,
            )
            if needs_dw:
                gate_flat = gate_strided.reshape(n_rows, hidden) if has_gate else None
                dw_acc = torch.zeros(hidden, device=x_2d.device, dtype=torch.float32)
                for start in range(0, n_rows, 4096):
                    stop = start + 4096
                    u = x_2d[start:stop].float()
                    if gate_flat is not None:
                        u = u * torch.nn.functional.silu(gate_flat[start:stop].float())
                    u_norm = (u.view(-1, n_groups, group_size) * rstd[start:stop, :, None]).view(-1, hidden)
                    dw_acc += (dy_2d[start:stop].float() * u_norm).sum(dim=0)
                dw = dw_acc.to(weight_c.dtype)

        return (
            dx.view(orig_shape),
            dgate.view(orig_shape) if dgate is not None else None,
            dw,
            None,
            None,
        )


@torch.compiler.disable
def grouped_gated_rmsnorm(
    x: torch.Tensor,
    gate: torch.Tensor | None,
    weight: torch.Tensor,
    group_size: int,
    eps: float,
) -> torch.Tensor:
    """Fused per-group gated RMSNorm matching ``NemotronHRMSNormGated``: applies ``silu(gate)`` before normalizing
    each group of ``group_size`` features in fp32, then scales by ``weight``."""
    return _GroupedGatedRMSNorm.apply(x, gate, weight, group_size, eps)


def is_grouped_gated_rmsnorm_supported(
    x: torch.Tensor,
    gate: torch.Tensor | None,
    weight: torch.Tensor,
    group_size: int,
) -> bool:
    """Whether the fused gated norm kernel can run this call: enabled, CUDA, supported dtypes, valid group size."""
    if not uses_grouped_gated_rmsnorm_kernel():
        return False
    # Exact tensor check avoids importing DTensor (L3 stays torch.distributed-free); FSDP2 unshards to Tensor.
    if type(x.data) is not torch.Tensor or type(weight.data) is not torch.Tensor:
        return False
    if gate is not None and type(gate.data) is not torch.Tensor:
        return False
    if not (x.is_cuda and weight.is_cuda) or (gate is not None and not gate.is_cuda):
        return False
    if x.dtype not in _SUPPORTED_DTYPES or weight.dtype not in _SUPPORTED_DTYPES:
        return False
    if gate is not None and (gate.dtype not in _SUPPORTED_DTYPES or gate.shape != x.shape):
        return False
    if weight.ndim != 1 or x.shape[-1] != weight.shape[0]:
        return False
    return group_size >= 1 and weight.shape[0] % group_size == 0


def warm_grouped_gated_rmsnorm_kernels(
    device: torch.device,
    x_dtype: torch.dtype,
    weight_dtype: torch.dtype,
    hidden_size: int,
    group_size: int,
    eps: float,
) -> None:
    """Compile forward and backward gated norm kernels for one ``(x_dtype, weight_dtype, group_size)`` layout, for
    both trainable and frozen weights (full fine-tune and LoRA). Rank-local."""
    for weight_grad in (True, False):
        x = torch.zeros((1, hidden_size), device=device, dtype=x_dtype, requires_grad=True)
        gate = torch.zeros((1, hidden_size), device=device, dtype=x_dtype, requires_grad=True)
        weight = torch.ones((hidden_size,), device=device, dtype=weight_dtype, requires_grad=weight_grad)
        out = grouped_gated_rmsnorm(x, gate, weight, group_size, eps)
        inputs = (x, gate, weight) if weight_grad else (x, gate)
        torch.autograd.grad(out, inputs, torch.ones_like(out))
