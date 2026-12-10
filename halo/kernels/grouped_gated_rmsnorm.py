"""Fused Triton per-group gated RMSNorm (gate before norm: ``weight * rms_norm_per_group(x * silu(gate))``).
Computes forward in one read/write pass and backward (``dx``, ``dgate``, atomic-free ``dweight``) in one fused
split-reduction pass, serving Nemotron-H's ``NemotronHRMSNormGated`` with one binary per group width."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.env import env_flag
from halo.kernels.rms_norm import reduce_dw_part
from halo.kernels.triton_launch import launch_triton_kernel, supports_pdl, try_direct_launch

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_MAX_BLOCK = 1024
_MAX_BWD_ROW_BLOCKS = 128
_LARGE_BWD_ROW_BLOCKS = 256
_LARGE_BWD_MIN_ROWS = 4096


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


def _require_row_strided_out(tensor: torch.Tensor, n_rows: int, hidden: int) -> int:
    """Validate a preallocated row-strided output buffer and return its row stride."""
    if tensor.ndim < 2 or tensor.stride(-1) != 1 or tensor.shape[-1] != hidden or tensor.numel() != n_rows * hidden:
        raise ValueError(
            f"dgate_out must have {n_rows} rows of width {hidden} with unit last stride, "
            f"got shape={tuple(tensor.shape)} stride={tuple(tensor.stride())}"
        )
    row_stride = tensor.stride(-2)
    expected = tensor.shape[-2] * row_stride
    for dim in range(tensor.ndim - 3, -1, -1):
        if tensor.shape[dim] > 1 and tensor.stride(dim) != expected:
            raise ValueError(
                f"dgate_out must have uniform outer strides, "
                f"got shape={tuple(tensor.shape)} stride={tuple(tensor.stride())}"
            )
        expected *= tensor.shape[dim]
    return row_stride


@triton.jit(do_not_specialize=["n_rows", "n_groups", "group_size", "gate_stride_row", "rows_per_cta", "eps"])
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
    rows_per_cta,
    eps,
    HAS_GATE: tl.constexpr,
    SINGLE_TILE: tl.constexpr,
    EVEN_G: tl.constexpr,
    ALIGNED: tl.constexpr,
    SAVE_RSTD: tl.constexpr,
    BLOCK: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    pid = tl.program_id(0).to(tl.int64)
    row_blk = pid // n_groups
    group = pid % n_groups
    row_start = row_blk * rows_per_cta
    row_end = tl.minimum(row_start + rows_per_cta, n_rows)
    w_base = (group * BLOCK) if EVEN_G else (group * group_size)
    row_stride_x = (n_groups * BLOCK) if EVEN_G else (n_groups * group_size)
    inv_group_size = (1.0 / BLOCK) if EVEN_G else (1.0 / group_size)

    if SINGLE_TILE:
        cols = tl.arange(0, BLOCK)
        if EVEN_G:
            w = tl.load(weight_ptr + w_base + cols).to(tl.float32)
            if USE_PDL:
                tl.extra.cuda.gdc_wait()
            for row in range(row_start, row_end):
                base = row * row_stride_x + w_base
                g_base = row * gate_stride_row + w_base
                if ALIGNED:
                    base = tl.multiple_of(base, 8)
                    g_base = tl.multiple_of(g_base, 8)
                x = tl.load(x_ptr + base + cols, eviction_policy="evict_first").to(tl.float32)
                if HAS_GATE:
                    g = tl.load(gate_ptr + g_base + cols, eviction_policy="evict_first").to(tl.float32)
                    u = x * (g * tl.sigmoid(g))
                else:
                    u = x
                rstd = tl.rsqrt(tl.sum(u * u, axis=0) * inv_group_size + eps)
                if SAVE_RSTD:
                    tl.store(rstd_ptr + row * n_groups + group, rstd)
                tl.store(out_ptr + base + cols, (u * rstd * w).to(out_ptr.dtype.element_ty))
        else:
            mask = cols < group_size
            w = tl.load(weight_ptr + w_base + cols, mask=mask, other=0.0).to(tl.float32)
            if USE_PDL:
                tl.extra.cuda.gdc_wait()
            for row in range(row_start, row_end):
                base = row * row_stride_x + w_base
                g_base = row * gate_stride_row + w_base
                x = tl.load(x_ptr + base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
                if HAS_GATE:
                    g = tl.load(gate_ptr + g_base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(
                        tl.float32
                    )
                    u = x * (g * tl.sigmoid(g))
                else:
                    u = x
                rstd = tl.rsqrt(tl.sum(u * u, axis=0) * inv_group_size + eps)
                if SAVE_RSTD:
                    tl.store(rstd_ptr + row * n_groups + group, rstd)
                tl.store(out_ptr + base + cols, (u * rstd * w).to(out_ptr.dtype.element_ty), mask=mask)
    else:
        if USE_PDL:
            tl.extra.cuda.gdc_wait()
        for row in range(row_start, row_end):
            base = row * row_stride_x + w_base
            g_base = row * gate_stride_row + w_base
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
            rstd = tl.rsqrt(tl.sum(squares, axis=0) * inv_group_size + eps)
            if SAVE_RSTD:
                tl.store(rstd_ptr + row * n_groups + group, rstd)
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
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit(
    do_not_specialize=[
        "n_rows",
        "n_groups",
        "group_size",
        "gate_stride_row",
        "dgate_stride_row",
        "rows_per_block",
    ]
)
def _grouped_gated_rmsnorm_bwd_single_kernel(
    dy_ptr,
    x_ptr,
    gate_ptr,
    weight_ptr,
    rstd_ptr,
    dx_ptr,
    dgate_ptr,
    dw_part_ptr,
    norm_out_ptr,
    n_rows,
    n_groups,
    group_size,
    gate_stride_row,
    dgate_stride_row,
    rows_per_block,
    HAS_GATE: tl.constexpr,
    EVEN_G: tl.constexpr,
    ALIGNED: tl.constexpr,
    NEEDS_DW: tl.constexpr,
    EMIT_NORM_OUT: tl.constexpr,
    EMIT_NORM_INPLACE: tl.constexpr,
    BLOCK: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    """Single-tile path for ``group_size <= BLOCK``: computes ``dx``, ``dgate`` and partial ``dw`` in one pass."""
    group = tl.program_id(0).to(tl.int64)
    rb_i32 = tl.program_id(1)
    row_start = rb_i32 * rows_per_block
    row_end = tl.minimum(row_start + rows_per_block, n_rows)

    cols = tl.arange(0, BLOCK)
    w_base = (group * BLOCK) if EVEN_G else (group * group_size)
    if EVEN_G:
        w = tl.load(weight_ptr + w_base + cols).to(tl.float32)
    else:
        mask = cols < group_size
        w = tl.load(weight_ptr + w_base + cols, mask=mask, other=0.0).to(tl.float32)
    dw_acc = tl.zeros((BLOCK,), dtype=tl.float32)
    inv_group_size = (1.0 / BLOCK) if EVEN_G else (1.0 / group_size)

    hidden = (n_groups * BLOCK) if EVEN_G else (n_groups * group_size)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    for row in range(row_start, row_end):
        r64 = tl.cast(row, tl.int64)
        base = r64 * hidden + w_base
        if ALIGNED:
            base = tl.multiple_of(base, 8)
        rstd = tl.load(rstd_ptr + r64 * n_groups + group)
        if EVEN_G:
            dy = tl.load(dy_ptr + base + cols, eviction_policy="evict_first").to(tl.float32)
            x = tl.load(x_ptr + base + cols, eviction_policy="evict_first").to(tl.float32)
        else:
            dy = tl.load(dy_ptr + base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            x = tl.load(x_ptr + base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        if HAS_GATE:
            g_base = r64 * gate_stride_row + w_base
            if ALIGNED:
                g_base = tl.multiple_of(g_base, 8)
            if EVEN_G:  # noqa: SIM108
                g = tl.load(gate_ptr + g_base + cols, eviction_policy="evict_first").to(tl.float32)
            else:
                g = tl.load(gate_ptr + g_base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(
                    tl.float32
                )
            sig = tl.sigmoid(g)
            silu_g = g * sig
            u = x * silu_g
        else:
            u = x

        u_norm = u * rstd
        if EMIT_NORM_INPLACE:
            y_val = (u_norm * w).to(dy_ptr.dtype.element_ty)
            if EVEN_G:
                tl.store(dy_ptr + base + cols, y_val)
            else:
                tl.store(dy_ptr + base + cols, y_val, mask=mask)
        elif EMIT_NORM_OUT:
            y_val = (u_norm * w).to(norm_out_ptr.dtype.element_ty)
            if EVEN_G:
                tl.store(norm_out_ptr + base + cols, y_val)
            else:
                tl.store(norm_out_ptr + base + cols, y_val, mask=mask)
        if NEEDS_DW:
            dw_acc += dy * u_norm

        v = dy * w
        c = tl.sum(v * u_norm, axis=0) * inv_group_size
        du = rstd * (v - u_norm * c)

        if HAS_GATE:
            dx = du * silu_g
            dsilu = sig * (1.0 + g * (1.0 - sig))
            dg = du * x * dsilu
            dg_base = r64 * dgate_stride_row + w_base
            if ALIGNED:
                dg_base = tl.multiple_of(dg_base, 8)
            if EVEN_G:
                tl.store(dx_ptr + base + cols, dx.to(dx_ptr.dtype.element_ty))
                tl.store(dgate_ptr + dg_base + cols, dg.to(dgate_ptr.dtype.element_ty))
            else:
                tl.store(dx_ptr + base + cols, dx.to(dx_ptr.dtype.element_ty), mask=mask)
                tl.store(dgate_ptr + dg_base + cols, dg.to(dgate_ptr.dtype.element_ty), mask=mask)
        elif EVEN_G:
            tl.store(dx_ptr + base + cols, du.to(dx_ptr.dtype.element_ty))
        else:
            tl.store(dx_ptr + base + cols, du.to(dx_ptr.dtype.element_ty), mask=mask)

    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    if NEEDS_DW:
        rb = rb_i32.to(tl.int64)
        if EVEN_G:
            tl.store(dw_part_ptr + rb * hidden + w_base + cols, dw_acc)
        else:
            tl.store(dw_part_ptr + rb * hidden + w_base + cols, dw_acc, mask=mask)


@triton.jit(do_not_specialize=["n_rows", "n_groups", "group_size", "gate_stride_row", "dgate_stride_row"])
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
    dgate_stride_row,
    HAS_GATE: tl.constexpr,
    BLOCK: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    """Multi-tile fallback for ``group_size > BLOCK``."""
    pid = tl.program_id(0).to(tl.int64)
    row = pid // n_groups
    group = pid % n_groups
    base = (row * n_groups + group) * group_size
    w_base = group * group_size
    g_base = row * gate_stride_row + w_base
    dg_base = row * dgate_stride_row + w_base
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    rstd = tl.load(rstd_ptr + pid)

    dot = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(0, group_size, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        mask = cols < group_size
        dy = tl.load(dy_ptr + base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        x = tl.load(x_ptr + base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        w = tl.load(weight_ptr + w_base + cols, mask=mask, other=0.0).to(tl.float32)
        if HAS_GATE:
            g = tl.load(gate_ptr + g_base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            u = x * (g * tl.sigmoid(g))
        else:
            u = x
        dot += (dy * w) * (u * rstd)
    c = tl.sum(dot, axis=0) / group_size

    for start in range(0, group_size, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        mask = cols < group_size
        dy = tl.load(dy_ptr + base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        x = tl.load(x_ptr + base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        w = tl.load(weight_ptr + w_base + cols, mask=mask, other=0.0).to(tl.float32)
        if HAS_GATE:
            g = tl.load(gate_ptr + g_base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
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
            tl.store(dgate_ptr + dg_base + cols, dg.to(dgate_ptr.dtype.element_ty), mask=mask)
        else:
            tl.store(dx_ptr + base + cols, du.to(dx_ptr.dtype.element_ty), mask=mask)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def grouped_gated_rmsnorm_fwd(
    x: torch.Tensor,
    gate: torch.Tensor | None,
    weight: torch.Tensor,
    group_size: int,
    eps: float,
    *,
    save_rstd: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor | None]:
    """Raw per-group gated RMSNorm forward returning ``(out, x_2d, gate_strided, weight_c, rstd)``."""
    orig_shape = x.shape
    hidden = orig_shape[-1]
    n_groups = _require_grouped_shape(hidden, group_size)
    n_rows = x.numel() // hidden
    x_2d = x.contiguous().view(n_rows, hidden)
    gate_strided, gate_stride_row = _as_row_strided(gate, hidden) if gate is not None else (None, hidden)
    weight_c = weight.contiguous()
    out_dtype = torch.promote_types(x_2d.dtype, weight_c.dtype)
    out = torch.empty((n_rows, hidden), device=x.device, dtype=out_dtype)
    rstd = torch.empty((n_rows, n_groups), device=x.device, dtype=torch.float32) if save_rstd else None

    if n_rows > 0:
        block = _block(group_size)
        has_gate = gate_strided is not None
        single_tile = group_size <= block
        even_g = single_tile and group_size == block
        aligned_g = (group_size % 8 == 0) and (gate_stride_row % 8 == 0)
        fwd_warps = 1 if (single_tile and block <= 512) else 4
        if single_tile and n_rows >= 4096:
            rows_per_cta = 8
        elif single_tile and n_rows >= 1024:
            rows_per_cta = 4
        else:
            rows_per_cta = 1
        gate_arg = gate_strided if has_gate else x_2d
        rstd_arg = rstd if rstd is not None else out
        dev_idx = x_2d.device.index if x_2d.is_cuda else -1
        use_pdl = supports_pdl(dev_idx)
        align_or = (
            (x_2d.data_ptr() | gate_arg.data_ptr() | weight_c.data_ptr() | out.data_ptr() | rstd_arg.data_ptr()) & 15
        ) | ((n_rows | n_groups | group_size | gate_stride_row | rows_per_cta) >> 31)
        gx = triton.cdiv(n_rows, rows_per_cta) * n_groups
        key = (
            _grouped_gated_rmsnorm_fwd_kernel,
            dev_idx,
            x_2d.dtype,
            gate_arg.dtype,
            weight_c.dtype,
            out.dtype,
            has_gate,
            single_tile,
            even_g,
            aligned_g,
            save_rstd,
            block,
            fwd_warps,
            use_pdl,
        )
        args = (
            x_2d,
            gate_arg,
            weight_c,
            out,
            rstd_arg,
            n_rows,
            n_groups,
            group_size,
            gate_stride_row,
            rows_per_cta,
            float(eps),
        )
        if not try_direct_launch(_grouped_gated_rmsnorm_fwd_kernel, gx, 1, 1, key, dev_idx, align_or, args):
            launch_triton_kernel(
                _grouped_gated_rmsnorm_fwd_kernel,
                (gx,),
                key,
                dev_idx,
                align_or,
                args,
                {
                    "HAS_GATE": has_gate,
                    "SINGLE_TILE": single_tile,
                    "EVEN_G": even_g,
                    "ALIGNED": aligned_g,
                    "SAVE_RSTD": save_rstd,
                    "BLOCK": block,
                    "USE_PDL": use_pdl,
                    "num_warps": fwd_warps,
                    "launch_pdl": use_pdl,
                },
            )

    return out.view(orig_shape), x_2d, gate_strided, weight_c, rstd


def grouped_gated_rmsnorm_bwd(
    grad_out: torch.Tensor,
    x_2d: torch.Tensor,
    gate: torch.Tensor | None,
    weight_c: torch.Tensor,
    rstd: torch.Tensor,
    group_size: int,
    *,
    needs_dw: bool,
    dgate_out: torch.Tensor | None = None,
    norm_out_buf: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Raw per-group gated RMSNorm backward writing ``dgate`` directly into ``dgate_out`` when given, and
    optionally recomputing and storing the forward normalized output into contiguous ``norm_out_buf`` in the same
    pass (zero extra HBM loads)."""
    orig_shape = grad_out.shape
    n_rows, hidden = x_2d.shape
    n_groups = hidden // group_size
    has_gate = gate is not None
    # Re-derive stride on unpacked gate: save_on_cpu activation offloading repacks strided tensors contiguously.
    gate_strided, gate_stride_row = _as_row_strided(gate, hidden) if has_gate else (None, hidden)

    dy_2d = grad_out.contiguous().view(n_rows, hidden)
    dx = torch.empty_like(x_2d)
    if has_gate:
        if dgate_out is not None:
            if dgate_out.dtype != gate_strided.dtype or dgate_out.device != x_2d.device:
                raise ValueError(
                    f"dgate_out dtype/device {(dgate_out.dtype, dgate_out.device)} must match "
                    f"gate {(gate_strided.dtype, x_2d.device)}"
                )
            dgate_stride_row = _require_row_strided_out(dgate_out, n_rows, hidden)
            dgate = dgate_out
        else:
            dgate = torch.empty((n_rows, hidden), device=x_2d.device, dtype=gate_strided.dtype)
            dgate_stride_row = hidden
    else:
        dgate = None
        dgate_stride_row = hidden
    dw: torch.Tensor | None = None

    emit_norm_req = norm_out_buf is not None
    if emit_norm_req:
        if (
            not norm_out_buf.is_contiguous()
            or norm_out_buf.numel() != n_rows * hidden
            or norm_out_buf.device != x_2d.device
        ):
            raise ValueError(
                f"norm_out_buf must be contiguous on {x_2d.device} with {n_rows * hidden} elements, "
                f"got shape={tuple(norm_out_buf.shape)} device={norm_out_buf.device}"
            )
        norm_out_2d = norm_out_buf.view(n_rows, hidden)
        if norm_out_2d.data_ptr() == dy_2d.data_ptr() and norm_out_2d.dtype != dy_2d.dtype:
            raise ValueError(
                f"norm_out_buf aliasing grad_out must share its dtype, got {norm_out_2d.dtype} vs {dy_2d.dtype}"
            )
        emit_norm_inplace = norm_out_2d.data_ptr() == dy_2d.data_ptr()
        emit_norm_out = not emit_norm_inplace
        if emit_norm_inplace:
            norm_out_2d = dx
    else:
        emit_norm_inplace = False
        emit_norm_out = False
        norm_out_2d = dx

    if n_rows == 0:
        if needs_dw:
            dw = torch.zeros_like(weight_c)
        return (
            dx.view(orig_shape),
            (dgate if dgate_out is not None else dgate.view(orig_shape)) if dgate is not None else None,
            dw,
        )

    block = _block(group_size)
    gate_arg = gate_strided if has_gate else x_2d
    dgate_arg = dgate if dgate is not None else dx
    dev_idx = x_2d.device.index if x_2d.is_cuda else -1
    use_pdl = supports_pdl(dev_idx)
    if group_size <= _MAX_BLOCK:
        max_blocks = _LARGE_BWD_ROW_BLOCKS if n_rows >= _LARGE_BWD_MIN_ROWS else _MAX_BWD_ROW_BLOCKS
        n_row_blocks = min(n_rows, max_blocks)
        rows_per_block = triton.cdiv(n_rows, n_row_blocks)
        n_row_blocks = triton.cdiv(n_rows, rows_per_block)
        dw_part = torch.empty((n_row_blocks, hidden), device=x_2d.device, dtype=torch.float32) if needs_dw else x_2d
        align_or = (
            (
                dy_2d.data_ptr()
                | x_2d.data_ptr()
                | gate_arg.data_ptr()
                | weight_c.data_ptr()
                | rstd.data_ptr()
                | dx.data_ptr()
                | dgate_arg.data_ptr()
                | dw_part.data_ptr()
                | norm_out_2d.data_ptr()
            )
            & 15
        ) | ((n_rows | n_groups | group_size | gate_stride_row | dgate_stride_row) >> 31)
        even_g = group_size == block
        aligned_g = (group_size % 8 == 0) and (gate_stride_row % 8 == 0) and (dgate_stride_row % 8 == 0)
        # Backward runs a persistent row-block grid (n_groups * n_row_blocks CTAs), so 4 warps/CTA saturates Hopper SMs.
        bwd_warps = 4
        key = (
            _grouped_gated_rmsnorm_bwd_single_kernel,
            dev_idx,
            dy_2d.dtype,
            x_2d.dtype,
            gate_arg.dtype,
            weight_c.dtype,
            dgate_arg.dtype,
            norm_out_2d.dtype,
            has_gate,
            even_g,
            aligned_g,
            needs_dw,
            emit_norm_out,
            emit_norm_inplace,
            block,
            bwd_warps,
            use_pdl,
        )
        args = (
            dy_2d,
            x_2d,
            gate_arg,
            weight_c,
            rstd,
            dx,
            dgate_arg,
            dw_part,
            norm_out_2d,
            n_rows,
            n_groups,
            group_size,
            gate_stride_row,
            dgate_stride_row,
            rows_per_block,
        )
        if not try_direct_launch(
            _grouped_gated_rmsnorm_bwd_single_kernel, n_groups, n_row_blocks, 1, key, dev_idx, align_or, args
        ):
            launch_triton_kernel(
                _grouped_gated_rmsnorm_bwd_single_kernel,
                (n_groups, n_row_blocks),
                key,
                dev_idx,
                align_or,
                args,
                {
                    "HAS_GATE": has_gate,
                    "EVEN_G": even_g,
                    "ALIGNED": aligned_g,
                    "NEEDS_DW": needs_dw,
                    "EMIT_NORM_OUT": emit_norm_out,
                    "EMIT_NORM_INPLACE": emit_norm_inplace,
                    "BLOCK": block,
                    "USE_PDL": use_pdl,
                    "num_warps": bwd_warps,
                    "launch_pdl": use_pdl,
                },
            )
        if needs_dw:
            dw = reduce_dw_part(dw_part, weight_c.dtype)
    else:
        align_or = (
            (
                dy_2d.data_ptr()
                | x_2d.data_ptr()
                | gate_arg.data_ptr()
                | weight_c.data_ptr()
                | rstd.data_ptr()
                | dx.data_ptr()
                | dgate_arg.data_ptr()
            )
            & 15
        ) | ((n_rows | n_groups | group_size | gate_stride_row | dgate_stride_row) >> 31)
        gx = n_rows * n_groups
        key = (
            _grouped_gated_rmsnorm_bwd_wide_kernel,
            dev_idx,
            dy_2d.dtype,
            x_2d.dtype,
            gate_arg.dtype,
            weight_c.dtype,
            dgate_arg.dtype,
            has_gate,
            block,
            use_pdl,
        )
        args = (
            dy_2d,
            x_2d,
            gate_arg,
            weight_c,
            rstd,
            dx,
            dgate_arg,
            n_rows,
            n_groups,
            group_size,
            gate_stride_row,
            dgate_stride_row,
        )
        if not try_direct_launch(_grouped_gated_rmsnorm_bwd_wide_kernel, gx, 1, 1, key, dev_idx, align_or, args):
            launch_triton_kernel(
                _grouped_gated_rmsnorm_bwd_wide_kernel,
                (gx,),
                key,
                dev_idx,
                align_or,
                args,
                {"HAS_GATE": has_gate, "BLOCK": block, "USE_PDL": use_pdl, "num_warps": 4, "launch_pdl": use_pdl},
            )
        if needs_dw or emit_norm_req:
            gate_flat = gate_strided.reshape(n_rows, hidden) if has_gate else None
            dw_acc = torch.zeros(hidden, device=x_2d.device, dtype=torch.float32) if needs_dw else None
            w_f32 = weight_c.float() if emit_norm_req else None
            out_target = norm_out_buf.view(n_rows, hidden) if emit_norm_req else None
            for start in range(0, n_rows, 4096):
                stop = start + 4096
                u = x_2d[start:stop].float()
                if gate_flat is not None:
                    u = u * torch.nn.functional.silu(gate_flat[start:stop].float())
                u_norm = (u.view(-1, n_groups, group_size) * rstd[start:stop, :, None]).view(-1, hidden)
                if dw_acc is not None:
                    dw_acc += (dy_2d[start:stop].float() * u_norm).sum(dim=0)
                if out_target is not None:
                    out_target[start:stop].copy_((u_norm * w_f32).to(out_target.dtype))
            if dw_acc is not None:
                dw = dw_acc.to(weight_c.dtype)

    return (
        dx.view(orig_shape),
        (dgate if dgate_out is not None else dgate.view(orig_shape)) if dgate is not None else None,
        dw,
    )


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
        out, x_2d, gate_strided, weight_c, rstd = grouped_gated_rmsnorm_fwd(
            x, gate, weight, group_size, eps, save_rstd=True
        )
        ctx.save_for_backward(x_2d, gate_strided, weight_c, rstd)
        ctx.group_size = group_size
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, gate_strided, weight_c, rstd = ctx.saved_tensors
        dx, dgate, dw = grouped_gated_rmsnorm_bwd(
            grad_out, x_2d, gate_strided, weight_c, rstd, ctx.group_size, needs_dw=ctx.needs_input_grad[2]
        )
        return dx, dgate, dw, None, None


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
    needs_grad = torch.is_grad_enabled() and (
        x.requires_grad or weight.requires_grad or (gate is not None and gate.requires_grad)
    )
    if not needs_grad:
        return grouped_gated_rmsnorm_fwd(x, gate, weight, group_size, eps, save_rstd=False)[0]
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
    if (type(x) is not torch.Tensor and type(x.data) is not torch.Tensor) or (
        type(weight) is not torch.Tensor and type(weight.data) is not torch.Tensor
    ):
        return False
    if gate is not None and type(gate) is not torch.Tensor and type(gate.data) is not torch.Tensor:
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
    """Compile forward (``SAVE_RSTD=True/False``) and backward gated norm kernels for one layout, for both trainable
    and frozen weights (full fine-tune and LoRA). Rank-local."""
    if not uses_grouped_gated_rmsnorm_kernel() or device.type != "cuda":
        return
    if x_dtype not in _SUPPORTED_DTYPES or weight_dtype not in _SUPPORTED_DTYPES:
        return
    for weight_grad in (True, False):
        x = torch.zeros((32, hidden_size), device=device, dtype=x_dtype, requires_grad=True)
        gate = torch.zeros((32, hidden_size), device=device, dtype=x_dtype, requires_grad=True)
        weight = torch.ones((hidden_size,), device=device, dtype=weight_dtype, requires_grad=weight_grad)
        with torch.no_grad():
            grouped_gated_rmsnorm(x, gate, weight, group_size, eps)
        out = grouped_gated_rmsnorm(x, gate, weight, group_size, eps)
        inputs = (x, gate, weight) if weight_grad else (x, gate)
        torch.autograd.grad(out, inputs, torch.ones_like(out))
        _, x_2d, g_s, w_c, rstd = grouped_gated_rmsnorm_fwd(x, gate, weight, group_size, eps, save_rstd=True)
        dy_buf = torch.ones_like(x_2d)
        grouped_gated_rmsnorm_bwd(dy_buf, x_2d, g_s, w_c, rstd, group_size, needs_dw=weight_grad, norm_out_buf=dy_buf)
