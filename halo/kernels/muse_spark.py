"""Triton kernels for Muse Spark's centered RMSNorm, input-scaled RMSNorm (``post_expert_norm`` and
``post_feedforward_layernorm``) and fp32-mixed residual gates. Every row is independent with no atomics (deterministic),
and ``n_rows`` is unspecialized so variable EP token counts never recompile mid-run."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.kernels.hyper_connection import require_shape

# One program's column block; power of two as ``tl.arange`` requires.
_MAX_NORM_BLOCK = 1024
_RESIDUAL_BLOCK = 1024
# Rows whose fp32 products a weight/gate gradient accumulates at once.
_WEIGHT_GRAD_ROWS = 4096


def _norm_block(hidden: int) -> int:
    return min(_MAX_NORM_BLOCK, triton.next_power_of_2(hidden))


def _residual_gate_coeffs(gate: torch.Tensor, temperature: float, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    w = gate.float() / temperature
    beta = torch.sigmoid(w)
    alpha = torch.sqrt(torch.clamp(torch.sigmoid(-w) * (1.0 + beta), min=eps))
    return alpha.contiguous(), beta.contiguous()


@triton.jit(do_not_specialize=["n_rows"])
def _centered_rms_norm_fwd_kernel(
    x_ptr,
    scale_ptr,
    out_ptr,
    rstd_ptr,
    n_rows,
    hidden,
    eps,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    base = row * hidden
    out_dtype = out_ptr.dtype.element_ty
    squares = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        x = tl.load(x_ptr + base + cols, mask=cols < hidden, other=0.0).to(tl.float32)
        squares += x * x
    rstd = tl.rsqrt(tl.sum(squares, axis=0) / hidden + eps)
    tl.store(rstd_ptr + row, rstd)
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < hidden
        x = tl.load(x_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
        scale = tl.load(scale_ptr + cols, mask=in_col, other=0.0)
        tl.store(out_ptr + base + cols, ((x * rstd) * scale).to(out_dtype), mask=in_col)


@triton.jit(do_not_specialize=["n_rows"])
def _centered_rms_norm_bwd_kernel(
    grad_ptr,
    x_ptr,
    scale_ptr,
    rstd_ptr,
    dx_ptr,
    n_rows,
    hidden,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    base = row * hidden
    dx_dtype = dx_ptr.dtype.element_ty
    rstd = tl.load(rstd_ptr + row)
    dot = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < hidden
        grad = tl.load(grad_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
        scale = tl.load(scale_ptr + cols, mask=in_col, other=0.0)
        dot += grad * scale * x
    coeff = rstd * rstd * rstd * (tl.sum(dot, axis=0) / hidden)
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < hidden
        grad = tl.load(grad_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
        scale = tl.load(scale_ptr + cols, mask=in_col, other=0.0)
        dx = grad * scale * rstd - x * coeff
        tl.store(dx_ptr + base + cols, dx.to(dx_dtype), mask=in_col)


@triton.jit(do_not_specialize=["n_rows"])
def _input_scaled_rms_norm_fwd_kernel(
    x_ptr,
    scale_ptr,
    out_ptr,
    rstd_ptr,
    n_rows,
    hidden,
    eps,
    BLOCK: tl.constexpr,
):
    # Matches upstream: z = (x.float() * (1 + w).float()).to(x.dtype).float(); y = (z * rsqrt(mean(z^2) + eps)).to(x.dtype).
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    base = row * hidden
    out_dtype = out_ptr.dtype.element_ty
    squares = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < hidden
        x = tl.load(x_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
        scale = tl.load(scale_ptr + cols, mask=in_col, other=0.0)
        z = (x * scale).to(out_dtype).to(tl.float32)
        squares += z * z
    rstd = tl.rsqrt(tl.sum(squares, axis=0) / hidden + eps)
    tl.store(rstd_ptr + row, rstd)
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < hidden
        x = tl.load(x_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
        scale = tl.load(scale_ptr + cols, mask=in_col, other=0.0)
        z = (x * scale).to(out_dtype).to(tl.float32)
        tl.store(out_ptr + base + cols, (z * rstd).to(out_dtype), mask=in_col)


@triton.jit(do_not_specialize=["n_rows"])
def _input_scaled_rms_norm_bwd_kernel(
    grad_ptr,
    x_ptr,
    scale_ptr,
    rstd_ptr,
    dx_ptr,
    n_rows,
    hidden,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    base = row * hidden
    dx_dtype = dx_ptr.dtype.element_ty
    rstd = tl.load(rstd_ptr + row)
    dot = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < hidden
        grad = tl.load(grad_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
        scale = tl.load(scale_ptr + cols, mask=in_col, other=0.0)
        z = (x * scale).to(dx_dtype).to(tl.float32)
        dot += grad * z
    coeff = rstd * rstd * rstd * (tl.sum(dot, axis=0) / hidden)
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < hidden
        grad = tl.load(grad_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
        scale = tl.load(scale_ptr + cols, mask=in_col, other=0.0)
        z = (x * scale).to(dx_dtype).to(tl.float32)
        dz = grad * rstd - z * coeff
        tl.store(dx_ptr + base + cols, (dz * scale).to(dx_dtype), mask=in_col)


@triton.jit(do_not_specialize=["n_rows"])
def _residual_gate_fwd_kernel(
    res_ptr,
    hid_ptr,
    alpha_ptr,
    beta_ptr,
    out_ptr,
    n_rows,
    hidden,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    in_col = cols < hidden
    off = row * hidden + cols
    res = tl.load(res_ptr + off, mask=in_col, other=0.0).to(tl.float32)
    hid = tl.load(hid_ptr + off, mask=in_col, other=0.0).to(tl.float32)
    alpha = tl.load(alpha_ptr + cols, mask=in_col, other=0.0)
    beta = tl.load(beta_ptr + cols, mask=in_col, other=0.0)
    tl.store(out_ptr + off, (alpha * res + beta * hid).to(out_ptr.dtype.element_ty), mask=in_col)


@triton.jit(do_not_specialize=["n_rows"])
def _residual_gate_bwd_kernel(
    grad_ptr,
    alpha_ptr,
    beta_ptr,
    dres_ptr,
    dhid_ptr,
    n_rows,
    hidden,
    WRITE_RES: tl.constexpr,
    WRITE_HID: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    in_col = cols < hidden
    off = row * hidden + cols
    grad = tl.load(grad_ptr + off, mask=in_col, other=0.0).to(tl.float32)
    if WRITE_RES:
        alpha = tl.load(alpha_ptr + cols, mask=in_col, other=0.0)
        tl.store(dres_ptr + off, (grad * alpha).to(dres_ptr.dtype.element_ty), mask=in_col)
    if WRITE_HID:
        beta = tl.load(beta_ptr + cols, mask=in_col, other=0.0)
        tl.store(dhid_ptr + off, (grad * beta).to(dhid_ptr.dtype.element_ty), mask=in_col)


class _CenteredRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        hidden = weight.numel()
        require_shape(x, (x.numel() // hidden, hidden), "x")
        x_2d = x.contiguous()
        # Matches upstream's `(1.0 + self.weight).float()` rounding in weight.dtype before upcasting.
        scale = (1.0 + weight).float().contiguous()
        n_rows = x_2d.shape[0]
        out = torch.empty_like(x_2d)
        rstd = torch.empty(n_rows, device=x_2d.device, dtype=torch.float32)
        _centered_rms_norm_fwd_kernel[(n_rows,)](
            x_2d, scale, out, rstd, n_rows, hidden, eps, BLOCK=_norm_block(hidden)
        )
        ctx.save_for_backward(x_2d, weight, rstd)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, weight, rstd = ctx.saved_tensors
        hidden = weight.numel()
        n_rows = x_2d.shape[0]
        grad_2d = grad_out.contiguous()
        scale = (1.0 + weight).float().contiguous()
        dx = None
        if ctx.needs_input_grad[0]:
            dx = torch.empty_like(x_2d)
            _centered_rms_norm_bwd_kernel[(n_rows,)](
                grad_2d, x_2d, scale, rstd, dx, n_rows, hidden, BLOCK=_norm_block(hidden)
            )
        dweight = None
        if ctx.needs_input_grad[1]:
            dweight = torch.zeros(hidden, device=x_2d.device, dtype=torch.float32)
            for start in range(0, n_rows, _WEIGHT_GRAD_ROWS):
                stop = start + _WEIGHT_GRAD_ROWS
                normalized = x_2d[start:stop].float() * rstd[start:stop].unsqueeze(-1)
                dweight += (grad_2d[start:stop].float() * normalized).sum(dim=0)
            dweight = dweight.reshape(weight.shape).to(weight.dtype)
        return dx, dweight, None


class _InputScaledRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        hidden = weight.numel()
        require_shape(x, (x.numel() // hidden, hidden), "x")
        x_2d = x.contiguous()
        scale = (1.0 + weight).float().contiguous()
        n_rows = x_2d.shape[0]
        out = torch.empty_like(x_2d)
        rstd = torch.empty(n_rows, device=x_2d.device, dtype=torch.float32)
        _input_scaled_rms_norm_fwd_kernel[(n_rows,)](
            x_2d, scale, out, rstd, n_rows, hidden, eps, BLOCK=_norm_block(hidden)
        )
        ctx.save_for_backward(x_2d, weight, rstd)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, weight, rstd = ctx.saved_tensors
        hidden = weight.numel()
        n_rows = x_2d.shape[0]
        grad_2d = grad_out.contiguous()
        scale = (1.0 + weight).float().contiguous()
        dx = None
        if ctx.needs_input_grad[0]:
            dx = torch.empty_like(x_2d)
            _input_scaled_rms_norm_bwd_kernel[(n_rows,)](
                grad_2d, x_2d, scale, rstd, dx, n_rows, hidden, BLOCK=_norm_block(hidden)
            )
        dweight = None
        if ctx.needs_input_grad[1]:
            dweight = torch.zeros(hidden, device=x_2d.device, dtype=torch.float32)
            for start in range(0, n_rows, _WEIGHT_GRAD_ROWS):
                stop = start + _WEIGHT_GRAD_ROWS
                x_chunk = x_2d[start:stop].float()
                z_chunk = (x_chunk * scale).to(x_2d.dtype).float()
                dy_chunk = grad_2d[start:stop].float()
                r_chunk = rstd[start:stop].unsqueeze(-1)
                dot_chunk = (dy_chunk * z_chunk).mean(dim=-1, keepdim=True)
                dz_chunk = dy_chunk * r_chunk - z_chunk * (r_chunk * r_chunk * r_chunk) * dot_chunk
                dweight += (dz_chunk * x_chunk).sum(dim=0)
            dweight = dweight.reshape(weight.shape).to(weight.dtype)
        return dx, dweight, None


class _ResidualGateMix(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        residual: torch.Tensor,
        hidden_states: torch.Tensor,
        gate: torch.Tensor,
        temperature: float,
        eps: float,
    ) -> torch.Tensor:
        hidden = gate.numel()
        n_rows = residual.numel() // hidden
        require_shape(residual, (n_rows, hidden), "residual")
        require_shape(hidden_states, (n_rows, hidden), "hidden_states")
        res_2d = residual.contiguous()
        hid_2d = hidden_states.contiguous()
        alpha, beta = _residual_gate_coeffs(gate, temperature, eps)
        out = torch.empty_like(res_2d)
        block = min(_RESIDUAL_BLOCK, triton.next_power_of_2(hidden))
        grid = (n_rows, triton.cdiv(hidden, block))
        _residual_gate_fwd_kernel[grid](res_2d, hid_2d, alpha, beta, out, n_rows, hidden, BLOCK=block)
        if ctx.needs_input_grad[2]:
            ctx.save_for_backward(alpha, beta, gate, res_2d, hid_2d)
        else:
            ctx.save_for_backward(alpha, beta)
        ctx.temperature = temperature
        ctx.eps = eps
        ctx.res_dtype = res_2d.dtype
        ctx.hid_dtype = hid_2d.dtype
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        saved = ctx.saved_tensors
        alpha, beta = saved[0], saved[1]
        grad_2d = grad_out.contiguous()
        n_rows, hidden = grad_2d.shape
        write_res = ctx.needs_input_grad[0]
        write_hid = ctx.needs_input_grad[1]
        d_res = torch.empty(n_rows, hidden, device=grad_2d.device, dtype=ctx.res_dtype) if write_res else grad_2d
        d_hid = torch.empty(n_rows, hidden, device=grad_2d.device, dtype=ctx.hid_dtype) if write_hid else grad_2d
        if write_res or write_hid:
            block = min(_RESIDUAL_BLOCK, triton.next_power_of_2(hidden))
            grid = (n_rows, triton.cdiv(hidden, block))
            _residual_gate_bwd_kernel[grid](
                grad_2d,
                alpha,
                beta,
                d_res,
                d_hid,
                n_rows,
                hidden,
                WRITE_RES=write_res,
                WRITE_HID=write_hid,
                BLOCK=block,
            )
        d_gate = None
        if ctx.needs_input_grad[2]:
            gate, res_2d, hid_2d = saved[2], saved[3], saved[4]
            d_alpha = torch.zeros(hidden, device=grad_2d.device, dtype=torch.float32)
            d_beta = torch.zeros(hidden, device=grad_2d.device, dtype=torch.float32)
            for start in range(0, n_rows, _WEIGHT_GRAD_ROWS):
                stop = start + _WEIGHT_GRAD_ROWS
                dy_chunk = grad_2d[start:stop].float()
                d_alpha += (dy_chunk * res_2d[start:stop].float()).sum(dim=0)
                d_beta += (dy_chunk * hid_2d[start:stop].float()).sum(dim=0)
            w = gate.float() / ctx.temperature
            sig_neg = torch.sigmoid(-w)
            inner = sig_neg * (1.0 + beta)
            d_alpha_dw = torch.where(inner > ctx.eps, -(beta * beta * sig_neg) / alpha, torch.zeros_like(alpha))
            d_beta_dw = beta * sig_neg
            d_gate = ((d_alpha * d_alpha_dw + d_beta * d_beta_dw) / ctx.temperature).reshape(gate.shape).to(gate.dtype)
        return (d_res if write_res else None), (d_hid if write_hid else None), d_gate, None, None


@torch.compiler.disable
def centered_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """``(x.float() * rsqrt(mean(x^2) + eps) * (1 + weight).float()).to(x.dtype)`` over ``[rows, hidden]``."""
    return _CenteredRMSNorm.apply(x, weight, eps)


@torch.compiler.disable
def input_scaled_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """``rms_norm((x.float() * (1 + weight).float()).to(x.dtype).float(), eps).to(x.dtype)`` over ``[rows, hidden]``."""
    return _InputScaledRMSNorm.apply(x, weight, eps)


@torch.compiler.disable
def residual_gate_mix(
    residual: torch.Tensor,
    hidden_states: torch.Tensor,
    gate: torch.Tensor,
    temperature: float,
    eps: float,
) -> torch.Tensor:
    """``(alpha * residual + beta * hidden_states).to(residual.dtype)`` with fp32 ``alpha``/``beta`` from ``gate``."""
    return _ResidualGateMix.apply(residual, hidden_states, gate, temperature, eps)


def warm_muse_spark_kernels(
    device: torch.device,
    dtype: torch.dtype,
    weight_dtype: torch.dtype,
    centered_layouts: set[tuple[int, float]],
    input_scaled_layouts: set[tuple[int, float]],
    residual_layouts: set[tuple[int, float, float]],
) -> None:
    """Compile every Muse Spark Triton kernel forward and backward on one synthetic row. Rank-local."""
    for hidden, eps in sorted(centered_layouts):
        x = torch.zeros(1, hidden, device=device, dtype=dtype, requires_grad=True)
        w = torch.zeros(hidden, device=device, dtype=weight_dtype, requires_grad=True)
        out = centered_rms_norm(x, w, eps)
        torch.autograd.grad(out, (x, w), torch.ones_like(out))
    for hidden, eps in sorted(input_scaled_layouts):
        x = torch.zeros(1, hidden, device=device, dtype=dtype, requires_grad=True)
        w = torch.zeros(hidden, device=device, dtype=weight_dtype, requires_grad=True)
        out = input_scaled_rms_norm(x, w, eps)
        torch.autograd.grad(out, (x, w), torch.ones_like(out))
    for hidden, temperature, eps in sorted(residual_layouts):
        res = torch.zeros(1, hidden, device=device, dtype=dtype, requires_grad=True)
        hid = torch.zeros(1, hidden, device=device, dtype=dtype, requires_grad=True)
        gate = torch.zeros(hidden, device=device, dtype=weight_dtype, requires_grad=True)
        out = residual_gate_mix(res, hid, gate, temperature, eps)
        torch.autograd.grad(out, (res, hid, gate), torch.ones_like(out))
        # Layer 0 under LoRA has a frozen embedding residual (WRITE_RES=False, WRITE_HID=True).
        out_frozen_res = residual_gate_mix(res.detach(), hid, gate.detach(), temperature, eps)
        torch.autograd.grad(out_frozen_res, (hid,), torch.ones_like(out_frozen_res))
