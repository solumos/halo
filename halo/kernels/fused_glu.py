"""Fused GLU combines for MoE expert compute: one row-strided Triton kernel pair serves SiLU, tanh-GELU and the clamped
SwiGLU family. :meth:`GluCombine.packed` reads a fused ``[gate | up]`` projection in place and returns its gradient as
one buffer, so the expert path copies on neither side of the activation."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from triton.language.extra.libdevice import tanh

from halo.env import env_flag
from halo.kernels.moe_permute import sum_by_expert_offs
from halo.kernels.triton_launch import launch_triton_kernel, try_direct_launch

logger = logging.getLogger(__name__)

# ``HALO_FUSED_GLU=0`` runs every combine eagerly on CUDA too, for a GPU where a GLU kernel fails to build.
_FUSED_GLU_ENABLED = env_flag("HALO_FUSED_GLU", True)

_SILU = 0
_GELU_TANH = 1
_CLAMPED_SILU = 2  # alpha-scaled SiLU with the clamps of the GptOss/DeepSeek-V4/Step-3.7 family

# torch's tanh-GELU, 0.5*x*(1 + tanh(sqrt(2/pi)*(x + k*x^3))); ``tl.constexpr`` because a ``@triton.jit``
# body reads only constexpr module globals.
_GELU_SQRT_2_OVER_PI = tl.constexpr(0.7978845608028654)
_GELU_TANH_COEFF = tl.constexpr(0.044715)

# Both saturating tails, both signs, zero and near-zero; it separates every registered ``ACT2FN`` activation.
_ACTIVATION_PROBE_INPUT = (-64.0, -8.0, -1.0, -0.5, -1e-3, 0.0, 1e-3, 0.5, 1.0, 8.0, 64.0)


def _computes_exactly(act_fn: object, reference_fn: Callable[[torch.Tensor], torch.Tensor], name: str) -> bool:
    """Bit for bit over the probe vector; behavioural, as ``ACT2FN["silu"]`` is neither ``nn.SiLU`` nor ``F.silu``.
    Callers latch the result at construction, so an activation whose parameters train away keeps the kernel."""
    if not callable(act_fn):
        return False
    try:
        probe = torch.tensor(_ACTIVATION_PROBE_INPUT, dtype=torch.float32, device="cpu")
        expected = reference_fn(probe)
        with torch.no_grad():
            out = act_fn(probe)
        return (
            isinstance(out, torch.Tensor)
            and out.shape == expected.shape
            and out.dtype == expected.dtype
            and torch.equal(out, expected)
        )
    except Exception:
        logger.warning(f"Activation {act_fn!r} could not be probed against {name}; treating it as non-{name}.")
        return False


def is_silu_activation(act_fn: object) -> bool:
    return _computes_exactly(act_fn, torch.nn.functional.silu, "F.silu")


def is_gelu_tanh_activation(act_fn: object) -> bool:
    """Exact (erf) GELU is a different function from the tanh-GELU the kernel hardcodes."""
    return _computes_exactly(act_fn, lambda x: torch.nn.functional.gelu(x, approximate="tanh"), "tanh-GELU")


def silu_mul_eager(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.silu(gate) * up


def gelu_tanh_mul_eager(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.gelu(gate, approximate="tanh") * up


def gptoss_glu_eager(gate: torch.Tensor, up: torch.Tensor, alpha: float, limit: float) -> torch.Tensor:
    gate = gate.clamp(max=limit)
    up = up.clamp(min=-limit, max=limit)
    return (up + 1) * (gate * torch.sigmoid(gate * alpha))


def clamped_silu_mul_eager(gate: torch.Tensor, up: torch.Tensor, limit: float) -> torch.Tensor:
    """DeepSeek-V4 and GLM-5 Next."""
    return torch.nn.functional.silu(gate.clamp(max=limit)) * up.clamp(min=-limit, max=limit)


def silu_then_clamp_mul_eager(gate: torch.Tensor, up: torch.Tensor, limit: float) -> torch.Tensor:
    """Step-3.7. Saturates at ``limit`` rather than ``silu(limit)``, and its gate gradient vanishes elsewhere."""
    return torch.nn.functional.silu(gate).clamp(max=limit) * up.clamp(min=-limit, max=limit)


def _glu_launch(n_rows: int, width: int, *, interleaved: bool = False) -> tuple[tuple[int, int], dict]:
    """Keyed on the width alone, so the EP layer's small-token warmup compiles the binary a full dispatch runs.
    Picks width-aware ``BLOCK_M`` from ``{1024, 512, 256}`` (capped at 512 for wide interleaved tiles so
    ``2 * BLOCK_M`` stays spill-free), preferring an exact divisor and otherwise minimizing padded lanes."""
    max_block = 512 if (interleaved and width > 1024) else 1024
    candidates = (1024, 512, 256) if max_block == 1024 else (512, 256)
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
    """tanh-GELU of ``gate``, and the tanh its derivative reuses."""
    tanh_inner = tanh(_GELU_SQRT_2_OVER_PI * (gate + _GELU_TANH_COEFF * gate * gate * gate))
    return 0.5 * gate * (1.0 + tanh_inner), tanh_inner


@triton.jit
def _clamped_glu_terms(gate, up, alpha, limit, CLAMP_ACTIVATED: tl.constexpr, UP_PLUS_ONE: tl.constexpr):
    up_g = tl.minimum(tl.maximum(up, -limit), limit)
    if UP_PLUS_ONE:
        up_g = up_g + 1.0
    gate_a = gate if CLAMP_ACTIVATED else tl.minimum(gate, limit)
    s = tl.sigmoid(gate_a * alpha)
    glu = gate_a * s
    activated = tl.minimum(glu, limit) if CLAMP_ACTIVATED else glu
    return activated, up_g, gate_a, s, glu


@triton.jit
def _glu_fwd_expr(
    gate, up, alpha, limit, ACTIVATION: tl.constexpr, CLAMP_ACTIVATED: tl.constexpr, UP_PLUS_ONE: tl.constexpr
):
    if ACTIVATION == 0:
        return gate * tl.sigmoid(gate) * up
    if ACTIVATION == 1:
        activated, _ = _gelu_tanh_terms(gate)
        return activated * up
    activated, up_g, _, _, _ = _clamped_glu_terms(gate, up, alpha, limit, CLAMP_ACTIVATED, UP_PLUS_ONE)
    return activated * up_g


@triton.jit
def _glu_bwd_expr(
    gate, up, dout, alpha, limit, ACTIVATION: tl.constexpr, CLAMP_ACTIVATED: tl.constexpr, UP_PLUS_ONE: tl.constexpr
):
    if ACTIVATION == 0:
        sigmoid = tl.sigmoid(gate)
        activated = gate * sigmoid
        dgate = dout * up * (sigmoid * (1.0 + gate * (1.0 - sigmoid)))
        dup = dout * activated
        return dgate, dup, activated * up
    if ACTIVATION == 1:
        activated, tanh_inner = _gelu_tanh_terms(gate)
        inner_grad = _GELU_SQRT_2_OVER_PI * (1.0 + 3.0 * _GELU_TANH_COEFF * (gate * gate))
        activation_grad = 0.5 * (1.0 + tanh_inner) + 0.5 * gate * (1.0 - tanh_inner * tanh_inner) * inner_grad
        return dout * up * activation_grad, dout * activated, activated * up
    activated, up_g, gate_a, s, glu = _clamped_glu_terms(gate, up, alpha, limit, CLAMP_ACTIVATED, UP_PLUS_ONE)
    dglu = s + gate_a * alpha * s * (1.0 - s)
    # As in torch, the bound itself is inside the clamp's pass-through interval.
    up_in = tl.where((up >= -limit) & (up <= limit), 1.0, 0.0)
    gate_in = tl.where(glu <= limit, 1.0, 0.0) if CLAMP_ACTIVATED else tl.where(gate <= limit, 1.0, 0.0)
    return dout * up_g * dglu * gate_in, dout * activated * up_in, activated * up_g


# ``n_rows`` changes every step; specialized, each class of it (1, a multiple of 16, neither) would compile
# its own binary, an unseen one between an EP dispatch and its combine.
@triton.jit(do_not_specialize=["n_rows"])
def _glu_fwd_kernel(
    gate_ptr,
    up_ptr,
    gate_bias_ptr,
    up_bias_ptr,
    eids_ptr,
    out_ptr,
    n_rows,
    width,
    stride_gate,
    stride_up,
    stride_gbias,
    stride_ubias,
    alpha,
    limit,
    ACTIVATION: tl.constexpr,
    CLAMP_ACTIVATED: tl.constexpr,
    UP_PLUS_ONE: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
    EVEN_W: tl.constexpr = False,
):
    # int64, as rows * stride can exceed 2**31.
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    col_mask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        row_in = row < n_rows
        mask = row_in if EVEN_W else (col_mask & row_in)
        gate_in = tl.load(gate_ptr + row * stride_gate + cols, mask=mask, other=0.0, eviction_policy="evict_first")
        up_in = tl.load(up_ptr + row * stride_up + cols, mask=mask, other=0.0, eviction_policy="evict_first")
        gate = gate_in.to(tl.float32)
        up = up_in.to(tl.float32)
        if HAS_BIAS:
            eid = tl.load(eids_ptr + row, mask=row_in, other=0).to(tl.int64)
            gb = (
                tl.load(gate_bias_ptr + eid * stride_gbias + cols, mask=mask, other=0.0)
                .to(gate_in.dtype)
                .to(tl.float32)
            )
            ub = tl.load(up_bias_ptr + eid * stride_ubias + cols, mask=mask, other=0.0).to(up_in.dtype).to(tl.float32)
            # Match eager ``(x + bias[eids])`` in input dtype before GLU to avoid bf16 routing flips.
            gate = (gate + gb).to(gate_in.dtype).to(tl.float32)
            up = (up + ub).to(up_in.dtype).to(tl.float32)
        out = _glu_fwd_expr(gate, up, alpha, limit, ACTIVATION, CLAMP_ACTIVATED, UP_PLUS_ONE)
        tl.store(out_ptr + row * width + cols, out, mask=mask, eviction_policy="evict_first")


@triton.jit(do_not_specialize=["n_rows"])
def _glu_bwd_kernel(
    gate_ptr,
    up_ptr,
    gate_bias_ptr,
    up_bias_ptr,
    eids_ptr,
    dout_ptr,
    dgate_ptr,
    dup_ptr,
    n_rows,
    width,
    stride_gate,
    stride_up,
    stride_gbias,
    stride_ubias,
    stride_dgate,
    stride_dup,
    alpha,
    limit,
    ACTIVATION: tl.constexpr,
    CLAMP_ACTIVATED: tl.constexpr,
    UP_PLUS_ONE: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
    EVEN_W: tl.constexpr = False,
    EMIT_ACT_INPLACE: tl.constexpr = False,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    col_mask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        row_in = row < n_rows
        mask = row_in if EVEN_W else (col_mask & row_in)
        gate_in = tl.load(gate_ptr + row * stride_gate + cols, mask=mask, other=0.0, eviction_policy="evict_first")
        up_in = tl.load(up_ptr + row * stride_up + cols, mask=mask, other=0.0, eviction_policy="evict_first")
        gate = gate_in.to(tl.float32)
        up = up_in.to(tl.float32)
        if HAS_BIAS:
            eid = tl.load(eids_ptr + row, mask=row_in, other=0).to(tl.int64)
            gb = (
                tl.load(gate_bias_ptr + eid * stride_gbias + cols, mask=mask, other=0.0)
                .to(gate_in.dtype)
                .to(tl.float32)
            )
            ub = tl.load(up_bias_ptr + eid * stride_ubias + cols, mask=mask, other=0.0).to(up_in.dtype).to(tl.float32)
            # Match eager ``(x + bias[eids])`` in input dtype before GLU to avoid bf16 routing flips.
            gate = (gate + gb).to(gate_in.dtype).to(tl.float32)
            up = (up + ub).to(up_in.dtype).to(tl.float32)
        dout = tl.load(dout_ptr + row * width + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(
            tl.float32
        )
        dgate, dup, act = _glu_bwd_expr(gate, up, dout, alpha, limit, ACTIVATION, CLAMP_ACTIVATED, UP_PLUS_ONE)
        tl.store(dgate_ptr + row * stride_dgate + cols, dgate, mask=mask, eviction_policy="evict_first")
        tl.store(dup_ptr + row * stride_dup + cols, dup, mask=mask, eviction_policy="evict_first")
        if EMIT_ACT_INPLACE:
            tl.store(dout_ptr + row * width + cols, act, mask=mask, eviction_policy="evict_first")


@triton.jit(do_not_specialize=["n_rows"])
def _glu_interleaved_fwd_kernel(
    gate_up_ptr,
    bias_ptr,
    eids_ptr,
    out_ptr,
    n_rows,
    width,
    stride_gu,
    stride_bias,
    alpha,
    limit,
    ACTIVATION: tl.constexpr,
    CLAMP_ACTIVATED: tl.constexpr,
    UP_PLUS_ONE: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
    EVEN_W: tl.constexpr = False,
):
    # Interleaved [g0, u0, g1, u1, ...] read with 128-bit coalesced loads and split in registers.
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    col_mask = cols < width
    cols2 = tl.program_id(1) * (2 * BLOCK_M) + tl.arange(0, 2 * BLOCK_M)
    col_mask2 = cols2 < (2 * width)
    for r in tl.static_range(ROWS):
        row = row0 + r
        row_in = row < n_rows
        mask = row_in if EVEN_W else (col_mask & row_in)
        mask2 = row_in if EVEN_W else (col_mask2 & row_in)
        raw_in = tl.load(gate_up_ptr + row * stride_gu + cols2, mask=mask2, other=0.0, eviction_policy="evict_first")
        raw = raw_in.to(tl.float32)
        if HAS_BIAS:
            eid = tl.load(eids_ptr + row, mask=row_in, other=0).to(tl.int64)
            b = tl.load(bias_ptr + eid * stride_bias + cols2, mask=mask2, other=0.0).to(raw_in.dtype).to(tl.float32)
            raw = (raw + b).to(raw_in.dtype).to(tl.float32)
        gate, up = tl.split(tl.reshape(raw, (BLOCK_M, 2)))
        out = _glu_fwd_expr(gate, up, alpha, limit, ACTIVATION, CLAMP_ACTIVATED, UP_PLUS_ONE)
        tl.store(out_ptr + row * width + cols, out, mask=mask, eviction_policy="evict_first")


@triton.jit(do_not_specialize=["n_rows"])
def _glu_interleaved_bwd_kernel(
    gate_up_ptr,
    bias_ptr,
    eids_ptr,
    dout_ptr,
    dgate_up_ptr,
    n_rows,
    width,
    stride_gu,
    stride_bias,
    stride_dgu,
    alpha,
    limit,
    ACTIVATION: tl.constexpr,
    CLAMP_ACTIVATED: tl.constexpr,
    UP_PLUS_ONE: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
    EVEN_W: tl.constexpr = False,
    EMIT_ACT_INPLACE: tl.constexpr = False,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    col_mask = cols < width
    cols2 = tl.program_id(1) * (2 * BLOCK_M) + tl.arange(0, 2 * BLOCK_M)
    col_mask2 = cols2 < (2 * width)
    for r in tl.static_range(ROWS):
        row = row0 + r
        row_in = row < n_rows
        mask = row_in if EVEN_W else (col_mask & row_in)
        mask2 = row_in if EVEN_W else (col_mask2 & row_in)
        raw_in = tl.load(gate_up_ptr + row * stride_gu + cols2, mask=mask2, other=0.0, eviction_policy="evict_first")
        raw = raw_in.to(tl.float32)
        if HAS_BIAS:
            eid = tl.load(eids_ptr + row, mask=row_in, other=0).to(tl.int64)
            b = tl.load(bias_ptr + eid * stride_bias + cols2, mask=mask2, other=0.0).to(raw_in.dtype).to(tl.float32)
            raw = (raw + b).to(raw_in.dtype).to(tl.float32)
        gate, up = tl.split(tl.reshape(raw, (BLOCK_M, 2)))
        dout = tl.load(dout_ptr + row * width + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(
            tl.float32
        )
        dgate, dup, act = _glu_bwd_expr(gate, up, dout, alpha, limit, ACTIVATION, CLAMP_ACTIVATED, UP_PLUS_ONE)
        d_raw = tl.reshape(tl.join(dgate, dup), (2 * BLOCK_M,))
        tl.store(dgate_up_ptr + row * stride_dgu + cols2, d_raw, mask=mask2, eviction_policy="evict_first")
        if EMIT_ACT_INPLACE:
            tl.store(dout_ptr + row * width + cols, act, mask=mask, eviction_policy="evict_first")


def _as_rows(t: torch.Tensor) -> torch.Tensor:
    if t.stride(-1) != 1:
        t = t.contiguous()
    return t.reshape(-1, t.shape[-1])


def _kernel_args(combine: GluCombine) -> dict:
    return {
        "alpha": combine.alpha,
        "limit": combine.limit,
        "ACTIVATION": combine.activation,
        "CLAMP_ACTIVATED": combine.clamp_activated,
        "UP_PLUS_ONE": combine.up_plus_one,
    }


def _glu_forward(
    gate: torch.Tensor,
    up: torch.Tensor,
    combine: GluCombine,
    *,
    gate_bias: torch.Tensor | None = None,
    up_bias: torch.Tensor | None = None,
    eids: torch.Tensor | None = None,
) -> torch.Tensor:
    n_rows, width = gate.shape
    out = torch.empty((n_rows, width), device=gate.device, dtype=gate.dtype)
    if n_rows == 0 or width == 0:
        return out
    has_bias = gate_bias is not None
    gb_buf = gate_bias if has_bias else gate
    ub_buf = up_bias if has_bias else up
    eids_buf = eids if has_bias else gate
    stride_gate, stride_up = gate.stride(0), up.stride(0)
    stride_gbias = gate_bias.stride(0) if has_bias else 0
    stride_ubias = up_bias.stride(0) if has_bias else 0
    (gx, gy), tile = _glu_launch(n_rows, width)
    dev_idx = (
        -1
        if gate.device.type != "cuda"
        else (torch.cuda.current_device() if gate.device.index is None else gate.device.index)
    )
    align_or = (
        (
            gate.data_ptr()
            | up.data_ptr()
            | gb_buf.data_ptr()
            | ub_buf.data_ptr()
            | eids_buf.data_ptr()
            | out.data_ptr()
        )
        & 15
    ) | ((n_rows | width | stride_gate | stride_up | stride_gbias | stride_ubias) >> 31)
    key = (
        _glu_fwd_kernel,
        dev_idx,
        gate.dtype,
        up.dtype,
        gb_buf.dtype,
        ub_buf.dtype,
        eids_buf.dtype,
        width,
        stride_gate,
        stride_up,
        stride_gbias,
        stride_ubias,
        combine.activation,
        combine.clamp_activated,
        combine.up_plus_one,
        has_bias,
    )
    runtime_args = (
        gate,
        up,
        gb_buf,
        ub_buf,
        eids_buf,
        out,
        n_rows,
        width,
        stride_gate,
        stride_up,
        stride_gbias,
        stride_ubias,
        float(combine.alpha),
        float(combine.limit),
    )
    if not try_direct_launch(_glu_fwd_kernel, gx, gy, 1, key, dev_idx, align_or, runtime_args):
        launch_triton_kernel(
            _glu_fwd_kernel,
            (gx, gy),
            key,
            dev_idx,
            align_or,
            runtime_args,
            {
                "ACTIVATION": combine.activation,
                "CLAMP_ACTIVATED": combine.clamp_activated,
                "UP_PLUS_ONE": combine.up_plus_one,
                "HAS_BIAS": has_bias,
                **tile,
            },
        )
    return out


def _glu_backward(
    gate: torch.Tensor,
    up: torch.Tensor,
    grad_out: torch.Tensor,
    dgate: torch.Tensor,
    dup: torch.Tensor,
    combine: GluCombine,
    *,
    gate_bias: torch.Tensor | None = None,
    up_bias: torch.Tensor | None = None,
    eids: torch.Tensor | None = None,
    emit_act_inplace: bool = False,
) -> torch.Tensor:
    n_rows, width = gate.shape
    dout = grad_out.contiguous().view(n_rows, width)
    if n_rows == 0 or width == 0:
        return dout
    has_bias = gate_bias is not None
    gb_buf = gate_bias if has_bias else gate
    ub_buf = up_bias if has_bias else up
    eids_buf = eids if has_bias else gate
    stride_gate, stride_up = gate.stride(0), up.stride(0)
    stride_gbias = gate_bias.stride(0) if has_bias else 0
    stride_ubias = up_bias.stride(0) if has_bias else 0
    stride_dgate, stride_dup = dgate.stride(0), dup.stride(0)
    (gx, gy), tile = _glu_launch(n_rows, width)
    dev_idx = (
        -1
        if gate.device.type != "cuda"
        else (torch.cuda.current_device() if gate.device.index is None else gate.device.index)
    )
    align_or = (
        (
            gate.data_ptr()
            | up.data_ptr()
            | gb_buf.data_ptr()
            | ub_buf.data_ptr()
            | eids_buf.data_ptr()
            | dout.data_ptr()
            | dgate.data_ptr()
            | dup.data_ptr()
        )
        & 15
    ) | ((n_rows | width | stride_gate | stride_up | stride_gbias | stride_ubias | stride_dgate | stride_dup) >> 31)
    key = (
        _glu_bwd_kernel,
        dev_idx,
        gate.dtype,
        up.dtype,
        gb_buf.dtype,
        ub_buf.dtype,
        eids_buf.dtype,
        dout.dtype,
        dgate.dtype,
        dup.dtype,
        width,
        stride_gate,
        stride_up,
        stride_gbias,
        stride_ubias,
        stride_dgate,
        stride_dup,
        combine.activation,
        combine.clamp_activated,
        combine.up_plus_one,
        has_bias,
        emit_act_inplace,
    )
    runtime_args = (
        gate,
        up,
        gb_buf,
        ub_buf,
        eids_buf,
        dout,
        dgate,
        dup,
        n_rows,
        width,
        stride_gate,
        stride_up,
        stride_gbias,
        stride_ubias,
        stride_dgate,
        stride_dup,
        float(combine.alpha),
        float(combine.limit),
    )
    if not try_direct_launch(_glu_bwd_kernel, gx, gy, 1, key, dev_idx, align_or, runtime_args):
        launch_triton_kernel(
            _glu_bwd_kernel,
            (gx, gy),
            key,
            dev_idx,
            align_or,
            runtime_args,
            {
                "ACTIVATION": combine.activation,
                "CLAMP_ACTIVATED": combine.clamp_activated,
                "UP_PLUS_ONE": combine.up_plus_one,
                "HAS_BIAS": has_bias,
                "EMIT_ACT_INPLACE": emit_act_inplace,
                **tile,
            },
        )
    return dout


def _glu_interleaved_forward(
    gate_up: torch.Tensor,
    combine: GluCombine,
    *,
    bias: torch.Tensor | None = None,
    eids: torch.Tensor | None = None,
) -> torch.Tensor:
    n_rows, doubled = gate_up.shape
    if doubled % 2 != 0:
        raise ValueError(f"Interleaved gate_up width must be even, got {doubled}.")
    width = doubled // 2
    out = torch.empty((n_rows, width), device=gate_up.device, dtype=gate_up.dtype)
    if n_rows == 0 or width == 0:
        return out
    has_bias = bias is not None
    bias_buf = bias if has_bias else gate_up
    eids_buf = eids if has_bias else gate_up
    stride_gu = gate_up.stride(0)
    stride_bias = bias.stride(0) if has_bias else 0
    (gx, gy), tile = _glu_launch(n_rows, width, interleaved=True)
    dev_idx = (
        -1
        if gate_up.device.type != "cuda"
        else (torch.cuda.current_device() if gate_up.device.index is None else gate_up.device.index)
    )
    align_or = ((gate_up.data_ptr() | bias_buf.data_ptr() | eids_buf.data_ptr() | out.data_ptr()) & 15) | (
        (n_rows | width | stride_gu | stride_bias) >> 31
    )
    key = (
        _glu_interleaved_fwd_kernel,
        dev_idx,
        gate_up.dtype,
        bias_buf.dtype,
        eids_buf.dtype,
        width,
        stride_gu,
        stride_bias,
        combine.activation,
        combine.clamp_activated,
        combine.up_plus_one,
        has_bias,
    )
    runtime_args = (
        gate_up,
        bias_buf,
        eids_buf,
        out,
        n_rows,
        width,
        stride_gu,
        stride_bias,
        float(combine.alpha),
        float(combine.limit),
    )
    if not try_direct_launch(_glu_interleaved_fwd_kernel, gx, gy, 1, key, dev_idx, align_or, runtime_args):
        launch_triton_kernel(
            _glu_interleaved_fwd_kernel,
            (gx, gy),
            key,
            dev_idx,
            align_or,
            runtime_args,
            {
                "ACTIVATION": combine.activation,
                "CLAMP_ACTIVATED": combine.clamp_activated,
                "UP_PLUS_ONE": combine.up_plus_one,
                "HAS_BIAS": has_bias,
                **tile,
            },
        )
    return out


def _glu_interleaved_backward(
    gate_up: torch.Tensor,
    grad_out: torch.Tensor,
    dgate_up: torch.Tensor,
    combine: GluCombine,
    *,
    bias: torch.Tensor | None = None,
    eids: torch.Tensor | None = None,
    emit_act_inplace: bool = False,
) -> torch.Tensor:
    n_rows, doubled = gate_up.shape
    if doubled % 2 != 0:
        raise ValueError(f"Interleaved gate_up width must be even, got {doubled}.")
    width = doubled // 2
    dout = grad_out.contiguous().view(n_rows, width)
    if n_rows == 0 or width == 0:
        return dout
    has_bias = bias is not None
    bias_buf = bias if has_bias else gate_up
    eids_buf = eids if has_bias else gate_up
    stride_gu = gate_up.stride(0)
    stride_bias = bias.stride(0) if has_bias else 0
    stride_dgu = dgate_up.stride(0)
    (gx, gy), tile = _glu_launch(n_rows, width, interleaved=True)
    dev_idx = (
        -1
        if gate_up.device.type != "cuda"
        else (torch.cuda.current_device() if gate_up.device.index is None else gate_up.device.index)
    )
    align_or = (
        (gate_up.data_ptr() | bias_buf.data_ptr() | eids_buf.data_ptr() | dout.data_ptr() | dgate_up.data_ptr()) & 15
    ) | ((n_rows | width | stride_gu | stride_bias | stride_dgu) >> 31)
    key = (
        _glu_interleaved_bwd_kernel,
        dev_idx,
        gate_up.dtype,
        bias_buf.dtype,
        eids_buf.dtype,
        dout.dtype,
        dgate_up.dtype,
        width,
        stride_gu,
        stride_bias,
        stride_dgu,
        combine.activation,
        combine.clamp_activated,
        combine.up_plus_one,
        has_bias,
        emit_act_inplace,
    )
    runtime_args = (
        gate_up,
        bias_buf,
        eids_buf,
        dout,
        dgate_up,
        n_rows,
        width,
        stride_gu,
        stride_bias,
        stride_dgu,
        float(combine.alpha),
        float(combine.limit),
    )
    if not try_direct_launch(_glu_interleaved_bwd_kernel, gx, gy, 1, key, dev_idx, align_or, runtime_args):
        launch_triton_kernel(
            _glu_interleaved_bwd_kernel,
            (gx, gy),
            key,
            dev_idx,
            align_or,
            runtime_args,
            {
                "ACTIVATION": combine.activation,
                "CLAMP_ACTIVATED": combine.clamp_activated,
                "UP_PLUS_ONE": combine.up_plus_one,
                "HAS_BIAS": has_bias,
                "EMIT_ACT_INPLACE": emit_act_inplace,
                **tile,
            },
        )
    return dout


class _FusedGLU(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        gate: torch.Tensor,
        up: torch.Tensor,
        combine: GluCombine,
        gate_bias: torch.Tensor | None = None,
        up_bias: torch.Tensor | None = None,
        eids: torch.Tensor | None = None,
        offs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if (gate_bias is None) != (up_bias is None):
            raise ValueError("_FusedGLU requires both gate_bias and up_bias or neither.")
        if gate_bias is not None and (eids is None or offs is None):
            raise ValueError("_FusedGLU requires eids and offs when biases are provided.")
        shape = gate.shape
        gate2d, up2d = _as_rows(gate), _as_rows(up)
        gb = gate_bias.contiguous() if gate_bias is not None else None
        ub = up_bias.contiguous() if up_bias is not None else None
        eids_c = eids.contiguous() if eids is not None else None
        ctx.num_inputs = len(ctx.needs_input_grad)
        ctx.has_bias = gb is not None
        ctx.gb_grad = ctx.has_bias and ctx.needs_input_grad[3]
        ctx.ub_grad = ctx.has_bias and ctx.needs_input_grad[4]
        ctx.gb_dtype = gb.dtype if gb is not None else gate.dtype
        ctx.ub_dtype = ub.dtype if ub is not None else up.dtype
        ctx.save_for_backward(gate2d, up2d, gb, ub, eids_c, offs if (ctx.gb_grad or ctx.ub_grad) else None)
        ctx.combine, ctx.shape = combine, shape
        return _glu_forward(gate2d, up2d, combine, gate_bias=gb, up_bias=ub, eids=eids_c).view(shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        gate, up, gb, ub, eids, offs = ctx.saved_tensors
        dgate, dup = (
            torch.empty_like(gate, memory_format=torch.contiguous_format),
            torch.empty_like(up, memory_format=torch.contiguous_format),
        )
        _glu_backward(gate, up, grad_out, dgate, dup, ctx.combine, gate_bias=gb, up_bias=ub, eids=eids)
        dgb = sum_by_expert_offs(dgate, offs, eids=eids, out_dtype=ctx.gb_dtype) if ctx.gb_grad else None
        dub = sum_by_expert_offs(dup, offs, eids=eids, out_dtype=ctx.ub_dtype) if ctx.ub_grad else None
        return (dgate.view(ctx.shape), dup.view(ctx.shape), None, dgb, dub, None, None)[: ctx.num_inputs]


class _FusedPackedGLU(torch.autograd.Function):
    """Over a ``[..., 2M]`` ``[gate | up]`` output, read in place with the gradient written as one buffer, so no
    ``.contiguous()`` copies of the halves and no ``cat`` behind ``chunk``."""

    @staticmethod
    def forward(ctx, gate_up: torch.Tensor, combine: GluCombine) -> torch.Tensor:
        shape = gate_up.shape
        rows2d = _as_rows(gate_up)
        width = shape[-1] // 2
        ctx.save_for_backward(rows2d)
        ctx.combine, ctx.shape = combine, shape
        out = _glu_forward(rows2d[:, :width], rows2d[:, width:], combine)
        return out.view(*shape[:-1], width)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (rows2d,) = ctx.saved_tensors
        width = rows2d.shape[-1] // 2
        grad = torch.empty(rows2d.shape, device=rows2d.device, dtype=rows2d.dtype)
        _glu_backward(rows2d[:, :width], rows2d[:, width:], grad_out, grad[:, :width], grad[:, width:], ctx.combine)
        return grad.view(ctx.shape), None


class _FusedInterleavedGLU(torch.autograd.Function):
    """Over a ``[..., 2M]`` interleaved ``[g0, u0, g1, u1, ...]`` output (with optional per-expert bias), reading and
    writing one contiguous ``[..., 2M]`` buffer without PyTorch stride-2 slicing."""

    @staticmethod
    def forward(
        ctx,
        gate_up: torch.Tensor,
        combine: GluCombine,
        bias: torch.Tensor | None = None,
        eids: torch.Tensor | None = None,
        offs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if bias is not None and (eids is None or offs is None):
            raise ValueError("_FusedInterleavedGLU requires eids and offs when bias is provided.")
        shape = gate_up.shape
        rows2d = _as_rows(gate_up)
        bias_c = bias.contiguous() if bias is not None else None
        eids_c = eids.contiguous() if eids is not None else None
        ctx.num_inputs = len(ctx.needs_input_grad)
        ctx.has_bias = bias_c is not None
        ctx.bias_grad = ctx.has_bias and ctx.needs_input_grad[2]
        ctx.bias_dtype = bias_c.dtype if bias_c is not None else gate_up.dtype
        ctx.save_for_backward(rows2d, bias_c, eids_c, offs if ctx.bias_grad else None)
        ctx.combine, ctx.shape = combine, shape
        out = _glu_interleaved_forward(rows2d, combine, bias=bias_c, eids=eids_c)
        return out.view(*shape[:-1], shape[-1] // 2)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        rows2d, bias, eids, offs = ctx.saved_tensors
        grad = torch.empty(rows2d.shape, device=rows2d.device, dtype=rows2d.dtype)
        _glu_interleaved_backward(rows2d, grad_out, grad, ctx.combine, bias=bias, eids=eids)
        grad_bias = sum_by_expert_offs(grad, offs, eids=eids, out_dtype=ctx.bias_dtype) if ctx.bias_grad else None
        return (grad.view(ctx.shape), None, grad_bias, None, None)[: ctx.num_inputs]


def fused_glu_enabled() -> bool:
    return _FUSED_GLU_ENABLED


@dataclass(frozen=True)
class GluCombine:
    """``alpha`` and ``limit`` are runtime kernel arguments and the rest ``tl.constexpr``, so every layer with one
    combine shares one compilation."""

    activation: int
    alpha: float = 1.0
    limit: float = 0.0
    clamp_activated: bool = False
    up_plus_one: bool = False

    @classmethod
    def silu(cls) -> GluCombine:
        return cls(_SILU)

    @classmethod
    def gelu_tanh(cls) -> GluCombine:
        return cls(_GELU_TANH)

    @classmethod
    def clamped_silu(cls, limit: float, *, clamp_activated: bool = False) -> GluCombine:
        """The gate clamped before SiLU (DeepSeek-V4, GLM-5 Next) or, with ``clamp_activated``, after (Step-3.7)."""
        return cls(_CLAMPED_SILU, limit=float(limit), clamp_activated=clamp_activated)

    @classmethod
    def gptoss(cls, alpha: float, limit: float) -> GluCombine:
        return cls(_CLAMPED_SILU, alpha=float(alpha), limit=float(limit), up_plus_one=True)

    @property
    def name(self) -> str:
        if self.activation != _CLAMPED_SILU:
            return "silu" if self.activation == _SILU else "gelu_tanh"
        if self.up_plus_one:
            return "gptoss"
        return "silu_then_clamp" if self.clamp_activated else "clamped_silu"

    def __call__(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        if gate.is_cuda and fused_glu_enabled():
            return _FusedGLU.apply(gate, up, self)
        return self._eager(gate, up)

    def packed(self, gate_up: torch.Tensor) -> torch.Tensor:
        if gate_up.is_cuda and fused_glu_enabled():
            return _FusedPackedGLU.apply(gate_up, self)
        return self._eager(*gate_up.chunk(2, dim=-1))

    def interleaved(
        self,
        gate_up: torch.Tensor,
        *,
        bias: torch.Tensor | None = None,
        eids: torch.Tensor | None = None,
        offs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """GLU over an interleaved ``[g0, u0, g1, u1, ...]`` projection, optionally fusing per-expert bias."""
        if gate_up.shape[-1] % 2 != 0:
            raise ValueError(f"GluCombine.interleaved expects an even trailing width, got {gate_up.shape[-1]}.")
        if gate_up.is_cuda and fused_glu_enabled():
            return _FusedInterleavedGLU.apply(gate_up, self, bias, eids, offs)
        if bias is not None:
            if eids is None or offs is None:
                raise ValueError("GluCombine.interleaved requires eids and offs when bias is provided.")
            gate_up = gate_up + bias.index_select(0, eids).to(gate_up.dtype)
        return self._eager(gate_up[..., ::2], gate_up[..., 1::2])

    def with_bias(
        self,
        gate: torch.Tensor,
        up: torch.Tensor,
        *,
        gate_bias: torch.Tensor | None = None,
        up_bias: torch.Tensor | None = None,
        eids: torch.Tensor | None = None,
        offs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """GLU over separate ``gate`` and ``up`` projections with optional per-expert biases fused in."""
        if gate_bias is None and up_bias is None:
            return self(gate, up)
        if gate.is_cuda and fused_glu_enabled():
            return _FusedGLU.apply(gate, up, self, gate_bias, up_bias, eids, offs)
        if (gate_bias is None) != (up_bias is None):
            raise ValueError("GluCombine.with_bias requires both gate_bias and up_bias or neither.")
        if eids is None or offs is None:
            raise ValueError("GluCombine.with_bias requires eids and offs when biases are provided.")
        return self._eager(
            gate + gate_bias.index_select(0, eids).to(gate.dtype),
            up + up_bias.index_select(0, eids).to(up.dtype),
        )

    def _eager(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        if self.activation == _SILU:
            return silu_mul_eager(gate, up)
        if self.activation == _GELU_TANH:
            return gelu_tanh_mul_eager(gate, up)
        if self.up_plus_one:
            return gptoss_glu_eager(gate, up, self.alpha, self.limit)
        if self.clamp_activated:
            return silu_then_clamp_mul_eager(gate, up, self.limit)
        return clamped_silu_mul_eager(gate, up, self.limit)


def resolve_fused_glu_mul(act_fn: object) -> GluCombine | None:
    """The fused combine computing ``act_fn(gate) * up``, or None for the eager ``act_fn`` combine."""
    if is_silu_activation(act_fn):
        return GluCombine.silu()
    if is_gelu_tanh_activation(act_fn):
        return GluCombine.gelu_tanh()
    return None


def resolve_clamped_glu_mul(
    act_fn: object, limit: float, *, clamp_activated: bool
) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Fused for a SiLU gate; any other activation runs the same clamps eagerly."""
    if is_silu_activation(act_fn):
        return GluCombine.clamped_silu(limit, clamp_activated=clamp_activated)

    def clamped_glu_mul_eager(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        activated = act_fn(gate).clamp(max=limit) if clamp_activated else act_fn(gate.clamp(max=limit))
        return activated * up.clamp(min=-limit, max=limit)

    return clamped_glu_mul_eager


def as_rows_2d(tensor: torch.Tensor) -> torch.Tensor:
    """View ``tensor`` as a 2-D row-contiguous ``[N, width]`` matrix."""
    return _as_rows(tensor)


def glu_forward(
    gate: torch.Tensor,
    up: torch.Tensor,
    combine: GluCombine,
    *,
    gate_bias: torch.Tensor | None = None,
    up_bias: torch.Tensor | None = None,
    eids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused Triton GLU forward over separate or strided ``[N, width]`` ``gate`` and ``up`` matrices."""
    return _glu_forward(gate, up, combine, gate_bias=gate_bias, up_bias=up_bias, eids=eids)


def glu_backward(
    gate: torch.Tensor,
    up: torch.Tensor,
    grad_out: torch.Tensor,
    dgate: torch.Tensor,
    dup: torch.Tensor,
    combine: GluCombine,
    *,
    gate_bias: torch.Tensor | None = None,
    up_bias: torch.Tensor | None = None,
    eids: torch.Tensor | None = None,
    emit_act_inplace: bool = False,
) -> torch.Tensor:
    """Fused Triton GLU backward, optionally overwriting ``grad_out`` in place with recomputed ``act``."""
    return _glu_backward(
        gate,
        up,
        grad_out,
        dgate,
        dup,
        combine,
        gate_bias=gate_bias,
        up_bias=up_bias,
        eids=eids,
        emit_act_inplace=emit_act_inplace,
    )


def glu_interleaved_forward(
    gate_up: torch.Tensor,
    combine: GluCombine,
    *,
    bias: torch.Tensor | None = None,
    eids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused Triton GLU forward over an interleaved ``[N, 2*width]`` projection."""
    return _glu_interleaved_forward(gate_up, combine, bias=bias, eids=eids)


def glu_interleaved_backward(
    gate_up: torch.Tensor,
    grad_out: torch.Tensor,
    dgate_up: torch.Tensor,
    combine: GluCombine,
    *,
    bias: torch.Tensor | None = None,
    eids: torch.Tensor | None = None,
    emit_act_inplace: bool = False,
) -> torch.Tensor:
    """Fused Triton interleaved GLU backward, optionally overwriting ``grad_out`` in place with recomputed ``act``."""
    return _glu_interleaved_backward(
        gate_up,
        grad_out,
        dgate_up,
        combine,
        bias=bias,
        eids=eids,
        emit_act_inplace=emit_act_inplace,
    )
