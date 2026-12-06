"""AdamW with bf16 master weights and moments (6 B/param), stochastically rounded so a sub-ULP ``lr*step`` update
and the non-negative second moment stay unbiased. The fused step bumps ``_version`` itself, as its Triton stores are
invisible to ATen and the low-precision weight cache keys on the counter."""

import functools
import logging
import math
from collections import defaultdict
from collections.abc import Iterable, Sequence
from typing import Any, NamedTuple

import numpy as np
import torch
import triton
import triton.language as tl
from torch import Tensor

from halo.kernels.triton_launch import launch_triton_kernel
from halo.optimizers.param_groups import decay_groups
from halo.optimizers.step_skip import DeviceStepSkipMixin, write_unless_skipped
from halo.optimizers.stochastic_rounding import (
    SR_BLOCK_SIZE,
    require_param_names,
    sr_first_seed,
    sr_first_seeds_u64,
    sr_param_index,
    sr_round_to_bf16,
    sr_seed_pair,
    sr_step_seed,
    stochastic_round_to_bf16,
)
from halo.runtime.dtensor import to_local
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# Key of this optimizer's rounding noise; Muon keys its own, so the two never share a stream.
_SR_KEY = 0xB165EED
# One thread per Philox lane of four elements, which beats Triton's default 4 warps on a memory-bound step.
_ADAM_NUM_WARPS = SR_BLOCK_SIZE // 4 // 32
# Rows of the int64 index table (_launch_tables): first program, element count, seed, each role's element offset.
_ROW_FIRST_PROGRAM = tl.constexpr(0)
_ROW_NUMEL = tl.constexpr(1)
_ROW_SEED = tl.constexpr(2)
_ROW_P = tl.constexpr(3)
_ROW_GRAD = tl.constexpr(4)
_ROW_EA = tl.constexpr(5)
_ROW_EASQ = tl.constexpr(6)
_ROLE_ROWS = tuple(row.value for row in (_ROW_P, _ROW_GRAD, _ROW_EA, _ROW_EASQ))
_INDEX_ROWS = _ROW_EASQ.value + 1
# Rows of the fp32 scalar table, in _FusedUpdate.hparams order.
_ROW_BETA1 = tl.constexpr(0)
_ROW_BETA2 = tl.constexpr(1)
_ROW_STEP_SIZE = tl.constexpr(2)
_ROW_BC2_SQRT = tl.constexpr(3)
_ROW_EPS = tl.constexpr(4)
_ROW_WD_FACTOR = tl.constexpr(5)
# 1 - beta from the float64 betas, as the eager step and the bias corrections take it: 1 minus the fp32-rounded beta
# is off by that rounding over 1 - beta (1.3e-5 relative at beta2 0.999), which the bias correction does not cancel.
_ROW_ONE_MINUS_BETA1 = tl.constexpr(6)
_ROW_ONE_MINUS_BETA2 = tl.constexpr(7)
# Each program binary-searches its launch's first-program row, one probe per halving: 8 probes at this cap.
_MAX_TENSORS_PER_LAUNCH = 256
# Hopper (H100/H200) and Blackwell (B200/B300/RTX PRO 6000) multi-tensor launch capabilities.
# Elsewhere each launch steps one tensor at TABLE_SIZE 1, which compiles to a lone tensor's per-element code.
_MULTI_TENSOR_LAUNCH_CAPABILITIES = frozenset({(9, 0), (10, 0), (10, 3), (12, 0)})
# A program's lookup and table reads run once for all its blocks (the two 1 - beta reads run per block), so a block
# costs about what a lone launch's program does; more would leave a launch of small tensors too few programs to fill
# the GPU.
_BLOCKS_PER_PROGRAM = 16
# 48 regs/thread fits 5 programs/SM (40 warps/SM on SM90/SM100) without spilling per-tensor scalars to local memory
# (+12.2% HBM bandwidth over 32 regs on H200, bit-identical).
_ADAM_MAX_REGISTERS = 48
# fp32 AdamW holds wider 32-bit vectors plus 4 base pointers; 64 regs fits 4 programs/SM without local-memory spills.
_ADAM_FP32_MAX_REGISTERS = 64
# Triton's launcher specializes an integer argument as divisible when it is a multiple of this, and a pointer
# argument when its address is.
_DIVISIBILITY = tl.constexpr(16)
_DIVISIBILITY_FLAGS = ("NUMEL_DIVISIBLE", "P_ALIGNED", "GRAD_ALIGNED", "EA_ALIGNED", "EASQ_ALIGNED")
_HPARAM_ROWS = _ROW_ONE_MINUS_BETA2.value + 1
_PACKED_INT64_ROWS = _INDEX_ROWS + _HPARAM_ROWS // 2
# Ring of pre-allocated pinned staging buffers so async H2D copies across launches never alias.
_PINNED_RING_SLOTS = 64


@triton.constexpr_function
def _halvings(size: int) -> int:
    return size.bit_length() - 1


@triton.jit
def _program_blocks(
    index_table,
    num_tensors,
    NUMEL_DIVISIBLE: tl.constexpr,
    TABLE_SIZE: tl.constexpr,
    BLOCKS_PER_PROGRAM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """The tensor slot this program steps, its element count and the range ``[first, end)`` of its blocks. The slot is
    binary-searched in the sorted first-program row; a probe past ``num_tensors`` reads the last tensor's entry."""
    pid = tl.program_id(0)
    tensor = 0
    for level in tl.static_range(_halvings(TABLE_SIZE)):
        probe = tl.minimum(tensor + (TABLE_SIZE >> (level + 1)), num_tensors - 1)
        tensor = tl.where(tl.load(index_table + probe) <= pid, probe, tensor)
    n_elements = tl.load(index_table + _ROW_NUMEL * num_tensors + tensor)
    # Hinted on the load, as Triton drops a hint applied to the value this call returns.
    if NUMEL_DIVISIBLE:
        n_elements = tl.multiple_of(n_elements, _DIVISIBILITY)
    first = (pid - tl.load(index_table + tensor)) * BLOCKS_PER_PROGRAM
    return tensor, n_elements, first, tl.minimum(first + BLOCKS_PER_PROGRAM, tl.cdiv(n_elements, BLOCK_SIZE))


@triton.jit(do_not_specialize=["num_tensors"])
def _adam_bf16_sr_kernel(
    p_base,
    grad_base,
    ea_base,
    easq_base,
    index_table,
    hparam_table,
    num_tensors,
    grad_scale_ptr,
    skip_ptr,
    HAS_GRAD_SCALE: tl.constexpr,
    HAS_SKIP: tl.constexpr,
    NUMEL_DIVISIBLE: tl.constexpr,
    P_ALIGNED: tl.constexpr,
    GRAD_ALIGNED: tl.constexpr,
    EA_ALIGNED: tl.constexpr,
    EASQ_ALIGNED: tl.constexpr,
    TABLE_SIZE: tl.constexpr,
    BLOCKS_PER_PROGRAM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Fused Adam step for a group of bf16 params: reads bf16, computes fp32, stochastically rounds the writes.
    A block's index within its tensor keys the noise exactly as a launch over that tensor alone would. The clip scale
    applies as CUDA's ``grad.mul_(scale)`` computes it, scale and product rounded to the gradient's dtype. The
    divisibility flags restore what the table loads hide from the compiler: the per-element code, each element's FMA
    association included, depends on them, so a tensor matches its lone launch bit for bit only under its own flags.
    ``num_tensors`` is unspecialized, so how many tensors a launch steps selects no variant."""
    # One Philox call per lane of four elements: 4 x 32 bits give each element two 16-bit draws (high half for the
    # second moment, low half for the weight). A call per element would make the Philox rounds the bound over memory.
    QUARTER: tl.constexpr = BLOCK_SIZE // 4
    tensor, n_elements, first_block, end_block = _program_blocks(
        index_table, num_tensors, NUMEL_DIVISIBLE, TABLE_SIZE, BLOCKS_PER_PROGRAM, BLOCK_SIZE
    )
    if HAS_SKIP:
        end_block = tl.where(tl.load(skip_ptr), first_block, end_block)
    seed = tl.load(index_table + _ROW_SEED * num_tensors + tensor)
    p_off = tl.load(index_table + _ROW_P * num_tensors + tensor)
    grad_off = tl.load(index_table + _ROW_GRAD * num_tensors + tensor)
    ea_off = tl.load(index_table + _ROW_EA * num_tensors + tensor)
    easq_off = tl.load(index_table + _ROW_EASQ * num_tensors + tensor)
    beta1 = tl.load(hparam_table + _ROW_BETA1 * num_tensors + tensor)
    beta2 = tl.load(hparam_table + _ROW_BETA2 * num_tensors + tensor)
    step_size = tl.load(hparam_table + _ROW_STEP_SIZE * num_tensors + tensor)
    bc2_sqrt = tl.load(hparam_table + _ROW_BC2_SQRT * num_tensors + tensor)
    eps = tl.load(hparam_table + _ROW_EPS * num_tensors + tensor)
    wd_factor = tl.load(hparam_table + _ROW_WD_FACTOR * num_tensors + tensor)
    if P_ALIGNED:
        p_off = tl.multiple_of(p_off, _DIVISIBILITY // p_base.dtype.element_ty.itemsize)
    if GRAD_ALIGNED:
        grad_off = tl.multiple_of(grad_off, _DIVISIBILITY // grad_base.dtype.element_ty.itemsize)
    if EA_ALIGNED:
        ea_off = tl.multiple_of(ea_off, _DIVISIBILITY // ea_base.dtype.element_ty.itemsize)
    if EASQ_ALIGNED:
        easq_off = tl.multiple_of(easq_off, _DIVISIBILITY // easq_base.dtype.element_ty.itemsize)

    for block in range(first_block, end_block):
        lane = tl.arange(0, QUARTER)
        offsets = block * BLOCK_SIZE + (lane[:, None] * 4 + tl.arange(0, 4)[None, :])
        mask = offsets < n_elements

        p = tl.load(p_base + p_off + offsets, mask=mask).to(tl.float32)
        grad_raw = tl.load(grad_base + grad_off + offsets, mask=mask)
        grad = grad_raw.to(tl.float32)
        if HAS_GRAD_SCALE:
            scale = tl.load(grad_scale_ptr).to(grad_raw.dtype).to(tl.float32)
            grad = (grad * scale).to(grad_raw.dtype).to(tl.float32)
        ea = tl.load(ea_base + ea_off + offsets, mask=mask).to(tl.float32)
        easq = tl.load(easq_base + easq_off + offsets, mask=mask).to(tl.float32)

        # Read here: hoisted, they change sm_100/sm_103's f32x2 pairing against the per-parameter kernel.
        one_minus_beta1 = tl.load(hparam_table + _ROW_ONE_MINUS_BETA1 * num_tensors + tensor)
        one_minus_beta2 = tl.load(hparam_table + _ROW_ONE_MINUS_BETA2 * num_tensors + tensor)
        ea = tl.fma(one_minus_beta1, grad, beta1 * ea)
        easq = tl.fma(one_minus_beta2 * grad, grad, beta2 * easq)

        # exp_avg is a signed ~zero-mean EMA, so nearest rounding is already unbiased.
        tl.store(ea_base + ea_off + offsets, ea.to(tl.bfloat16), mask=mask)

        r0, r1, r2, r3 = tl.randint4x(seed, block * QUARTER + lane)
        bits = tl.reshape(tl.join(tl.join(r0, r1), tl.join(r2, r3)), (QUARTER, 4)).to(tl.uint32, bitcast=True)
        easq_noise = (bits >> 16).to(tl.int32)
        rand_noise = (bits & 0xFFFF).to(tl.int32)

        # Near the bf16 underflow floor nearest rounding biases this accumulator, and the step, by tens of percent.
        tl.store(easq_base + easq_off + offsets, sr_round_to_bf16(easq, easq_noise), mask=mask)

        # The weight update reads the un-rounded second moment.
        p = p * wd_factor
        denom = tl.math.sqrt(easq) / bc2_sqrt + eps
        p = p - step_size * ea / denom
        tl.store(p_base + p_off + offsets, sr_round_to_bf16(p, rand_noise), mask=mask)


@triton.jit(do_not_specialize=["num_tensors"])
def _adam_fp32_kernel(
    p_base,
    grad_base,
    ea_base,
    easq_base,
    index_table,
    hparam_table,
    num_tensors,
    grad_scale_ptr,
    skip_ptr,
    HAS_GRAD_SCALE: tl.constexpr,
    HAS_SKIP: tl.constexpr,
    NUMEL_DIVISIBLE: tl.constexpr,
    P_ALIGNED: tl.constexpr,
    GRAD_ALIGNED: tl.constexpr,
    EA_ALIGNED: tl.constexpr,
    EASQ_ALIGNED: tl.constexpr,
    TABLE_SIZE: tl.constexpr,
    BLOCKS_PER_PROGRAM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Fused AdamW step for a group of fp32 params (``fp32_router``, ``fp32_experts``, ``fp32_non_ep_params``),
    matching PyTorch's eager CUDA AdamW rounding (``sqrt_rn``, ``div_rn``, FMA order) and non-finite step skip.
    ``num_tensors`` is unspecialized, so how many tensors a launch steps selects no variant."""
    tensor, n_elements, first_block, end_block = _program_blocks(
        index_table, num_tensors, NUMEL_DIVISIBLE, TABLE_SIZE, BLOCKS_PER_PROGRAM, BLOCK_SIZE
    )
    if HAS_SKIP:
        end_block = tl.where(tl.load(skip_ptr), first_block, end_block)
    p_off = tl.load(index_table + _ROW_P * num_tensors + tensor)
    grad_off = tl.load(index_table + _ROW_GRAD * num_tensors + tensor)
    ea_off = tl.load(index_table + _ROW_EA * num_tensors + tensor)
    easq_off = tl.load(index_table + _ROW_EASQ * num_tensors + tensor)
    beta1 = tl.load(hparam_table + _ROW_BETA1 * num_tensors + tensor)
    beta2 = tl.load(hparam_table + _ROW_BETA2 * num_tensors + tensor)
    step_size = tl.load(hparam_table + _ROW_STEP_SIZE * num_tensors + tensor)
    inv_bc2_sqrt = tl.load(hparam_table + _ROW_BC2_SQRT * num_tensors + tensor)
    eps = tl.load(hparam_table + _ROW_EPS * num_tensors + tensor)
    wd_factor = tl.load(hparam_table + _ROW_WD_FACTOR * num_tensors + tensor)
    one_minus_beta1 = tl.load(hparam_table + _ROW_ONE_MINUS_BETA1 * num_tensors + tensor)
    one_minus_beta2 = tl.load(hparam_table + _ROW_ONE_MINUS_BETA2 * num_tensors + tensor)
    if P_ALIGNED:
        p_off = tl.multiple_of(p_off, _DIVISIBILITY // p_base.dtype.element_ty.itemsize)
    if GRAD_ALIGNED:
        grad_off = tl.multiple_of(grad_off, _DIVISIBILITY // grad_base.dtype.element_ty.itemsize)
    if EA_ALIGNED:
        ea_off = tl.multiple_of(ea_off, _DIVISIBILITY // ea_base.dtype.element_ty.itemsize)
    if EASQ_ALIGNED:
        easq_off = tl.multiple_of(easq_off, _DIVISIBILITY // easq_base.dtype.element_ty.itemsize)
    p_ptr = p_base + p_off
    grad_ptr = grad_base + grad_off
    ea_ptr = ea_base + ea_off
    easq_ptr = easq_base + easq_off
    if HAS_GRAD_SCALE:
        grad_scale = tl.load(grad_scale_ptr).to(grad_base.dtype.element_ty).to(tl.float32)

    for block in range(first_block, end_block):
        offsets = block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements

        grad_raw = tl.load(grad_ptr + offsets, mask=mask)
        grad = grad_raw.to(tl.float32)
        if HAS_GRAD_SCALE:
            grad = (grad * grad_scale).to(grad_raw.dtype).to(tl.float32)
        ea = tl.load(ea_ptr + offsets, mask=mask)
        easq = tl.load(easq_ptr + offsets, mask=mask)

        ea = tl.fma(one_minus_beta1, grad, beta1 * ea)
        easq = tl.fma(one_minus_beta2, grad * grad, beta2 * easq)

        tl.store(ea_ptr + offsets, ea, mask=mask)
        tl.store(easq_ptr + offsets, easq, mask=mask)

        p = tl.load(p_ptr + offsets, mask=mask) * wd_factor
        # Match PyTorch CUDA's scalar division (mul by fp32(1 / bc2_sqrt)); fma(..., 0.0) blocks contraction with + eps.
        denom = tl.fma(tl.math.sqrt_rn(easq), inv_bc2_sqrt, 0.0) + eps
        p = tl.fma(-step_size, tl.math.div_rn(ea, denom), p)
        tl.store(p_ptr + offsets, p, mask=mask)


class _FusedUpdate(NamedTuple):
    param: Tensor
    tensors: tuple[Tensor, Tensor, Tensor, Tensor]  # local p, grad, exp_avg, exp_avg_sq
    hparams: tuple[float, float, float, float, float, float, float, float]  # _ROW_BETA1 .. _ROW_ONE_MINUS_BETA2
    seed: int
    divisible: tuple[bool, bool, bool, bool, bool]  # _divisibility(tensors)

    @property
    def group_key(self) -> tuple:
        """A launch specializes on each role's dtype and device and on the divisibility flags."""
        p, grad, ea, easq = self.tensors
        return (
            (p.device, p.dtype),
            (grad.device, grad.dtype),
            (ea.device, ea.dtype),
            (easq.device, easq.dtype),
            self.divisible,
        )


class _CachedParam(NamedTuple):
    p_local: Tensor
    ea: Tensor
    ea_local: Tensor
    easq: Tensor
    easq_local: Tensor
    numel: int
    p_ptr: int
    ea_ptr: int
    easq_ptr: int
    numel_div: bool
    p_aligned: bool
    ea_aligned: bool
    easq_aligned: bool
    device: torch.device
    p_dev_dtype: tuple[torch.device, torch.dtype]
    ea_dev_dtype: tuple[torch.device, torch.dtype]
    easq_dev_dtype: tuple[torch.device, torch.dtype]
    is_dtensor: bool
    is_fp32: bool
    param_index: int


class _SteadyChunk(NamedTuple):
    """Precomputed steady-state launch layout for one fused multi-tensor chunk."""

    params: tuple[Tensor, ...]
    states: tuple[dict[str, Any], ...]
    cached: tuple[_CachedParam, ...]
    param_indices: tuple[int, ...]
    param_indices_u64: np.ndarray
    hparam_runs: tuple[tuple[dict[str, Any], int, int], ...]
    device: torch.device
    g_device: torch.device
    g_dtype: torch.dtype
    g_elem_size: int
    grad_aligned: bool
    is_fp32: bool
    table_size: int
    num_programs: int
    static_idx: Tensor
    static_idx_np: Any
    static_constexprs: tuple[tuple[str, Any], ...]


class _StepPlan(NamedTuple):
    """Cached per-step dispatch plan bypassing per-parameter grouping once state and layout stabilize."""

    group_lens: tuple[int, ...]
    no_grad: tuple[tuple[Tensor, dict[str, Any]], ...]
    empty_grad: tuple[tuple[Tensor, dict[str, Any], _CachedParam], ...]
    chunks: tuple[_SteadyChunk, ...]
    fused_params: list[Tensor]
    all_states: tuple[dict[str, Any], ...]


class _PinnedTableRing:
    """Reusable packed pinned host + preallocated device staging buffers (index + 16-byte-aligned hparams in one DMA)
    for fused launches."""

    def __init__(self) -> None:
        # +1 int64 slack keeps the float32 hparams slice 16-byte aligned even when n_upd is odd.
        self._buf_len = _PACKED_INT64_ROWS * _MAX_TENSORS_PER_LAUNCH + 1
        self._packed = [
            torch.empty(self._buf_len, dtype=torch.int64, pin_memory=True) for _ in range(_PINNED_RING_SLOTS)
        ]
        self._dev_packed: dict[torch.device, list[Tensor]] = {}
        self._cursor = 0

    def next_buffers(self, device: torch.device) -> tuple[Tensor, Tensor]:
        slot = self._cursor
        self._cursor = (slot + 1) % _PINNED_RING_SLOTS
        dev_ring = self._dev_packed.get(device)
        if dev_ring is None:
            dev_ring = [torch.empty(self._buf_len, dtype=torch.int64, device=device) for _ in range(_PINNED_RING_SLOTS)]
            self._dev_packed[device] = dev_ring
        return self._packed[slot], dev_ring[slot]


def _step_hparams(group: dict, step: int) -> tuple[float, float, float, float, float, float]:
    """In ``_ROW_BETA1 .. _ROW_WD_FACTOR`` order."""
    beta1, beta2 = group["betas"]
    lr = group["lr"]
    step_size = lr / (1.0 - beta1**step)
    bc2_sqrt = math.sqrt(1.0 - beta2**step)
    return beta1, beta2, step_size, bc2_sqrt, group["eps"], 1.0 - lr * group["weight_decay"]


def _flagged_fp32_operands(
    skip: Tensor, dtype: torch.dtype, beta1: float, beta2: float, wd_factor: float, eps: float
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """0-dim operands that let the skip flag ride the update's own ops: a -0.0 gradient, the moment decays, the weight
    decay factor and ``eps``. Unset, each holds its float's value, so the step writes the same bits. Set, the factors
    are one and ``eps`` is infinite: the moments keep their values and the weight update is a signed zero, which keeps
    every weight except a -0.0 one beside a negative (or -0.0) ``exp_avg``, which turns +0.0."""
    factors = tuple(
        torch.full((), value, dtype=dtype, device=skip.device).masked_fill_(skip, identity)
        for value, identity in ((beta1, 1.0), (beta2, 1.0), (wd_factor, 1.0), (eps, math.inf))
    )
    return torch.full((), -0.0, dtype=torch.float32, device=skip.device), *factors


def _divisibility(tensors: Sequence[Tensor]) -> tuple[bool, bool, bool, bool, bool]:
    """What Triton would mark divisible in a launch over ``tensors`` alone: the element count, each tensor's start."""
    p, grad, ea, easq = tensors
    return (
        (p.numel() & 15) == 0,
        (p.data_ptr() & 15) == 0,
        (grad.data_ptr() & 15) == 0,
        (ea.data_ptr() & 15) == 0,
        (easq.data_ptr() & 15) == 0,
    )


def _specialization(divisible: Iterable[tuple[bool, ...]]) -> dict[str, bool]:
    """The flags must agree, as flags other than a tensor's own compile other per-element code for it."""
    distinct = set(divisible)
    if len(distinct) != 1:
        raise ValueError(f"a fused AdamWBF16 launch takes one specialization, got {sorted(distinct)}")
    return dict(zip(_DIVISIBILITY_FLAGS, distinct.pop(), strict=True))


def _fused_update(p: Tensor, name: str, state: dict, group: dict) -> _FusedUpdate:
    tensors = (to_local(p), to_local(p.grad), to_local(state["exp_avg"]), to_local(state["exp_avg_sq"]))
    step = state["step"]
    # The bf16 kernel derives both noise streams from the first seed; fp32 uses no stochastic rounding.
    seed = sr_seed_pair(_SR_KEY, step, sr_param_index(name))[0] if p.dtype == torch.bfloat16 else 0
    beta1, beta2, step_size, bc2_sqrt, eps, wd_factor = _step_hparams(group, step)
    # The fp32 kernel matches PyTorch CUDA's scalar division by multiplying by fp32(1 / bc2_sqrt).
    bc2_term = 1.0 / bc2_sqrt if p.dtype == torch.float32 else bc2_sqrt
    hparams = (beta1, beta2, step_size, bc2_term, eps, wd_factor, 1.0 - beta1, 1.0 - beta2)
    return _FusedUpdate(p, tensors, hparams, seed, _divisibility(tensors))


def _fill_packed_tables(updates: Sequence[_FusedUpdate], packed_buf: Tensor) -> tuple[Tensor, int, int]:
    """Pack index and 16-byte-aligned hparam tables into ``packed_buf`` and return ``(used_slice, hp_start,
    num_programs)``."""
    n_upd = len(updates)
    idx_elems = _INDEX_ROWS * n_upd
    # Pad to an even number of int64s so the float32 hparams view starts at a 16-byte boundary regardless of n_upd
    # parity, preventing Triton from compiling a second unaligned hparam_table variant on odd tensor counts.
    hp_start = (idx_elems + 1) & ~1
    total_elems = hp_start + (_HPARAM_ROWS // 2) * n_upd
    p0, g0, ea0, easq0 = updates[0].tensors
    b_p, b_g, b_ea, b_easq = p0.data_ptr(), g0.data_ptr(), ea0.data_ptr(), easq0.data_ptr()
    s_p, s_g, s_ea, s_easq = p0.element_size(), g0.element_size(), ea0.element_size(), easq0.element_size()
    per_program = SR_BLOCK_SIZE * _BLOCKS_PER_PROGRAM

    idx_np = packed_buf[:idx_elems].view(_INDEX_ROWS, n_upd).numpy()
    hp_np = packed_buf[hp_start:total_elems].view(torch.float32).view(_HPARAM_ROWS, n_upd).numpy()
    num_programs = 0
    for col, update in enumerate(updates):
        p_t, g_t, ea_t, easq_t = update.tensors
        n = p_t.numel()
        p_bo = p_t.data_ptr() - b_p
        g_bo = g_t.data_ptr() - b_g
        ea_bo = ea_t.data_ptr() - b_ea
        easq_bo = easq_t.data_ptr() - b_easq
        if not (
            p_t.is_contiguous()
            and p_bo % s_p == 0
            and g_t.numel() == n
            and g_t.is_contiguous()
            and g_bo % s_g == 0
            and ea_t.numel() == n
            and ea_t.is_contiguous()
            and ea_bo % s_ea == 0
            and easq_t.numel() == n
            and easq_t.is_contiguous()
            and easq_bo % s_easq == 0
        ):
            for tensor, base, size in (
                (p_t, b_p, s_p),
                (g_t, b_g, s_g),
                (ea_t, b_ea, s_ea),
                (easq_t, b_easq, s_easq),
            ):
                byte_offset = tensor.data_ptr() - base
                if tensor.numel() != n or not tensor.is_contiguous() or byte_offset % size:
                    raise ValueError(
                        f"AdamWBF16 steps contiguous, element-aligned local shards: got a {tuple(tensor.shape)} "
                        f"tensor with strides {tensor.stride()} at byte offset {byte_offset} beside a "
                        f"{n}-element parameter"
                    )
        idx_np[0, col] = num_programs
        idx_np[1, col] = n
        idx_np[2, col] = update.seed
        idx_np[3, col] = p_bo // s_p
        idx_np[4, col] = g_bo // s_g
        idx_np[5, col] = ea_bo // s_ea
        idx_np[6, col] = easq_bo // s_easq
        num_programs += (n + per_program - 1) // per_program

    start = 0
    while start < n_upd:
        cur_h = updates[start].hparams
        end = start + 1
        while end < n_upd and updates[end].hparams is cur_h:
            end += 1
        for r in range(_HPARAM_ROWS):
            hp_np[r, start:end] = cur_h[r]
        start = end
    return packed_buf[:total_elems], hp_start, num_programs


def _launch_tables(updates: Sequence[_FusedUpdate]) -> tuple[Tensor, Tensor, int]:
    """The int64 index table, the fp32 scalar table (rounded from Python floats as the launcher rounds a float
    argument) and the total program count. An empty update owns no program."""
    n_upd = len(updates)
    idx_elems = _INDEX_ROWS * n_upd
    hp_start = (idx_elems + 1) & ~1
    packed = torch.empty(hp_start + (_HPARAM_ROWS // 2) * n_upd, dtype=torch.int64)
    _, _, num_programs = _fill_packed_tables(updates, packed)
    return (
        packed[:idx_elems].view(_INDEX_ROWS, n_upd),
        packed[hp_start:].view(torch.float32).view(_HPARAM_ROWS, n_upd),
        num_programs,
    )


def _launch_fused(
    updates: Sequence[_FusedUpdate],
    index: Tensor,
    hparams: Tensor,
    num_programs: int,
    grad_scale: Tensor | None,
    skip: Tensor | None,
    table_size: int,
) -> None:
    if len(updates) > table_size or table_size & (table_size - 1):
        raise ValueError(
            f"a fused AdamWBF16 launch searches a power-of-two table no smaller than its tensors: got a table of "
            f"{table_size} for {len(updates)} tensors"
        )
    p, grad, exp_avg, exp_avg_sq = updates[0].tensors
    kernel = _adam_fp32_kernel if p.dtype == torch.float32 else _adam_bf16_sr_kernel
    spec = _specialization(update.divisible for update in updates)
    constexprs = (
        ("HAS_GRAD_SCALE", grad_scale is not None),
        ("HAS_SKIP", skip is not None),
        ("NUMEL_DIVISIBLE", spec["NUMEL_DIVISIBLE"]),
        ("P_ALIGNED", spec["P_ALIGNED"]),
        ("GRAD_ALIGNED", spec["GRAD_ALIGNED"]),
        ("EA_ALIGNED", spec["EA_ALIGNED"]),
        ("EASQ_ALIGNED", spec["EASQ_ALIGNED"]),
        ("TABLE_SIZE", table_size),
        ("BLOCKS_PER_PROGRAM", _BLOCKS_PER_PROGRAM),
        ("BLOCK_SIZE", SR_BLOCK_SIZE),
    )
    launch_triton_kernel(
        kernel,
        (num_programs,),
        (
            p,
            grad,
            exp_avg,
            exp_avg_sq,
            index,
            hparams,
            len(updates),
            grad_scale if grad_scale is not None else grad,
            skip if skip is not None else grad,
        ),
        constexprs=constexprs,
        num_warps=_ADAM_NUM_WARPS,
        maxnreg=_ADAM_FP32_MAX_REGISTERS if p.dtype == torch.float32 else _ADAM_MAX_REGISTERS,
    )


_ORIG_LAUNCH_FUSED = _launch_fused


def _build_steady_chunk(
    updates: Sequence[_FusedUpdate],
    metas: Sequence[tuple[dict[str, Any], _CachedParam, dict[str, Any]]],
    table_size: int,
) -> _SteadyChunk:
    """Snapshot static per-chunk offsets, program counts, and hparam group runs after a verified cold launch."""
    n_upd = len(updates)
    p0, g0, ea0, easq0 = updates[0].tensors
    b_p, b_ea, b_easq = p0.data_ptr(), ea0.data_ptr(), easq0.data_ptr()
    s_p, s_ea, s_easq = p0.element_size(), ea0.element_size(), easq0.element_size()
    per_program = SR_BLOCK_SIZE * _BLOCKS_PER_PROGRAM

    static_idx = torch.zeros((_INDEX_ROWS, n_upd), dtype=torch.int64)
    static_idx_np = static_idx.numpy()
    num_programs = 0
    for col, (_, cached, _) in enumerate(metas):
        n = cached.numel
        static_idx_np[0, col] = num_programs
        static_idx_np[1, col] = n
        static_idx_np[3, col] = (cached.p_ptr - b_p) // s_p
        static_idx_np[5, col] = (cached.ea_ptr - b_ea) // s_ea
        static_idx_np[6, col] = (cached.easq_ptr - b_easq) // s_easq
        num_programs += (n + per_program - 1) // per_program

    runs: list[tuple[dict[str, Any], int, int]] = []
    start = 0
    while start < n_upd:
        cur_group = metas[start][2]
        end = start + 1
        while end < n_upd and metas[end][2] is cur_group:
            end += 1
        runs.append((cur_group, start, end))
        start = end

    spec = _specialization(update.divisible for update in updates)
    static_constexprs = (
        ("NUMEL_DIVISIBLE", spec["NUMEL_DIVISIBLE"]),
        ("P_ALIGNED", spec["P_ALIGNED"]),
        ("GRAD_ALIGNED", spec["GRAD_ALIGNED"]),
        ("EA_ALIGNED", spec["EA_ALIGNED"]),
        ("EASQ_ALIGNED", spec["EASQ_ALIGNED"]),
        ("TABLE_SIZE", table_size),
        ("BLOCKS_PER_PROGRAM", _BLOCKS_PER_PROGRAM),
        ("BLOCK_SIZE", SR_BLOCK_SIZE),
    )
    param_indices = tuple(m[1].param_index for m in metas)
    return _SteadyChunk(
        params=tuple(u.param for u in updates),
        states=tuple(m[0] for m in metas),
        cached=tuple(m[1] for m in metas),
        param_indices=param_indices,
        param_indices_u64=np.array(param_indices, dtype=np.uint64),
        hparam_runs=tuple(runs),
        device=p0.device,
        g_device=g0.device,
        g_dtype=g0.dtype,
        g_elem_size=g0.element_size(),
        grad_aligned=spec["GRAD_ALIGNED"],
        is_fp32=p0.dtype == torch.float32,
        table_size=table_size,
        num_programs=num_programs,
        static_idx=static_idx,
        static_idx_np=static_idx_np,
        static_constexprs=static_constexprs,
    )


def _fill_steady_tables(
    chunk: _SteadyChunk,
    g_offsets: list[int],
    step_seeds: dict[int, int],
    packed_buf: Tensor,
) -> tuple[Tensor, int]:
    """Copy static offsets and write per-step grad offsets, seeds, and group hparams into ``packed_buf``."""
    n_upd = len(chunk.params)
    idx_elems = _INDEX_ROWS * n_upd
    hp_start = (idx_elems + 1) & ~1
    total_elems = hp_start + (_HPARAM_ROWS // 2) * n_upd

    idx_np = packed_buf[:idx_elems].view(_INDEX_ROWS, n_upd).numpy()
    idx_np[:] = chunk.static_idx_np
    idx_np[4, :] = g_offsets

    states = chunk.states
    step0 = states[0]["step"]
    all_same_step = all(st["step"] == step0 for st in states)
    if not chunk.is_fp32:
        if all_same_step:
            step_seed = step_seeds.get(step0)
            if step_seed is None:
                step_seed = sr_step_seed(_SR_KEY, step0)
                step_seeds[step0] = step_seed
            idx_np[2, :] = sr_first_seeds_u64(step_seed, chunk.param_indices_u64)
        else:
            seeds = []
            for st, pi in zip(states, chunk.param_indices, strict=True):
                st_step = st["step"]
                step_seed = step_seeds.get(st_step)
                if step_seed is None:
                    step_seed = sr_step_seed(_SR_KEY, st_step)
                    step_seeds[st_step] = step_seed
                seeds.append(sr_first_seed(step_seed, pi))
            idx_np[2, :] = seeds

    hp_np = packed_buf[hp_start:total_elems].view(torch.float32).view(_HPARAM_ROWS, n_upd).numpy()
    for group, start, end in chunk.hparam_runs:
        run_step = step0 if all_same_step else states[start]["step"]
        if all_same_step or all(states[col]["step"] == run_step for col in range(start + 1, end)):
            beta1, beta2, step_size, bc2_sqrt, eps, wd_factor = _step_hparams(group, run_step)
            bc2_term = 1.0 / bc2_sqrt if chunk.is_fp32 else bc2_sqrt
            hparams = (beta1, beta2, step_size, bc2_term, eps, wd_factor, 1.0 - beta1, 1.0 - beta2)
            for r in range(_HPARAM_ROWS):
                hp_np[r, start:end] = hparams[r]
        else:
            run_cache: dict[int, tuple[float, ...]] = {}
            for col in range(start, end):
                st_step = states[col]["step"]
                hparams = run_cache.get(st_step)
                if hparams is None:
                    beta1, beta2, step_size, bc2_sqrt, eps, wd_factor = _step_hparams(group, st_step)
                    bc2_term = 1.0 / bc2_sqrt if chunk.is_fp32 else bc2_sqrt
                    hparams = (beta1, beta2, step_size, bc2_term, eps, wd_factor, 1.0 - beta1, 1.0 - beta2)
                    run_cache[st_step] = hparams
                for r in range(_HPARAM_ROWS):
                    hp_np[r, col] = hparams[r]
    return packed_buf[:total_elems], hp_start


def _launch_steady_chunk(
    chunk: _SteadyChunk,
    g0: Tensor,
    g_offsets: list[int],
    step_seeds: dict[int, int],
    grad_scale: Tensor | None,
    skip: Tensor | None,
    table_ring: _PinnedTableRing | None,
) -> None:
    """Stage dynamic grad offsets, seeds, and hparams for ``chunk`` and launch its fused kernel."""
    n_upd = len(chunk.params)
    idx_elems = _INDEX_ROWS * n_upd
    device = chunk.device
    if device.type == "cuda" and table_ring is not None and n_upd <= _MAX_TENSORS_PER_LAUNCH:
        host_buf, dev_slot = table_ring.next_buffers(device)
        used_buf, hp_start = _fill_steady_tables(chunk, g_offsets, step_seeds, host_buf)
        dev_buf = dev_slot[: used_buf.numel()]
        dev_buf.copy_(used_buf, non_blocking=True)
        index = dev_buf[:idx_elems].view(_INDEX_ROWS, n_upd)
        hparams = dev_buf[hp_start:].view(torch.float32).view(_HPARAM_ROWS, n_upd)
    else:
        hp_start = (idx_elems + 1) & ~1
        packed = torch.empty(hp_start + (_HPARAM_ROWS // 2) * n_upd, dtype=torch.int64)
        _, hp_start = _fill_steady_tables(chunk, g_offsets, step_seeds, packed)
        index = packed[:idx_elems].view(_INDEX_ROWS, n_upd).pin_memory().to(device, non_blocking=True)
        hparams = (
            packed[hp_start:]
            .view(torch.float32)
            .view(_HPARAM_ROWS, n_upd)
            .pin_memory()
            .to(device, non_blocking=True)
        )

    c0 = chunk.cached[0]
    kernel = _adam_fp32_kernel if chunk.is_fp32 else _adam_bf16_sr_kernel
    constexprs = (
        ("HAS_GRAD_SCALE", grad_scale is not None),
        ("HAS_SKIP", skip is not None),
        *chunk.static_constexprs,
    )
    launch_triton_kernel(
        kernel,
        (chunk.num_programs,),
        (
            c0.p_local,
            g0,
            c0.ea_local,
            c0.easq_local,
            index,
            hparams,
            n_upd,
            grad_scale if grad_scale is not None else g0,
            skip if skip is not None else g0,
        ),
        constexprs=constexprs,
        num_warps=_ADAM_NUM_WARPS,
        maxnreg=_ADAM_FP32_MAX_REGISTERS if chunk.is_fp32 else _ADAM_MAX_REGISTERS,
    )


@functools.cache
def _tensors_per_launch(device: torch.device) -> int:
    if torch.cuda.get_device_capability(device) in _MULTI_TENSOR_LAUNCH_CAPABILITIES:
        return _MAX_TENSORS_PER_LAUNCH
    return 1


def _fused_adam_bf16_step(
    updates: Sequence[_FusedUpdate],
    grad_scale: Tensor | None,
    skip: Tensor | None,
    table_ring: _PinnedTableRing | None = None,
) -> None:
    """Step non-empty ``updates``, at most :func:`_tensors_per_launch` sharing a group key, in one kernel launch."""
    device = updates[0].tensors[0].device
    n_upd = len(updates)
    if device.type == "cuda" and table_ring is not None and n_upd <= _MAX_TENSORS_PER_LAUNCH:
        host_buf, dev_slot = table_ring.next_buffers(device)
        used_buf, hp_start, num_programs = _fill_packed_tables(updates, host_buf)
        dev_buf = dev_slot[: used_buf.numel()]
        dev_buf.copy_(used_buf, non_blocking=True)
        idx_elems = _INDEX_ROWS * n_upd
        index = dev_buf[:idx_elems].view(_INDEX_ROWS, n_upd)
        hparams = dev_buf[hp_start:].view(torch.float32).view(_HPARAM_ROWS, n_upd)
    else:
        index, hparams, num_programs = _launch_tables(updates)
        # A pageable copy would synchronize the stream at the step's head.
        index = index.pin_memory().to(device, non_blocking=True)
        hparams = hparams.pin_memory().to(device, non_blocking=True)
    _launch_fused(updates, index, hparams, num_programs, grad_scale, skip, _tensors_per_launch(device))


def _scaled_grad(grad: Tensor, grad_scale: Tensor | None) -> Tensor:
    return grad if grad_scale is None else grad * grad_scale


def _eager_adam_bf16_step(
    p: Tensor,
    grad: Tensor,
    exp_avg: Tensor,
    exp_avg_sq: Tensor,
    step_size: float,
    bc2_sqrt: float,
    eps: float,
    wd_factor: float,
    beta1: float,
    beta2: float,
    sr_seeds: tuple[int, int],
    grad_scale: Tensor | None = None,
    skip: Tensor | None = None,
):
    """Eager Adam step for one bf16 parameter, seeding its two SR writes with ``sr_seeds``."""
    easq_seed, weight_seed = sr_seeds
    p_data = to_local(p).detach()
    grad_fp32 = _scaled_grad(to_local(grad), grad_scale).float()
    exp_avg = to_local(exp_avg)
    exp_avg_sq = to_local(exp_avg_sq)

    # In fp32, as in the kernel, since in-place bf16 ops would lose small gradients.
    ea_fp32 = exp_avg.float()
    ea_fp32.mul_(beta1).add_(grad_fp32, alpha=1.0 - beta1)
    write_unless_skipped(exp_avg, ea_fp32.bfloat16(), skip)

    easq_fp32 = exp_avg_sq.float()
    easq_fp32.mul_(beta2).addcmul_(grad_fp32, grad_fp32, value=1.0 - beta2)

    # sqrt() stays out of place, as the SR store below reads the un-rounded second moment.
    p_fp32 = p_data.float() * wd_factor
    denom = easq_fp32.sqrt().div_(bc2_sqrt).add_(eps)
    p_fp32.addcdiv_(ea_fp32, denom, value=-step_size)
    del denom

    write_unless_skipped(exp_avg_sq, stochastic_round_to_bf16(easq_fp32, seed=easq_seed), skip)
    write_unless_skipped(p_data, stochastic_round_to_bf16(p_fp32, seed=weight_seed), skip)
    # A DTensor's copy_ bumps only the local shard's counter, not the wrapper's cached_fake_quant reads.
    torch.autograd.graph.increment_version(p)


class AdamWBF16(DeviceStepSkipMixin, torch.optim.Optimizer):
    """bf16 and fp32 params take fused multi-tensor Triton steps on CUDA (eager with ``use_triton=False`` or off CUDA),
    many per launch on Hopper/Blackwell and one elsewhere."""

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        use_triton: bool = True,
    ):
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon: {eps}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta1: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta2: {betas[1]}")

        super().__init__(params, {"lr": lr, "betas": betas, "eps": eps, "weight_decay": weight_decay})
        require_param_names(self.param_groups, type(self).__name__)
        self._use_triton = use_triton
        self._grad_scale: Tensor | None = None
        self._param_cache: dict[int, _CachedParam] = {}
        self._table_ring: _PinnedTableRing | None = None
        self._step_plan: _StepPlan | None = None

    def add_param_group(self, param_group: dict[str, Any]) -> None:
        super().add_param_group(param_group)
        self._step_plan = None

    def defer_grad_scale(self, scale: Tensor) -> None:
        """Multiply every gradient by ``scale`` (a device fp32 scalar) once, inside the next :meth:`step`. Each is
        scaled exactly as ``grad.mul_(scale)`` would, product rounded to its dtype, so the step matches clip-then-step
        bit for bit and bf16 rounding absorbs the coefficient's last-bit run-to-run noise as the in-place clip does."""
        self._grad_scale = scale.detach().to(dtype=torch.float32).reshape(())

    def zero_grad(self, set_to_none: bool = True) -> None:
        # A scale deferred for gradients that are being discarded must not reach the next step's.
        self._grad_scale = None
        super().zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        grad_scale, self._grad_scale = self._grad_scale, None
        skip = self._take_step_skip(self.param_groups)
        plan = self._step_plan
        if plan is not None and self._use_triton and _launch_fused is _ORIG_LAUNCH_FUSED:
            if self._try_steady_step(plan, grad_scale, skip):
                return loss
            self._step_plan = None

        # A full launch goes out at once, so the GPU starts on it while the host builds the rest.
        pending: dict[tuple, list[_FusedUpdate]] = defaultdict(list)
        pending_meta: dict[tuple, list[tuple[dict[str, Any], _CachedParam, dict[str, Any]]]] = defaultdict(list)
        fused_params = []
        param_cache = self._param_cache
        step_seeds: dict[int, int] = {}
        launch_caps: dict[torch.device, int] = {}
        table_ring = self._table_ring
        can_plan = self._use_triton and _launch_fused is _ORIG_LAUNCH_FUSED
        no_grad: list[tuple[Tensor, dict[str, Any]]] = []
        empty_grad: list[tuple[Tensor, dict[str, Any], _CachedParam]] = []
        all_states: list[dict[str, Any]] = []
        steady_chunks: list[_SteadyChunk] = []
        for group in self.param_groups:
            # They carry the group's hyperparameters, so they live per group (and dtype).
            flagged_operands: dict[torch.dtype, tuple[Tensor, ...]] = {}
            group_hparams: dict[tuple[int, bool], tuple[float, ...]] = {}
            for p, name in zip(group["params"], group["param_names"], strict=True):
                # A param with no grad counts too, so replicas whose grad presence differs agree on its seed's step.
                state = self.state[p]
                if not state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)
                step = state["step"] + 1
                state["step"] = step
                all_states.append(state)
                grad = p.grad
                if grad is None:
                    no_grad.append((p, state))
                    continue

                p_dtype = p.dtype
                if (p_dtype is torch.bfloat16 or p_dtype is torch.float32) and self._use_triton and p.is_cuda:
                    fused_params.append(p)
                    ea = state["exp_avg"]
                    easq = state["exp_avg_sq"]
                    pid_key = id(p)
                    cached = param_cache.get(pid_key)
                    if (
                        cached is None
                        or cached.ea is not ea
                        or cached.easq is not easq
                        or cached.p_local.data_ptr() != cached.p_ptr
                        or (cached.is_dtensor and p._local_tensor is not cached.p_local)
                    ):
                        p_local = to_local(p)
                        ea_local = to_local(ea)
                        easq_local = to_local(easq)
                        numel = p_local.numel()
                        p_ptr = p_local.data_ptr()
                        ea_ptr = ea_local.data_ptr()
                        easq_ptr = easq_local.data_ptr()
                        dev = p_local.device
                        cached = _CachedParam(
                            p_local,
                            ea,
                            ea_local,
                            easq,
                            easq_local,
                            numel,
                            p_ptr,
                            ea_ptr,
                            easq_ptr,
                            (numel & 15) == 0,
                            (p_ptr & 15) == 0,
                            (ea_ptr & 15) == 0,
                            (easq_ptr & 15) == 0,
                            dev,
                            (dev, p_local.dtype),
                            (ea_local.device, ea_local.dtype),
                            (easq_local.device, easq_local.dtype),
                            p_local is not p,
                            p_dtype is torch.float32,
                            sr_param_index(name),
                        )
                        param_cache[pid_key] = cached
                    if not cached.numel:
                        empty_grad.append((p, state, cached))
                        continue
                    g_local = getattr(grad, "_local_tensor", grad) if cached.is_dtensor else grad
                    g_ptr = g_local.data_ptr()
                    divisible = (
                        cached.numel_div,
                        cached.p_aligned,
                        (g_ptr & 15) == 0,
                        cached.ea_aligned,
                        cached.easq_aligned,
                    )
                    hp_key = (step, cached.is_fp32)
                    hparams = group_hparams.get(hp_key)
                    if hparams is None:
                        beta1, beta2, step_size, bc2_sqrt, eps, wd_factor = _step_hparams(group, step)
                        bc2_term = 1.0 / bc2_sqrt if cached.is_fp32 else bc2_sqrt
                        hparams = (beta1, beta2, step_size, bc2_term, eps, wd_factor, 1.0 - beta1, 1.0 - beta2)
                        group_hparams[hp_key] = hparams
                    if cached.is_fp32:
                        seed = 0
                    else:
                        step_seed = step_seeds.get(step)
                        if step_seed is None:
                            step_seed = sr_step_seed(_SR_KEY, step)
                            step_seeds[step] = step_seed
                        seed = sr_first_seed(step_seed, cached.param_index)
                    update = _FusedUpdate(
                        p, (cached.p_local, g_local, cached.ea_local, cached.easq_local), hparams, seed, divisible
                    )
                    gkey = (
                        cached.p_dev_dtype,
                        (g_local.device, g_local.dtype),
                        cached.ea_dev_dtype,
                        cached.easq_dev_dtype,
                        divisible,
                    )
                    launch = pending[gkey]
                    launch.append(update)
                    if can_plan:
                        pending_meta[gkey].append((state, cached, group))
                    cap = launch_caps.get(cached.device)
                    if cap is None:
                        cap = _tensors_per_launch(cached.device)
                        launch_caps[cached.device] = cap
                    if len(launch) == cap:
                        if table_ring is None and cached.device.type == "cuda":
                            table_ring = self._table_ring = _PinnedTableRing()
                        _fused_adam_bf16_step(launch, grad_scale, skip, table_ring)
                        if can_plan:
                            steady_chunks.append(_build_steady_chunk(launch, pending_meta[gkey], cap))
                            pending_meta[gkey].clear()
                        launch.clear()
                    continue
                can_plan = False
                beta1, beta2, step_size, bc2_sqrt, eps, wd_factor = _step_hparams(group, state["step"])
                if p.dtype == torch.bfloat16:
                    _eager_adam_bf16_step(
                        p,
                        p.grad,
                        state["exp_avg"],
                        state["exp_avg_sq"],
                        step_size,
                        bc2_sqrt,
                        eps,
                        wd_factor,
                        beta1,
                        beta2,
                        sr_seed_pair(_SR_KEY, state["step"], sr_param_index(name)),
                        grad_scale,
                        skip,
                    )
                    continue

                # _foreach_* cannot mix FSDP2 DTensor params with plain tensors. All four tensors share one sharding,
                # so the pointwise update on local shards writes through.
                p_data = to_local(p).detach()
                exp_avg = to_local(state["exp_avg"])
                exp_avg_sq = to_local(state["exp_avg_sq"])
                grad_fp32 = _scaled_grad(to_local(p.grad), grad_scale).float()
                ea_decay, easq_decay, p_decay, denom_eps = beta1, beta2, wd_factor, eps
                if skip is not None:
                    if p_data.dtype not in flagged_operands:
                        flagged_operands[p_data.dtype] = _flagged_fp32_operands(
                            skip, p_data.dtype, beta1, beta2, wd_factor, eps
                        )
                    skipped_grad, ea_decay, easq_decay, p_decay, denom_eps = flagged_operands[p_data.dtype]
                    # A select, as a non-finite gradient survives multiplication by zero.
                    grad_fp32 = torch.where(skip, skipped_grad, grad_fp32)
                exp_avg.mul_(ea_decay).add_(grad_fp32, alpha=1.0 - beta1)
                exp_avg_sq.mul_(easq_decay).addcmul_(grad_fp32, grad_fp32, value=1.0 - beta2)
                if group["weight_decay"] != 0.0:
                    p_data.mul_(p_decay)
                denom = (exp_avg_sq.sqrt() / bc2_sqrt).add_(denom_eps)
                p_data.addcdiv_(exp_avg, denom, value=-step_size)

        for gkey, launch in pending.items():
            if launch:
                dev = launch[0].tensors[0].device
                if table_ring is None and dev.type == "cuda":
                    table_ring = self._table_ring = _PinnedTableRing()
                _fused_adam_bf16_step(launch, grad_scale, skip, table_ring)
                if can_plan:
                    steady_chunks.append(_build_steady_chunk(launch, pending_meta[gkey], _tensors_per_launch(dev)))
        if fused_params:
            torch.autograd.graph.increment_version(fused_params)
        if can_plan and steady_chunks:
            self._step_plan = _StepPlan(
                group_lens=tuple(len(g["params"]) for g in self.param_groups),
                no_grad=tuple(no_grad),
                empty_grad=tuple(empty_grad),
                chunks=tuple(steady_chunks),
                fused_params=fused_params,
                all_states=tuple(all_states),
            )
        return loss

    def zero_grad(self, set_to_none: bool = True) -> None:
        if not set_to_none:
            super().zero_grad(set_to_none=False)
            return
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is not None:
                    p.grad = None

    def settle_step(self, skipped: bool) -> None:
        super().settle_step(skipped)
        if skipped:
            self._param_cache.clear()
            self._step_plan = None

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        super().load_state_dict(state_dict)
        self._param_cache.clear()
        self._step_plan = None

    def _try_steady_step(self, plan: _StepPlan, grad_scale: Tensor | None, skip: Tensor | None) -> bool:
        """Validate ``plan`` before mutating any state; on match, advance steps and dispatch every chunk."""
        if len(self.param_groups) != len(plan.group_lens):
            return False
        for group, expected_len in zip(self.param_groups, plan.group_lens, strict=True):
            if len(group["params"]) != expected_len:
                return False
        state_map = self.state
        for p, st in plan.no_grad:
            if p.grad is not None or state_map.get(p) is not st:
                return False
        for p, st, cached in plan.empty_grad:
            if (
                p.grad is None
                or state_map.get(p) is not st
                or cached.p_local.numel() != 0
                or (cached.is_dtensor and p._local_tensor is not cached.p_local)
            ):
                return False

        staged: list[tuple[_SteadyChunk, Tensor, list[int]]] = []
        for chunk in plan.chunks:
            if _tensors_per_launch(chunk.device) != chunk.table_size:
                return False
            g_device = chunk.g_device
            g_dtype = chunk.g_dtype
            g_elem_size = chunk.g_elem_size
            grad_aligned = chunk.grad_aligned
            g0: Tensor | None = None
            g_base_ptr = 0
            g_offsets: list[int] = []
            for p, st, cached in zip(chunk.params, chunk.states, chunk.cached, strict=True):
                grad = p.grad
                if (
                    grad is None
                    or state_map.get(p) is not st
                    or cached.p_local.data_ptr() != cached.p_ptr
                    or (cached.is_dtensor and p._local_tensor is not cached.p_local)
                    or st.get("exp_avg") is not cached.ea
                    or st.get("exp_avg_sq") is not cached.easq
                    or cached.ea_local.data_ptr() != cached.ea_ptr
                    or cached.easq_local.data_ptr() != cached.easq_ptr
                ):
                    return False
                g_local = getattr(grad, "_local_tensor", grad) if cached.is_dtensor else grad
                if (
                    g_local.device != g_device
                    or g_local.dtype != g_dtype
                    or g_local.numel() != cached.numel
                    or not g_local.is_contiguous()
                ):
                    return False
                g_ptr = g_local.data_ptr()
                if ((g_ptr & 15) == 0) != grad_aligned:
                    return False
                if g0 is None:
                    g0 = g_local
                    g_base_ptr = g_ptr
                    g_offsets.append(0)
                else:
                    g_bo = g_ptr - g_base_ptr
                    if g_bo % g_elem_size != 0:
                        return False
                    g_offsets.append(g_bo // g_elem_size)
            assert g0 is not None
            staged.append((chunk, g0, g_offsets))

        for st in plan.all_states:
            st["step"] += 1
        table_ring = self._table_ring
        step_seeds: dict[int, int] = {}
        for chunk, g0, g_offsets in staged:
            if table_ring is None and chunk.device.type == "cuda":
                table_ring = self._table_ring = _PinnedTableRing()
            _launch_steady_chunk(chunk, g0, g_offsets, step_seeds, grad_scale, skip, table_ring)
        if plan.fused_params:
            torch.autograd.graph.increment_version(plan.fused_params)
        return True


def adamw_bf16_optimizer_from_args(model: torch.nn.Module, args: Any, decay_parameters: Sequence[str]):
    # Two groups even when one is empty, as the count defines the index space of a saved state dict.
    grouped = decay_groups(model.named_parameters(), decay_parameters, args.weight_decay, keep_empty=True)
    optimizer = AdamWBF16(
        grouped,
        lr=args.learning_rate,
        betas=(args.adam_beta1, args.adam_beta2),
        eps=args.adam_epsilon,
        weight_decay=args.weight_decay,
    )
    if is_global_main_process():
        bf16_params = [p for g in grouped for p in g["params"] if p.dtype == torch.bfloat16]
        fp32_params = [p for g in grouped for p in g["params"] if p.dtype == torch.float32]
        bf16_count = sum(p.numel() for p in bf16_params)
        fp32_count = sum(p.numel() for p in fp32_params)
        bf16_device = next((p.device for p in bf16_params if p.is_cuda), None)
        fp32_device = next((p.device for p in fp32_params if p.is_cuda), None)
        bf16_step = (
            "eager step"
            if bf16_device is None
            else f"fused Triton step, up to {_tensors_per_launch(bf16_device)} per launch"
        )
        fp32_step = (
            "standard"
            if fp32_device is None
            else f"fused Triton step, up to {_tensors_per_launch(fp32_device)} per launch"
        )
        logger.info(
            f"✓ AdamWBF16 optimizer: {bf16_count / 1e6:.1f}M bf16 params (SR, {bf16_step}), "
            f"{fp32_count / 1e6:.1f}M fp32 params ({fp32_step})"
        )
    return optimizer
