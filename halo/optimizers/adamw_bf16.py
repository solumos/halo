"""AdamW with bf16 master weights and moments (6 B/param), stochastically rounded so a sub-ULP ``lr*step`` update
and the non-negative second moment stay unbiased. The fused step bumps ``_version`` itself, as its Triton stores are
invisible to ATen and the low-precision weight cache keys on the counter."""

import functools
import logging
import math
import weakref
from collections import defaultdict
from collections.abc import Iterable, Sequence
from typing import Any, NamedTuple

import numpy as np
import torch
import triton
import triton.language as tl
from torch import Tensor
from torch.distributed.tensor import DTensor

from halo.kernels.triton_launch import launch_triton_kernel, try_direct_launch
from halo.models.attention.backend_setup import record_replay_optimizer_step
from halo.optimizers.param_groups import decay_groups
from halo.optimizers.step_skip import DeviceStepSkipMixin, write_unless_skipped
from halo.optimizers.stochastic_rounding import (
    SR_BLOCK_SIZE,
    require_param_names,
    sr_first_seed,
    sr_first_seeds,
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
# Each program binary-searches its launch's first-program row, one probe per halving: 10 probes at this cap so
# 500–600-tensor bf16 models (e.g. Gemma 4 DTensors, LoRA) finish in a single Triton launch and H2D copy.
_MAX_TENSORS_PER_LAUNCH = 1024
# FP32 launches pack up to 1024 tensors (10 binary-search probes) so 650-param fp32 models finish in one launch.
_MAX_FP32_TENSORS_PER_LAUNCH = 1024
_MAX_RING_TENSORS = max(_MAX_TENSORS_PER_LAUNCH, _MAX_FP32_TENSORS_PER_LAUNCH)
# Hopper (H100/H200) and Blackwell (B200/B300/RTX PRO 6000) multi-tensor launch capabilities.
# Elsewhere each launch steps one tensor at TABLE_SIZE 1, which compiles to a lone tensor's per-element code.
_MULTI_TENSOR_LAUNCH_CAPABILITIES = frozenset({(9, 0), (10, 0), (10, 3), (12, 0)})
# A program's lookup and table reads run once for all its blocks (the two 1 - beta reads run per block), so a block
# costs about what a lone launch's program does; more would leave a launch of small tensors too few programs to fill
# the GPU.
_BLOCKS_PER_PROGRAM = 16
# FP32 params use 4 blocks/program (4096 elems = 112 KiB/CTA) for 4x more CTAs on small norms/routers and 4x less tail.
_ADAM_FP32_BLOCKS_PER_PROGRAM = 4
# 48 regs/thread fits 5 programs/SM (40 warps/SM on SM90/SM100) without spilling per-tensor scalars to local memory.
_ADAM_MAX_REGISTERS = 48
# fp32 AdamW holds wider 32-bit vectors plus 4 base pointers; 4 warps (8 elems/thread = 2x v4.b32) at 64 regs fits
# 8 programs/SM without local-memory spills and hides HBM latency across 4 independent loads.
_ADAM_FP32_NUM_WARPS = 4
_ADAM_FP32_MAX_REGISTERS = 64
# Triton's launcher specializes an integer argument as divisible when it is a multiple of this, and a pointer
# argument when its address is.
_DIVISIBILITY = tl.constexpr(16)
_DIVISIBILITY_FLAGS = ("NUMEL_DIVISIBLE", "P_ALIGNED", "GRAD_ALIGNED", "EA_ALIGNED", "EASQ_ALIGNED")
_HPARAM_ROWS = _ROW_ONE_MINUS_BETA2.value + 1
_PACKED_INT64_ROWS = _INDEX_ROWS + _HPARAM_ROWS // 2
# Ring of pre-allocated pinned staging buffers so async H2D copies across launches never alias.
_PINNED_RING_SLOTS = 32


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
    HAS_WEIGHT_DECAY: tl.constexpr = True,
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
    if HAS_WEIGHT_DECAY:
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

        p = tl.load(p_base + p_off + offsets, mask=mask, eviction_policy="evict_first").to(tl.float32)
        grad_raw = tl.load(grad_base + grad_off + offsets, mask=mask, eviction_policy="evict_first")
        grad = grad_raw.to(tl.float32)
        if HAS_GRAD_SCALE:
            scale = tl.load(grad_scale_ptr).to(grad_raw.dtype).to(tl.float32)
            grad = (grad * scale).to(grad_raw.dtype).to(tl.float32)
        ea = tl.load(ea_base + ea_off + offsets, mask=mask, eviction_policy="evict_first").to(tl.float32)
        easq = tl.load(easq_base + easq_off + offsets, mask=mask, eviction_policy="evict_first").to(tl.float32)

        # Read here: hoisted, they change sm_100/sm_103's f32x2 pairing against the per-parameter kernel.
        one_minus_beta1 = tl.load(hparam_table + _ROW_ONE_MINUS_BETA1 * num_tensors + tensor)
        one_minus_beta2 = tl.load(hparam_table + _ROW_ONE_MINUS_BETA2 * num_tensors + tensor)
        ea = tl.fma(one_minus_beta1, grad, beta1 * ea)
        easq = tl.fma(one_minus_beta2 * grad, grad, beta2 * easq)

        # exp_avg is a signed ~zero-mean EMA, so nearest rounding is already unbiased.
        tl.store(ea_base + ea_off + offsets, ea.to(tl.bfloat16), mask=mask, eviction_policy="evict_first")

        r0, r1, r2, r3 = tl.randint4x(seed, block * QUARTER + lane)
        bits = tl.reshape(tl.join(tl.join(r0, r1), tl.join(r2, r3)), (QUARTER, 4)).to(tl.uint32, bitcast=True)
        easq_noise = (bits >> 16).to(tl.int32)
        rand_noise = (bits & 0xFFFF).to(tl.int32)

        # Near the bf16 underflow floor nearest rounding biases this accumulator, and the step, by tens of percent.
        tl.store(
            easq_base + easq_off + offsets,
            sr_round_to_bf16(easq, easq_noise),
            mask=mask,
            eviction_policy="evict_first",
        )

        # The weight update reads the un-rounded second moment.
        if HAS_WEIGHT_DECAY:
            p = p * wd_factor
        denom = tl.math.sqrt(easq) / bc2_sqrt + eps
        p = p - step_size * ea / denom
        tl.store(p_base + p_off + offsets, sr_round_to_bf16(p, rand_noise), mask=mask, eviction_policy="evict_first")


@triton.jit
def _adam_fp32_block(
    p_blk,
    grad_blk,
    ea_blk,
    easq_blk,
    lane,
    rem,
    beta1,
    beta2,
    step_size,
    inv_bc2_sqrt,
    eps,
    wd_factor,
    one_minus_beta1,
    one_minus_beta2,
    grad_scale,
    HAS_GRAD_SCALE: tl.constexpr,
    HAS_WEIGHT_DECAY: tl.constexpr,
    MASKED: tl.constexpr,
):
    """Step one ``BLOCK_SIZE`` tile of fp32 AdamW with all four HBM loads issued upfront."""
    if MASKED:
        mask = lane < rem
        grad_raw = tl.load(grad_blk + lane, mask=mask, eviction_policy="evict_first")
        ea = tl.load(ea_blk + lane, mask=mask, eviction_policy="evict_first")
        easq = tl.load(easq_blk + lane, mask=mask, eviction_policy="evict_first")
        p = tl.load(p_blk + lane, mask=mask, eviction_policy="evict_first")
    else:
        grad_raw = tl.load(grad_blk + lane, eviction_policy="evict_first")
        ea = tl.load(ea_blk + lane, eviction_policy="evict_first")
        easq = tl.load(easq_blk + lane, eviction_policy="evict_first")
        p = tl.load(p_blk + lane, eviction_policy="evict_first")

    grad = grad_raw.to(tl.float32)
    if HAS_GRAD_SCALE:
        grad = (grad * grad_scale).to(grad_raw.dtype).to(tl.float32)

    ea = tl.fma(one_minus_beta1, grad, beta1 * ea)
    easq = tl.fma(one_minus_beta2, grad * grad, beta2 * easq)

    if MASKED:
        tl.store(ea_blk + lane, ea, mask=mask, eviction_policy="evict_first")
        tl.store(easq_blk + lane, easq, mask=mask, eviction_policy="evict_first")
    else:
        tl.store(ea_blk + lane, ea, eviction_policy="evict_first")
        tl.store(easq_blk + lane, easq, eviction_policy="evict_first")

    if HAS_WEIGHT_DECAY:
        p = p * wd_factor
    # Match PyTorch CUDA's scalar division (mul by fp32(1 / bc2_sqrt)); fma(..., 0.0) blocks contraction with + eps.
    denom = tl.fma(tl.math.sqrt_rn(easq), inv_bc2_sqrt, 0.0) + eps
    p = tl.fma(-step_size, tl.math.div_rn(ea, denom), p)
    if MASKED:
        tl.store(p_blk + lane, p, mask=mask, eviction_policy="evict_first")
    else:
        tl.store(p_blk + lane, p, eviction_policy="evict_first")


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
    HAS_WEIGHT_DECAY: tl.constexpr,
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
    if HAS_SKIP:  # noqa: SIM102
        if tl.load(skip_ptr):
            return
    tensor, n_elements, first_block, end_block = _program_blocks(
        index_table, num_tensors, NUMEL_DIVISIBLE, TABLE_SIZE, BLOCKS_PER_PROGRAM, BLOCK_SIZE
    )
    p_off = tl.load(index_table + _ROW_P * num_tensors + tensor)
    grad_off = tl.load(index_table + _ROW_GRAD * num_tensors + tensor)
    ea_off = tl.load(index_table + _ROW_EA * num_tensors + tensor)
    easq_off = tl.load(index_table + _ROW_EASQ * num_tensors + tensor)
    beta1 = tl.load(hparam_table + _ROW_BETA1 * num_tensors + tensor)
    beta2 = tl.load(hparam_table + _ROW_BETA2 * num_tensors + tensor)
    step_size = tl.load(hparam_table + _ROW_STEP_SIZE * num_tensors + tensor)
    inv_bc2_sqrt = tl.load(hparam_table + _ROW_BC2_SQRT * num_tensors + tensor)
    eps = tl.load(hparam_table + _ROW_EPS * num_tensors + tensor)
    wd_factor = tl.load(hparam_table + _ROW_WD_FACTOR * num_tensors + tensor) if HAS_WEIGHT_DECAY else 1.0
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
    start_off = first_block * BLOCK_SIZE
    p_blk = p_base + p_off + start_off
    grad_blk = grad_base + grad_off + start_off
    ea_blk = ea_base + ea_off + start_off
    easq_blk = easq_base + easq_off + start_off
    grad_scale = tl.load(grad_scale_ptr).to(grad_base.dtype.element_ty).to(tl.float32) if HAS_GRAD_SCALE else 0.0
    lane = tl.arange(0, BLOCK_SIZE)

    full_end_block = tl.maximum(first_block, tl.minimum(end_block, n_elements // BLOCK_SIZE))
    num_full = (full_end_block - first_block).to(tl.int32)
    if num_full == BLOCKS_PER_PROGRAM:
        for _ in tl.range(0, BLOCKS_PER_PROGRAM, loop_unroll_factor=2):
            _adam_fp32_block(
                p_blk,
                grad_blk,
                ea_blk,
                easq_blk,
                lane,
                0,
                beta1,
                beta2,
                step_size,
                inv_bc2_sqrt,
                eps,
                wd_factor,
                one_minus_beta1,
                one_minus_beta2,
                grad_scale,
                HAS_GRAD_SCALE,
                HAS_WEIGHT_DECAY,
                False,
            )
            p_blk = p_blk + BLOCK_SIZE
            grad_blk = grad_blk + BLOCK_SIZE
            ea_blk = ea_blk + BLOCK_SIZE
            easq_blk = easq_blk + BLOCK_SIZE
    else:
        for _ in range(0, num_full):
            _adam_fp32_block(
                p_blk,
                grad_blk,
                ea_blk,
                easq_blk,
                lane,
                0,
                beta1,
                beta2,
                step_size,
                inv_bc2_sqrt,
                eps,
                wd_factor,
                one_minus_beta1,
                one_minus_beta2,
                grad_scale,
                HAS_GRAD_SCALE,
                HAS_WEIGHT_DECAY,
                False,
            )
            p_blk = p_blk + BLOCK_SIZE
            grad_blk = grad_blk + BLOCK_SIZE
            ea_blk = ea_blk + BLOCK_SIZE
            easq_blk = easq_blk + BLOCK_SIZE
        if full_end_block < end_block:
            rem = (n_elements - full_end_block * BLOCK_SIZE).to(tl.int32)
            _adam_fp32_block(
                p_blk,
                grad_blk,
                ea_blk,
                easq_blk,
                lane,
                rem,
                beta1,
                beta2,
                step_size,
                inv_bc2_sqrt,
                eps,
                wd_factor,
                one_minus_beta1,
                one_minus_beta2,
                grad_scale,
                HAS_GRAD_SCALE,
                HAS_WEIGHT_DECAY,
                True,
            )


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
    ea_ref: weakref.ref[Tensor]
    easq_ref: weakref.ref[Tensor]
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


class _SteadyLaunch(NamedTuple):
    device: torch.device
    device_index: int
    table_size: int
    is_fp32: bool
    scale_slot: int
    n_upd: int
    idx_elems: int
    hp_start: int
    total_elems: int
    num_programs: int
    entries: tuple[tuple[Tensor, Tensor, int, int, int, int, int, int, bool, int], ...]
    plain_tail: tuple[tuple[int, Tensor, Tensor, int, int, int, int, int, int, int], ...]
    dtensor_tail: tuple[tuple[int, Tensor, Tensor, int, int, int, int, int, int, int], ...]
    g_dtype: torch.dtype
    g_elem_mask: int
    g_elem_shift: int
    g_aligned: bool
    static_idx_np: np.ndarray
    grad_offs_buf: np.ndarray
    grad_offs_mv: memoryview
    group_runs: tuple[tuple[int, int, int], ...]
    param_indices_u64: np.ndarray | None
    spec_kwargs: dict[str, Any]
    spec_key: tuple
    slot_views: dict[int, list[tuple[Tensor, np.ndarray, np.ndarray, Tensor, Tensor, Tensor] | None]]


class _StepPlan(NamedTuple):
    group_params: tuple[tuple[Tensor, ...], ...]
    param_scale_subsets: tuple[tuple[Tensor, ...], ...]
    slot_subsets: tuple[tuple[int, ...], ...]
    no_grad_params: tuple[Tensor, ...]
    zero_numel_params: tuple[Tensor, ...]
    fused_params: list[Tensor]
    launches: tuple[_SteadyLaunch, ...]
    state_alive: list[bool]
    state_refs: tuple[weakref.ref[Tensor], ...]
    has_fp32: bool
    has_bf16: bool


class _PinnedTableRing:
    """Reusable packed pinned host and paired CUDA device staging buffers (index + 16-byte-aligned hparams in one DMA)
    for fused launches."""

    def __init__(self, device: torch.device) -> None:
        # Round slot stride up to 4 int64s (32 bytes) so every slot and its even hp_start stay 16/32-byte aligned.
        slot_elems = ((_PACKED_INT64_ROWS * _MAX_RING_TENSORS + 1) + 3) & ~3
        self._host_storage = torch.empty((_PINNED_RING_SLOTS, slot_elems), dtype=torch.int64, pin_memory=True)
        self._dev_storage = torch.empty((_PINNED_RING_SLOTS, slot_elems), dtype=torch.int64, device=device)
        self._host_slots = [self._host_storage[i] for i in range(_PINNED_RING_SLOTS)]
        self._dev_slots = [self._dev_storage[i] for i in range(_PINNED_RING_SLOTS)]
        self._host_mvs = [memoryview(slot.numpy()) for slot in self._host_slots]
        self._host_i64_nps = [slot.numpy() for slot in self._host_slots]
        self._host_fp32_nps = [slot.view(torch.float32).numpy() for slot in self._host_slots]
        self._cursor = 0

    def next_slot_index(self) -> int:
        slot = self._cursor
        self._cursor = (slot + 1) % _PINNED_RING_SLOTS
        return slot

    def next_slot(self) -> tuple[Tensor, memoryview, np.ndarray, np.ndarray, Tensor]:
        slot = self.next_slot_index()
        return (
            self._host_slots[slot],
            self._host_mvs[slot],
            self._host_i64_nps[slot],
            self._host_fp32_nps[slot],
            self._dev_slots[slot],
        )

    def build_slot_view(
        self, slot: int, n_upd: int, idx_elems: int, hp_start: int, total_elems: int
    ) -> tuple[Tensor, np.ndarray, np.ndarray, Tensor, Tensor, Tensor]:
        host_used = self._host_slots[slot][:total_elems]
        host_i64 = self._host_i64_nps[slot]
        host_hp = self._host_fp32_nps[slot][hp_start * 2 : total_elems * 2].reshape(_HPARAM_ROWS, n_upd)
        dev_used = self._dev_slots[slot][:total_elems]
        dev_index = dev_used[:idx_elems].view(_INDEX_ROWS, n_upd)
        dev_hparams = dev_used[hp_start:].view(torch.float32).view(_HPARAM_ROWS, n_upd)
        return host_used, host_i64, host_hp, dev_used, dev_index, dev_hparams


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


def _blocks_per_program(is_fp32: bool) -> int:
    return _ADAM_FP32_BLOCKS_PER_PROGRAM if is_fp32 else _BLOCKS_PER_PROGRAM


def _fill_packed_tables(
    updates: Sequence[_FusedUpdate],
    packed_buf: Tensor,
    idx_mv: memoryview | None = None,
    fp32_np: np.ndarray | None = None,
) -> tuple[Tensor, int, int]:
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
    per_program = SR_BLOCK_SIZE * _blocks_per_program(p0.dtype is torch.float32)

    if idx_mv is None:
        idx_mv = memoryview(packed_buf[:idx_elems].numpy())
    if fp32_np is None:
        hp_np = packed_buf[hp_start:total_elems].view(torch.float32).view(_HPARAM_ROWS, n_upd).numpy()
    else:
        hp_np = fp32_np[hp_start * 2 : total_elems * 2].reshape(_HPARAM_ROWS, n_upd)
    r1 = n_upd
    r2 = 2 * n_upd
    r3 = 3 * n_upd
    r4 = 4 * n_upd
    r5 = 5 * n_upd
    r6 = 6 * n_upd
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
        idx_mv[col] = num_programs
        idx_mv[r1 + col] = n
        idx_mv[r2 + col] = update.seed
        idx_mv[r3 + col] = p_bo // s_p
        idx_mv[r4 + col] = g_bo // s_g
        idx_mv[r5 + col] = ea_bo // s_ea
        idx_mv[r6 + col] = easq_bo // s_easq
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
    is_fp32 = p.dtype == torch.float32
    has_wd = any(update.hparams[_ROW_WD_FACTOR.value] != 1.0 for update in updates)
    kernel = _adam_fp32_kernel if is_fp32 else _adam_bf16_sr_kernel
    kernel[(num_programs,)](
        p,
        grad,
        exp_avg,
        exp_avg_sq,
        index,
        hparams,
        len(updates),
        grad_scale if grad_scale is not None else grad,
        skip if skip is not None else grad,
        HAS_GRAD_SCALE=grad_scale is not None,
        HAS_SKIP=skip is not None,
        HAS_WEIGHT_DECAY=has_wd,
        TABLE_SIZE=table_size,
        BLOCKS_PER_PROGRAM=_blocks_per_program(is_fp32),
        BLOCK_SIZE=SR_BLOCK_SIZE,
        num_warps=_ADAM_FP32_NUM_WARPS if is_fp32 else _ADAM_NUM_WARPS,
        maxnreg=_ADAM_FP32_MAX_REGISTERS if is_fp32 else _ADAM_MAX_REGISTERS,
        **_specialization(update.divisible for update in updates),
    )


_DEFAULT_LAUNCH_FUSED = _launch_fused


@functools.cache
def _tensors_per_launch(device: torch.device) -> int:
    if torch.cuda.get_device_capability(device) in _MULTI_TENSOR_LAUNCH_CAPABILITIES:
        return _MAX_TENSORS_PER_LAUNCH
    return 1


def _launch_cap(device: torch.device, is_fp32: bool) -> int:
    """Keep 1-arg :func:`_tensors_per_launch` intact for tests while giving Hopper/Blackwell fp32 a 1024-tensor cap."""
    cap = _tensors_per_launch(device)
    return _MAX_FP32_TENSORS_PER_LAUNCH if (is_fp32 and cap == _MAX_TENSORS_PER_LAUNCH) else cap


def _fused_adam_bf16_step(
    updates: Sequence[_FusedUpdate],
    grad_scale: Tensor | None,
    skip: Tensor | None,
    table_ring: _PinnedTableRing | None = None,
) -> None:
    """Step non-empty ``updates``, at most :func:`_launch_cap` sharing a group key, in one kernel launch."""
    p0 = updates[0].tensors[0]
    device = p0.device
    is_fp32 = p0.dtype is torch.float32
    n_upd = len(updates)
    if device.type == "cuda" and table_ring is not None and n_upd <= _MAX_RING_TENSORS:
        host_buf, idx_mv, _, fp32_np, dev_slot = table_ring.next_slot()
        used_buf, hp_start, num_programs = _fill_packed_tables(updates, host_buf, idx_mv, fp32_np)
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
    _launch_fused(updates, index, hparams, num_programs, grad_scale, skip, _launch_cap(device, is_fp32))


def _build_step_plan(
    param_groups: Sequence[dict],
    state: dict[Tensor, dict[str, Any]],
    param_scale_subsets: tuple[tuple[Tensor, ...], ...],
    slot_subsets: tuple[tuple[int, ...], ...],
    no_grad_params: Sequence[Tensor],
    zero_numel_params: Sequence[Tensor],
    fused_params: list[Tensor],
    recorded_launches: Sequence[tuple[list[_FusedUpdate], list[int], list[int], int]],
) -> _StepPlan:
    """Compile steady-state per-launch templates so later steps update only gradient offsets and group scalars."""
    flat_index: dict[int, int] = {}
    idx_counter = 0
    for group in param_groups:
        for p in group["params"]:
            flat_index[id(p)] = idx_counter
            idx_counter += 1

    state_alive = [True]

    def _mark_dead(_ref, flag: list[bool] = state_alive) -> None:
        flag[0] = False

    state_refs: list[weakref.ref[Tensor]] = []
    launches: list[_SteadyLaunch] = []
    for updates, group_indices, param_indices, scale_slot in recorded_launches:
        n_upd = len(updates)
        idx_elems = _INDEX_ROWS * n_upd
        hp_start = (idx_elems + 1) & ~1
        total_elems = hp_start + (_HPARAM_ROWS // 2) * n_upd
        p0, g0, ea0, easq0 = updates[0].tensors
        dev = p0.device
        is_fp32 = p0.dtype is torch.float32
        blocks_per_prog = _blocks_per_program(is_fp32)
        per_program = SR_BLOCK_SIZE * blocks_per_prog
        b_p, b_ea, b_easq = p0.data_ptr(), ea0.data_ptr(), easq0.data_ptr()
        s_p, s_ea, s_easq = p0.element_size(), ea0.element_size(), easq0.element_size()
        s_g = g0.element_size()

        static_idx = torch.zeros(idx_elems, dtype=torch.int64)
        static_idx_np = static_idx.numpy()
        idx_mv = memoryview(static_idx_np)
        r1 = n_upd
        r3 = 3 * n_upd
        r5 = 5 * n_upd
        r6 = 6 * n_upd

        entries: list[tuple[Tensor, Tensor, int, int, int, int, int, int, bool, int]] = []
        plain_tail: list[tuple[int, Tensor, Tensor, int, int, int, int, int, int, int]] = []
        dtensor_tail: list[tuple[int, Tensor, Tensor, int, int, int, int, int, int, int]] = []
        num_programs = 0
        for col, update in enumerate(updates):
            p = update.param
            p_t, _, ea_t, easq_t = update.tensors
            st = state[p]
            ea_obj = st["exp_avg"]
            easq_obj = st["exp_avg_sq"]
            state_refs.append(weakref.ref(ea_obj, _mark_dead))
            state_refs.append(weakref.ref(easq_obj, _mark_dead))
            n = p_t.numel()
            p_ptr = p_t.data_ptr()
            ea_ptr = ea_t.data_ptr()
            easq_ptr = easq_t.data_ptr()
            idx_mv[col] = num_programs
            idx_mv[r1 + col] = n
            idx_mv[r3 + col] = (p_ptr - b_p) // s_p
            idx_mv[r5 + col] = (ea_ptr - b_ea) // s_ea
            idx_mv[r6 + col] = (easq_ptr - b_easq) // s_easq
            num_programs += (n + per_program - 1) // per_program
            is_dt = p_t is not p
            f_idx = flat_index[id(p)]
            ea_id = id(ea_obj)
            easq_id = id(easq_obj)
            entries.append((p, p_t, p_ptr, ea_id, ea_ptr, easq_id, easq_ptr, n, is_dt, f_idx))
            if col > 0:
                tail_entry = (col, p, p_t, p_ptr, ea_id, ea_ptr, easq_id, easq_ptr, n, f_idx)
                if is_dt:
                    dtensor_tail.append(tail_entry)
                else:
                    plain_tail.append(tail_entry)

        runs: list[tuple[int, int, int]] = []
        start = 0
        while start < n_upd:
            g_idx = group_indices[start]
            end = start + 1
            while end < n_upd and group_indices[end] == g_idx:
                end += 1
            runs.append((g_idx, start, end))
            start = end

        table_size = _launch_cap(dev, is_fp32)
        dev_idx = dev.index if dev.type == "cuda" and dev.index is not None else -1
        divisible = updates[0].divisible
        spec_kwargs: dict[str, Any] = {
            "TABLE_SIZE": table_size,
            "BLOCKS_PER_PROGRAM": blocks_per_prog,
            "BLOCK_SIZE": SR_BLOCK_SIZE,
            "num_warps": _ADAM_FP32_NUM_WARPS if is_fp32 else _ADAM_NUM_WARPS,
            "maxnreg": _ADAM_FP32_MAX_REGISTERS if is_fp32 else _ADAM_MAX_REGISTERS,
            **_specialization([divisible]),
        }
        spec_key = (
            dev_idx,
            is_fp32,
            table_size,
            blocks_per_prog,
            p0.dtype,
            g0.dtype,
            ea0.dtype,
            easq0.dtype,
            divisible,
        )
        grad_offs_buf = np.zeros(n_upd, dtype=np.int64)
        launches.append(
            _SteadyLaunch(
                device=dev,
                device_index=dev_idx,
                table_size=table_size,
                is_fp32=is_fp32,
                scale_slot=scale_slot,
                n_upd=n_upd,
                idx_elems=idx_elems,
                hp_start=hp_start,
                total_elems=total_elems,
                num_programs=num_programs,
                entries=tuple(entries),
                plain_tail=tuple(plain_tail),
                dtensor_tail=tuple(dtensor_tail),
                g_dtype=g0.dtype,
                g_elem_mask=s_g - 1,
                g_elem_shift=s_g.bit_length() - 1,
                g_aligned=divisible[2],
                static_idx_np=static_idx_np,
                grad_offs_buf=grad_offs_buf,
                grad_offs_mv=memoryview(grad_offs_buf),
                group_runs=tuple(runs),
                param_indices_u64=None if is_fp32 else np.array(param_indices, dtype=np.uint64),
                spec_kwargs=spec_kwargs,
                spec_key=spec_key,
                slot_views={},
            )
        )
    has_fp32 = any(launch.is_fp32 for launch in launches)
    has_bf16 = any(not launch.is_fp32 for launch in launches)
    return _StepPlan(
        group_params=tuple(tuple(group["params"]) for group in param_groups),
        param_scale_subsets=param_scale_subsets,
        slot_subsets=slot_subsets,
        no_grad_params=tuple(no_grad_params),
        zero_numel_params=tuple(zero_numel_params),
        fused_params=list(fused_params),
        launches=tuple(launches),
        state_alive=state_alive,
        state_refs=tuple(state_refs),
        has_fp32=has_fp32,
        has_bf16=has_bf16,
    )


def _pack_steady_launch_tables(
    launch: _SteadyLaunch,
    group_hp: Sequence[tuple[float, ...] | None],
    group_has_wd: Sequence[bool],
    group_step_seeds: Sequence[int],
    host_i64_np: np.ndarray,
    hp_np: np.ndarray,
) -> bool:
    """Fill a steady-state launch's packed staging buffer and return whether any group has non-zero weight decay."""
    n_upd = launch.n_upd
    host_i64_np[: launch.idx_elems] = launch.static_idx_np
    if not launch.is_fp32:
        seed_row = host_i64_np[2 * n_upd : 3 * n_upd]
        indices_u64 = launch.param_indices_u64
        runs = launch.group_runs
        first_seed = group_step_seeds[runs[0][0]]
        if len(runs) == 1 or all(group_step_seeds[g_idx] == first_seed for g_idx, _, _ in runs):
            seed_row[:] = sr_first_seeds(first_seed, indices_u64)
        else:
            for group_idx, start, end in runs:
                seed_row[start:end] = sr_first_seeds(group_step_seeds[group_idx], indices_u64[start:end])
    r4 = 4 * n_upd
    host_i64_np[r4 : r4 + n_upd] = launch.grad_offs_buf
    has_wd = False
    for group_idx, start, end in launch.group_runs:
        if group_has_wd[group_idx]:
            has_wd = True
        hp = group_hp[group_idx]
        hp_np[0, start:end] = hp[0]
        hp_np[1, start:end] = hp[1]
        hp_np[2, start:end] = hp[2]
        hp_np[3, start:end] = hp[3]
        hp_np[4, start:end] = hp[4]
        hp_np[5, start:end] = hp[5]
        hp_np[6, start:end] = hp[6]
        hp_np[7, start:end] = hp[7]
    return has_wd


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

        self._param_cache: dict[int, _CachedParam] = {}
        self._step_plan: _StepPlan | None = None
        self._table_rings: dict[torch.device, _PinnedTableRing] = {}
        super().__init__(params, {"lr": lr, "betas": betas, "eps": eps, "weight_decay": weight_decay})
        require_param_names(self.param_groups, type(self).__name__)
        self._use_triton = use_triton
        self._grad_scale: Tensor | None = None
        self._param_grad_scales: list[tuple[Sequence[Tensor], float | Tensor]] = []
        self._scalar_cache: dict[tuple[torch.device, float], Tensor] = {}

    def add_param_group(self, param_group: dict[str, Any]) -> None:
        self._step_plan = None
        self._replay_cuda_devs = None
        self._param_cache.clear()
        super().add_param_group(param_group)

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self._step_plan = None
        self._param_cache.clear()
        super().load_state_dict(state_dict)

    def settle_step(self, skipped: bool) -> None:
        if skipped:
            self._step_plan = None
            self._param_cache.clear()
        super().settle_step(skipped)

    def defer_grad_scale(self, scale: Tensor) -> None:
        """Multiply every gradient by ``scale`` (a device fp32 scalar) once, inside the next :meth:`step`. Each is
        scaled exactly as ``grad.mul_(scale)`` would, product rounded to its dtype, so the step matches clip-then-step
        bit for bit and bf16 rounding absorbs the coefficient's last-bit run-to-run noise as the in-place clip does."""
        self._grad_scale = scale.detach().to(dtype=torch.float32).reshape(())

    def defer_param_grad_scale(self, params: Iterable[Tensor], scale: float | Tensor) -> None:
        """Multiply gradients of ``params`` by ``scale`` once inside the next :meth:`step`, composing multiplicatively
        with :meth:`defer_grad_scale`. Passing a cached ``tuple`` of parameters keeps steady-state validation O(1)."""
        normalized: float | Tensor
        if isinstance(scale, Tensor):
            normalized = scale.detach().to(dtype=torch.float32).reshape(())
        else:
            normalized = float(scale)
            if normalized == 1.0:
                return
        seq = params if isinstance(params, (tuple, list)) else tuple(params)
        if not seq:
            return
        self._param_grad_scales.append((seq, normalized))

    def clear_deferred_grad_scale(self) -> None:
        """Drop any global or per-subset deferred gradient scales queued for the next :meth:`step`."""
        self._grad_scale = None
        self._param_grad_scales.clear()

    def zero_grad(self, set_to_none: bool = True) -> None:
        # A scale deferred for gradients that are being discarded must not reach the next step's.
        self.clear_deferred_grad_scale()
        if not set_to_none:
            super().zero_grad(set_to_none=False)
            return
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is not None:
                    p.grad = None

    def _resolve_slot_scale(
        self,
        device: torch.device,
        scale_slot: int,
        grad_scale: Tensor | None,
        slot_subsets: tuple[tuple[int, ...], ...],
        param_scales: Sequence[float | Tensor],
        cache: dict[tuple[torch.device, int], Tensor | None],
    ) -> Tensor | None:
        key = (device, scale_slot)
        if key in cache:
            return cache[key]
        subset_idxs = slot_subsets[scale_slot]
        if not subset_idxs:
            out = grad_scale
            cache[key] = out
            return out
        f_prod = 1.0
        t_prod: Tensor | None = grad_scale.to(device) if grad_scale is not None else None
        for idx in subset_idxs:
            val = param_scales[idx]
            if isinstance(val, Tensor):
                vt = val.to(device)
                t_prod = vt if t_prod is None else t_prod * vt
            else:
                f_prod *= val
        if t_prod is None:
            if f_prod == 1.0:
                out = None
            else:
                skey = (device, f_prod)
                out = self._scalar_cache.get(skey)
                if out is None:
                    out = torch.tensor(f_prod, dtype=torch.float32, device=device)
                    self._scalar_cache[skey] = out
        else:
            out = t_prod if f_prod == 1.0 else t_prod * f_prod
        cache[key] = out
        return out

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        grad_scale, self._grad_scale = self._grad_scale, None
        param_grad_scales = self._param_grad_scales
        self._param_grad_scales = []
        if self._step_plan is not None and self._run_steady_step(grad_scale, param_grad_scales):
            self._record_replay_opt_step()
            return loss

        skip = self._take_step_skip(self.param_groups)
        param_slot_map: dict[int, int] = {}
        slot_subsets_list: list[tuple[int, ...]] = [()]
        param_scale_subsets_list: list[tuple[Tensor, ...]] = []
        param_scale_values: list[float | Tensor] = []
        if param_grad_scales:
            owned_ids = {id(p) for group in self.param_groups for p in group["params"]}
            pid_subsets: dict[int, list[int]] = {}
            for sub_idx, (seq, val) in enumerate(param_grad_scales):
                param_scale_subsets_list.append(seq if isinstance(seq, tuple) else tuple(seq))
                param_scale_values.append(val)
                for p in seq:
                    pid = id(p)
                    if pid not in owned_ids:
                        raise ValueError("defer_param_grad_scale received a parameter not owned by this optimizer")
                    pid_subsets.setdefault(pid, []).append(sub_idx)
            subset_to_slot: dict[tuple[int, ...], int] = {(): 0}
            for pid, idxs in pid_subsets.items():
                key = tuple(idxs)
                slot = subset_to_slot.get(key)
                if slot is None:
                    slot = len(slot_subsets_list)
                    subset_to_slot[key] = slot
                    slot_subsets_list.append(key)
                param_slot_map[pid] = slot
        slot_subsets = tuple(slot_subsets_list)
        param_scale_subsets = tuple(param_scale_subsets_list)
        slot_scale_cache: dict[tuple[torch.device, int], Tensor | None] = {}

        # A full launch goes out at once, so the GPU starts on it while the host builds the rest.
        pending: dict[tuple, list[_FusedUpdate]] = defaultdict(list)
        pending_meta: dict[tuple, tuple[list[int], list[int], int]] = {}
        fused_params: list[Tensor] = []
        no_grad_params: list[Tensor] = []
        zero_numel_params: list[Tensor] = []
        can_build_plan = self._use_triton and _launch_fused is _DEFAULT_LAUNCH_FUSED
        recorded_launches: list[tuple[list[_FusedUpdate], list[int], list[int], int]] = []
        param_cache = self._param_cache
        step_seeds: dict[int, int] = {}
        launch_caps: dict[tuple[torch.device, bool], int] = {}
        table_rings = self._table_rings
        for group_idx, group in enumerate(self.param_groups):
            # They carry the group's hyperparameters, so they live per group (and dtype).
            flagged_operands: dict[torch.dtype, tuple[Tensor, ...]] = {}
            group_hparams: dict[tuple[int, bool], tuple[float, ...]] = {}
            group_step: int | None = None
            for p, name in zip(group["params"], group["param_names"], strict=True):
                # A param with no grad counts too, so replicas whose grad presence differs agree on its seed's step.
                state = self.state[p]
                if not state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)
                step = state["step"] + 1
                state["step"] = step
                if group_step is None:
                    group_step = step
                elif step != group_step:
                    can_build_plan = False
                grad = p.grad
                if grad is None:
                    no_grad_params.append(p)
                    continue

                scale_slot = param_slot_map.get(id(p), 0) if param_slot_map else 0
                p_dtype = p.dtype
                if (p_dtype is torch.bfloat16 or p_dtype is torch.float32) and self._use_triton and p.is_cuda:
                    fused_params.append(p)
                    ea = state["exp_avg"]
                    easq = state["exp_avg_sq"]
                    pid_key = id(p)
                    cached = param_cache.get(pid_key)
                    if cached is not None and cached.ea_ref() is ea and cached.easq_ref() is easq:
                        ea_local = ea._local_tensor if cached.is_dtensor else ea
                        easq_local = easq._local_tensor if cached.is_dtensor else easq
                        valid = (
                            cached.p_local.data_ptr() == cached.p_ptr
                            and ea_local.data_ptr() == cached.ea_ptr
                            and easq_local.data_ptr() == cached.easq_ptr
                            and (not cached.is_dtensor or p._local_tensor is cached.p_local)
                        )
                    else:
                        valid = False
                    if not valid:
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
                            weakref.ref(ea),
                            weakref.ref(easq),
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
                        zero_numel_params.append(p)
                        continue
                    g_local = to_local(grad) if cached.is_dtensor else grad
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
                    update = _FusedUpdate(p, (cached.p_local, g_local, ea_local, easq_local), hparams, seed, divisible)
                    gkey = (
                        cached.p_dev_dtype,
                        (g_local.device, g_local.dtype),
                        cached.ea_dev_dtype,
                        cached.easq_dev_dtype,
                        divisible,
                        scale_slot,
                    )
                    launch = pending[gkey]
                    launch.append(update)
                    if can_build_plan:
                        meta = pending_meta.get(gkey)
                        if meta is None:
                            meta = ([], [], scale_slot)
                            pending_meta[gkey] = meta
                        meta[0].append(group_idx)
                        meta[1].append(cached.param_index)
                    cap_key = (cached.device, cached.is_fp32)
                    cap = launch_caps.get(cap_key)
                    if cap is None:
                        cap = _launch_cap(cached.device, cached.is_fp32)
                        launch_caps[cap_key] = cap
                    if len(launch) == cap:
                        ring = self._get_table_ring(cached.device, table_rings)
                        eff_scale = self._resolve_slot_scale(
                            cached.device, scale_slot, grad_scale, slot_subsets, param_scale_values, slot_scale_cache
                        )
                        _fused_adam_bf16_step(launch, eff_scale, skip, ring)
                        if can_build_plan:
                            g_idxs, p_idxs, slot_id = pending_meta[gkey]
                            recorded_launches.append((launch[:], g_idxs[:], p_idxs[:], slot_id))
                            g_idxs.clear()
                            p_idxs.clear()
                        launch.clear()
                    continue
                can_build_plan = False
                eff_scale = self._resolve_slot_scale(
                    p.device, scale_slot, grad_scale, slot_subsets, param_scale_values, slot_scale_cache
                )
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
                        eff_scale,
                        skip,
                    )
                    continue

                # _foreach_* cannot mix FSDP2 DTensor params with plain tensors. All four tensors share one sharding,
                # so the pointwise update on local shards writes through.
                p_data = to_local(p).detach()
                exp_avg = to_local(state["exp_avg"])
                exp_avg_sq = to_local(state["exp_avg_sq"])
                grad_fp32 = _scaled_grad(to_local(p.grad), eff_scale).float()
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
                ring = self._get_table_ring(dev, table_rings)
                scale_slot = gkey[5]
                eff_scale = self._resolve_slot_scale(
                    dev, scale_slot, grad_scale, slot_subsets, param_scale_values, slot_scale_cache
                )
                _fused_adam_bf16_step(launch, eff_scale, skip, ring)
                if can_build_plan:
                    g_idxs, p_idxs, slot_id = pending_meta[gkey]
                    recorded_launches.append((launch[:], g_idxs[:], p_idxs[:], slot_id))
        if fused_params:
            torch.autograd.graph.increment_version(fused_params)
        if can_build_plan and recorded_launches:
            self._step_plan = _build_step_plan(
                self.param_groups,
                self.state,
                param_scale_subsets,
                slot_subsets,
                no_grad_params,
                zero_numel_params,
                fused_params,
                recorded_launches,
            )
        else:
            self._step_plan = None
        self._record_replay_opt_step()
        return loss

    def _record_replay_opt_step(self) -> None:
        devs = getattr(self, "_replay_cuda_devs", None)
        if devs is None:
            seen: list[int] = []
            for group in self.param_groups:
                for p in group["params"]:
                    if p.is_cuda and p.device.index is not None:
                        dev_idx = p.device.index
                        if dev_idx not in seen:
                            seen.append(dev_idx)
            devs = tuple(seen)
            self._replay_cuda_devs = devs
        for dev_idx in devs:
            record_replay_optimizer_step(dev_idx)

    def _get_table_ring(
        self, device: torch.device, table_rings: dict[torch.device, _PinnedTableRing]
    ) -> _PinnedTableRing | None:
        if device.type != "cuda":
            return None
        ring = table_rings.get(device)
        if ring is None:
            ring = _PinnedTableRing(device)
            table_rings[device] = ring
        return ring

    def _run_steady_step(
        self, grad_scale: Tensor | None, param_grad_scales: list[tuple[Sequence[Tensor], float | Tensor]]
    ) -> bool:
        """Fast path reusing static per-launch index templates when parameter layout and grad properties hold."""
        plan = self._step_plan
        if plan is None or _launch_fused is not _DEFAULT_LAUNCH_FUSED:
            return False
        if not plan.state_alive[0]:
            self._step_plan = None
            return False
        if len(param_grad_scales) != len(plan.param_scale_subsets):
            self._step_plan = None
            return False
        param_scale_values: list[float | Tensor] = []
        if param_grad_scales:
            for (seq, val), exp_seq in zip(param_grad_scales, plan.param_scale_subsets, strict=True):
                if seq is not exp_seq and (
                    len(seq) != len(exp_seq) or any(a is not b for a, b in zip(seq, exp_seq, strict=True))
                ):
                    self._step_plan = None
                    return False
                param_scale_values.append(val)

        groups = self.param_groups
        if len(groups) != len(plan.group_params):
            self._step_plan = None
            return False
        state = self.state
        group_steps: list[int] = []
        group_slices: list[tuple[int, int]] = []
        all_states: list[dict[str, Any]] = []
        append_state = all_states.append
        try:
            for group, exp_params in zip(groups, plan.group_params, strict=True):
                g_params = group["params"]
                if len(g_params) != len(exp_params):
                    self._step_plan = None
                    return False
                start_idx = len(all_states)
                g_step = -1
                for p, exp_p in zip(g_params, exp_params, strict=True):
                    if p is not exp_p:
                        self._step_plan = None
                        return False
                    st = state[p]
                    if len(st) <= 1:
                        self._step_plan = None
                        return False
                    s = st["step"]
                    if g_step < 0:
                        g_step = s
                    elif s != g_step:
                        self._step_plan = None
                        return False
                    append_state(st)
                group_steps.append(0 if g_step < 0 else g_step + 1)
                group_slices.append((start_idx, len(all_states)))
        except KeyError:
            self._step_plan = None
            return False

        for p in plan.no_grad_params:
            if p.grad is not None:
                self._step_plan = None
                return False

        for p in plan.zero_numel_params:
            if p.grad is None or to_local(p).numel() != 0:
                self._step_plan = None
                return False

        launch_payloads: list[tuple[Tensor, Tensor, Tensor, Tensor]] = []
        tensor_type = torch.Tensor
        dtensor_type = DTensor
        try:
            for launch in plan.launches:
                if _launch_cap(launch.device, launch.is_fp32) != launch.table_size:
                    self._step_plan = None
                    return False
                g_dtype = launch.g_dtype
                dev = launch.device
                is_cuda_dev = dev.type == "cuda"
                dev_idx = launch.device_index
                g_mask = launch.g_elem_mask
                g_shift = launch.g_elem_shift
                g_aligned = launch.g_aligned
                grad_offs_mv = launch.grad_offs_mv
                grad_offs_mv[0] = 0
                entries = launch.entries
                p0, p0_local, p0_ptr, ea0_id, ea0_ptr, easq0_id, easq0_ptr, numel0, is_dt0, flat_idx0 = entries[0]
                g0 = p0.grad
                if g0 is None:
                    self._step_plan = None
                    return False
                st0 = all_states[flat_idx0]
                ea0 = st0["exp_avg"]
                easq0 = st0["exp_avg_sq"]
                if id(ea0) != ea0_id or id(easq0) != easq0_id:
                    self._step_plan = None
                    return False
                if is_dt0:
                    if p0._local_tensor is not p0_local:
                        self._step_plan = None
                        return False
                    ea0_local = ea0._local_tensor
                    easq0_local = easq0._local_tensor
                    g0_local = g0._local_tensor if type(g0) is dtensor_type else to_local(g0)
                else:
                    ea0_local = ea0
                    easq0_local = easq0
                    g0_local = g0 if type(g0) is tensor_type else to_local(g0)
                if (
                    p0_local.data_ptr() != p0_ptr
                    or ea0_local.data_ptr() != ea0_ptr
                    or easq0_local.data_ptr() != easq0_ptr
                    or g0_local.dtype is not g_dtype
                    or (g0_local.get_device() != dev_idx if is_cuda_dev else g0_local.device != dev)
                    or g0_local.numel() != numel0
                    or not g0_local.is_contiguous()
                ):
                    self._step_plan = None
                    return False
                b_g = g0_local.data_ptr()
                if ((b_g & 15) == 0) != g_aligned:
                    self._step_plan = None
                    return False

                if launch.n_upd > 1:
                    if g_aligned and is_cuda_dev:
                        g_or = b_g
                        for (
                            i,
                            p,
                            p_local,
                            p_ptr,
                            ea_id,
                            ea_ptr,
                            easq_id,
                            easq_ptr,
                            numel,
                            flat_idx,
                        ) in launch.plain_tail:
                            g = p.grad
                            if g is None:
                                self._step_plan = None
                                return False
                            st = all_states[flat_idx]
                            ea = st["exp_avg"]
                            easq = st["exp_avg_sq"]
                            if id(ea) != ea_id or id(easq) != easq_id:
                                self._step_plan = None
                                return False
                            gl = g if type(g) is tensor_type else to_local(g)
                            if (
                                p_local.data_ptr() != p_ptr
                                or ea.data_ptr() != ea_ptr
                                or easq.data_ptr() != easq_ptr
                                or gl.dtype is not g_dtype
                                or gl.get_device() != dev_idx
                                or gl.numel() != numel
                                or not gl.is_contiguous()
                            ):
                                self._step_plan = None
                                return False
                            g_ptr = gl.data_ptr()
                            g_or |= g_ptr
                            grad_offs_mv[i] = (g_ptr - b_g) >> g_shift
                        for (
                            i,
                            p,
                            p_local,
                            p_ptr,
                            ea_id,
                            ea_ptr,
                            easq_id,
                            easq_ptr,
                            numel,
                            flat_idx,
                        ) in launch.dtensor_tail:
                            g = p.grad
                            if g is None or p._local_tensor is not p_local:
                                self._step_plan = None
                                return False
                            st = all_states[flat_idx]
                            ea = st["exp_avg"]
                            easq = st["exp_avg_sq"]
                            if id(ea) != ea_id or id(easq) != easq_id:
                                self._step_plan = None
                                return False
                            gl = g._local_tensor if type(g) is dtensor_type else to_local(g)
                            if (
                                p_local.data_ptr() != p_ptr
                                or ea._local_tensor.data_ptr() != ea_ptr
                                or easq._local_tensor.data_ptr() != easq_ptr
                                or gl.dtype is not g_dtype
                                or gl.get_device() != dev_idx
                                or gl.numel() != numel
                                or not gl.is_contiguous()
                            ):
                                self._step_plan = None
                                return False
                            g_ptr = gl.data_ptr()
                            g_or |= g_ptr
                            grad_offs_mv[i] = (g_ptr - b_g) >> g_shift
                        if g_or & 15:
                            self._step_plan = None
                            return False
                    else:
                        g_or = b_g if g_aligned else 0
                        for i in range(1, launch.n_upd):
                            p, p_local, p_ptr, ea_id, ea_ptr, easq_id, easq_ptr, numel, is_dt, flat_idx = entries[i]
                            g = p.grad
                            if g is None:
                                self._step_plan = None
                                return False
                            st = all_states[flat_idx]
                            ea = st["exp_avg"]
                            easq = st["exp_avg_sq"]
                            if id(ea) != ea_id or id(easq) != easq_id:
                                self._step_plan = None
                                return False
                            if is_dt:
                                if p._local_tensor is not p_local:
                                    self._step_plan = None
                                    return False
                                ea_local = ea._local_tensor
                                easq_local = easq._local_tensor
                                gl = g._local_tensor if type(g) is dtensor_type else to_local(g)
                            else:
                                ea_local = ea
                                easq_local = easq
                                gl = g if type(g) is tensor_type else to_local(g)
                            if (
                                p_local.data_ptr() != p_ptr
                                or ea_local.data_ptr() != ea_ptr
                                or easq_local.data_ptr() != easq_ptr
                                or gl.dtype is not g_dtype
                                or (gl.get_device() != dev_idx if is_cuda_dev else gl.device != dev)
                                or gl.numel() != numel
                                or not gl.is_contiguous()
                            ):
                                self._step_plan = None
                                return False
                            g_ptr = gl.data_ptr()
                            if g_aligned:
                                g_or |= g_ptr
                                grad_offs_mv[i] = (g_ptr - b_g) >> g_shift
                            else:
                                diff = g_ptr - b_g
                                if (g_ptr & 15) == 0 or (diff & g_mask):
                                    self._step_plan = None
                                    return False
                                grad_offs_mv[i] = diff >> g_shift
                        if g_aligned and (g_or & 15):
                            self._step_plan = None
                            return False
                launch_payloads.append((p0_local, g0_local, ea0_local, easq0_local))
        except KeyError:
            self._step_plan = None
            return False

        # Every check passed without side effects: commit step counts and dispatch all launches.
        skip = self._take_step_skip(groups, step_only_verified=True)
        for (start_idx, end_idx), new_step in zip(group_slices, group_steps, strict=True):
            for idx in range(start_idx, end_idx):
                all_states[idx]["step"] = new_step

        group_hp_fp32: list[tuple[float, ...] | None] = []
        group_hp_bf16: list[tuple[float, ...] | None] = []
        group_has_wd: list[bool] = []
        group_step_seeds: list[int] = []
        has_fp32 = plan.has_fp32
        has_bf16 = plan.has_bf16
        for group, new_step in zip(groups, group_steps, strict=True):
            if new_step == 0:
                group_hp_fp32.append(None)
                group_hp_bf16.append(None)
                group_has_wd.append(False)
                group_step_seeds.append(0)
                continue
            beta1, beta2, step_size, bc2_sqrt, eps, wd_factor = _step_hparams(group, new_step)
            omb1 = 1.0 - beta1
            omb2 = 1.0 - beta2
            group_has_wd.append(wd_factor != 1.0)
            if has_fp32:
                group_hp_fp32.append((beta1, beta2, step_size, 1.0 / bc2_sqrt, eps, wd_factor, omb1, omb2))
            if has_bf16:
                group_hp_bf16.append((beta1, beta2, step_size, bc2_sqrt, eps, wd_factor, omb1, omb2))
                group_step_seeds.append(sr_step_seed(_SR_KEY, new_step))

        table_rings = self._table_rings
        slot_scale_cache: dict[tuple[torch.device, int], Tensor | None] = {}
        has_skip = skip is not None
        skip_ptr_align = skip.data_ptr() if has_skip else 0
        for launch, (p0_local, g0_local, ea0_local, easq0_local) in zip(plan.launches, launch_payloads, strict=True):
            n_upd = launch.n_upd
            group_hp = group_hp_fp32 if launch.is_fp32 else group_hp_bf16
            ring = self._get_table_ring(launch.device, table_rings)
            if ring is not None and n_upd <= _MAX_RING_TENSORS:
                ring_id = id(ring)
                views = launch.slot_views.get(ring_id)
                if views is None:
                    views = [None] * _PINNED_RING_SLOTS
                    launch.slot_views[ring_id] = views
                slot_idx = ring.next_slot_index()
                slot_view = views[slot_idx]
                if slot_view is None:
                    slot_view = ring.build_slot_view(
                        slot_idx, n_upd, launch.idx_elems, launch.hp_start, launch.total_elems
                    )
                    views[slot_idx] = slot_view
                host_used, host_i64_np, hp_np, dev_used, index, hparams = slot_view
                has_wd = _pack_steady_launch_tables(
                    launch, group_hp, group_has_wd, group_step_seeds, host_i64_np, hp_np
                )
                dev_used.copy_(host_used, non_blocking=True)
            else:
                packed = torch.empty(launch.total_elems, dtype=torch.int64)
                host_i64_np = packed.numpy()
                hp_np = (
                    packed[launch.hp_start : launch.total_elems].view(torch.float32).view(_HPARAM_ROWS, n_upd).numpy()
                )
                has_wd = _pack_steady_launch_tables(
                    launch, group_hp, group_has_wd, group_step_seeds, host_i64_np, hp_np
                )
                index = (
                    packed[: launch.idx_elems]
                    .view(_INDEX_ROWS, n_upd)
                    .pin_memory()
                    .to(launch.device, non_blocking=True)
                )
                hparams = (
                    packed[launch.hp_start :]
                    .view(torch.float32)
                    .view(_HPARAM_ROWS, n_upd)
                    .pin_memory()
                    .to(launch.device, non_blocking=True)
                )
            eff_scale = self._resolve_slot_scale(
                launch.device,
                launch.scale_slot,
                grad_scale,
                plan.slot_subsets,
                param_scale_values,
                slot_scale_cache,
            )
            has_grad_scale = eff_scale is not None
            scale_arg = eff_scale if has_grad_scale else g0_local
            skip_arg = skip if has_skip else g0_local
            kernel = _adam_fp32_kernel if launch.is_fp32 else _adam_bf16_sr_kernel
            runtime_args = (
                p0_local,
                g0_local,
                ea0_local,
                easq0_local,
                index,
                hparams,
                n_upd,
                scale_arg,
                skip_arg,
            )
            dev_idx = launch.device_index
            align_or = (
                (
                    p0_local.data_ptr()
                    | g0_local.data_ptr()
                    | ea0_local.data_ptr()
                    | easq0_local.data_ptr()
                    | index.data_ptr()
                    | hparams.data_ptr()
                    | (eff_scale.data_ptr() if has_grad_scale else 0)
                    | skip_ptr_align
                )
                & 15
            ) | (n_upd >> 31)
            cache_key = (
                kernel,
                launch.spec_key,
                has_grad_scale,
                scale_arg.dtype,
                has_skip,
                skip_arg.dtype,
                has_wd,
            )
            if not try_direct_launch(kernel, launch.num_programs, 1, 1, cache_key, dev_idx, align_or, runtime_args):
                constexpr_kwargs = {
                    "HAS_GRAD_SCALE": has_grad_scale,
                    "HAS_SKIP": has_skip,
                    "HAS_WEIGHT_DECAY": has_wd,
                    **launch.spec_kwargs,
                }
                launch_triton_kernel(
                    kernel,
                    (launch.num_programs,),
                    cache_key,
                    dev_idx,
                    align_or,
                    runtime_args,
                    constexpr_kwargs,
                )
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
            else f"fused Triton step, up to {_launch_cap(fp32_device, True)} per launch"
        )
        logger.info(
            f"✓ AdamWBF16 optimizer: {bf16_count / 1e6:.1f}M bf16 params (SR, {bf16_step}), "
            f"{fp32_count / 1e6:.1f}M fp32 params ({fp32_step})"
        )
    return optimizer
