#!/usr/bin/env python
"""The fused AdamWBF16 launch: its host tables, and its kernel against the per-parameter one. In a fresh process,
since ``TRITON_INTERPRET`` is read at kernel definition."""

import collections
import math
import re
import types
import weakref

import numpy as np
import pytest
import torch
import torch.nn as nn
import triton
from triton.backends.compiler import BaseBackend, GPUTarget
from triton.compiler import ASTSource
from triton.runtime.jit import create_function_from_signature, native_specialize_impl

from halo.optimizers import adamw_bf16
from halo.optimizers.adamw_bf16 import (
    _ADAM_FP32_BLOCKS_PER_PROGRAM,
    _ADAM_FP32_MAX_REGISTERS,
    _ADAM_FP32_NUM_WARPS,
    _ADAM_MAX_REGISTERS,
    _ADAM_NUM_WARPS,
    _BLOCKS_PER_PROGRAM,
    _MAX_FP32_TENSORS_PER_LAUNCH,
    _MAX_TENSORS_PER_LAUNCH,
    _MULTI_TENSOR_LAUNCH_CAPABILITIES,
    _ROLE_ROWS,
    _ROW_FIRST_PROGRAM,
    _ROW_NUMEL,
    _ROW_SEED,
    _SR_KEY,
    AdamWBF16,
    _adam_bf16_sr_kernel,
    _adam_fp32_kernel,
    _divisibility,
    _fused_update,
    _FusedUpdate,
    _launch_cap,
    _launch_fused,
    _launch_tables,
    _specialization,
    _tensors_per_launch,
    adamw_bf16_optimizer_from_args,
)
from halo.optimizers.stochastic_rounding import (
    SR_BLOCK_SIZE,
    sr_first_seed,
    sr_first_seeds,
    sr_param_index,
    sr_seed_pair,
    sr_step_seed,
)
from tests.common.adamw_bf16_reference import BETAS, EPS, LR, _per_parameter_kernel
from tests.common.repo import probe_findings

_HPARAMS = (0.9, 0.999, 1.0 / 3.0, 0.1, 1e-8, 1.0 - 1e-3, 1.0 - 0.9, 1.0 - 0.999)
_MARKER = "FUSED_ADAMW_MISMATCHES:"
_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.common.adamw_bf16_reference import fused_kernel_mismatches
findings = fused_kernel_mismatches("cpu")
if not fused_kernel_mismatches("cpu", seed_shift=1):
    findings.append("a shifted seed changed no output: the comparison is blind to the rounding noise")
print({_MARKER!r} + "|".join(findings))
"""
_LOOKUP_MARKER = "ADAMW_LOOKUP_MISMATCHES:"
_LOOKUP_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.common.adamw_bf16_reference import lookup_mismatches
print({_LOOKUP_MARKER!r} + "|".join(lookup_mismatches()))
"""
_FIRST_STEP_MARKER = "ADAMW_FIRST_STEP_MISMATCHES:"
_CANCELLATION_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.common.adamw_bf16_reference import first_step_cancellation_mismatches
print({_FIRST_STEP_MARKER!r} + "|".join(first_step_cancellation_mismatches()))
"""
_FUSED_VS_EAGER_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.common.adamw_bf16_reference import first_step_eager_mismatches
print({_FIRST_STEP_MARKER!r} + "|".join(first_step_eager_mismatches()))
"""
_FP32_MARKER = "FUSED_FP32_ADAMW_MISMATCHES:"
_FP32_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.cpu.optimizers.test_adamw_bf16_fused_launch import fused_fp32_kernel_mismatches
print({_FP32_MARKER!r} + "|".join(fused_fp32_kernel_mismatches("cpu")))
"""
_FP32_CASE = (
    (0, 1, 0.0, torch.float32),
    (1, 1, 0.1, torch.float32),
    (17, 3, 0.1, torch.float32),
    (1024, 1, 0.0, torch.float32),
    (1025, 2, 0.1, torch.bfloat16),
    (2064, 5, 0.1, torch.float32),
)
_TARGETS = tuple(GPUTarget("cuda", arch, 32) for arch in (90, 100, 103))
# Ampere (outside), Hopper/Blackwell capabilities with multi-tensor launch, and one other outside capability.
_CAPABILITIES = ((8, 0), (9, 0), (10, 0), (10, 3), (11, 0), (12, 0))
_LAYOUT_DEF = re.compile(r"^(#\w+) = (#ttg\.\w+<.*>)$", re.M)
_TENSOR_OP = re.compile(r"^\s*(?:(%[\w.]+) = )?(\w+\.\w+)\b(.*)$")
_SSA_NAME = re.compile(r"%[\w.]+")
_ATTRIBUTES = re.compile(r"\{[^{}]*\}")
_LAYOUT_NAME = re.compile(r"#\w+")
# ``%a:2 = ``, ``%a, %b = ``, which _TENSOR_OP does not take apart.
_MULTI_RESULT = re.compile(r"^\s*%[\w.]+(?::\d+|, %)")
_GLOBAL_ACCESS = re.compile(r"^\s+(?:@%p\d+\s+)?((?:ld|st)\.global[\w.]*)", re.M)
_FLOAT_OP = re.compile(r"^\s*(?:@%p\d+\s+)?((?:fma|mul|add|sub|div|sqrt|rcp|cvt|max|min|neg|abs|mad)\.[\w.]+)\s", re.M)
_TABLE_LOADS = ("ld.global.b64", "ld.global.v2.b64", "ld.global.v4.b64", "ld.global.b32")
_SKIP_FLAG_LOAD = "ld.global.b8"
# (grad dtype, grad scale, _FusedUpdate.divisible, skip flag): what step() meets, two other partial alignments, and none.
_SPECIALIZATIONS = (
    ("bf16", False, (True, True, True, True, True), True),
    ("bf16", True, (False, True, True, True, True), False),
    ("bf16", False, (True, True, False, True, True), True),
    ("bf16", True, (False, False, False, True, True), False),
    ("bf16", True, (True, False, False, True, True), True),
    ("fp32", True, (False, True, False, True, True), False),
    ("bf16", True, (True, False, False, True, False), True),
    ("bf16", False, (True, False, True, False, False), False),
    ("bf16", True, (False, False, False, False, False), True),
)
# sm103 compiles the multi-tensor launch of sm100 under another target string, so one cell builds it there.
_COMPILED_CELLS = [
    (*specialization, target)
    for specialization in _SPECIALIZATIONS
    for target in _TARGETS
    if target.arch != 103 or specialization == _SPECIALIZATIONS[0]
]


def _update(
    p: torch.Tensor, seed: int, *, grad: torch.Tensor | None = None, hparams: tuple = _HPARAMS
) -> _FusedUpdate:
    grad = torch.zeros_like(p) if grad is None else grad
    tensors = (p, grad, torch.zeros_like(p), torch.zeros_like(p))
    return _FusedUpdate(p, tensors, hparams, seed, _divisibility(tensors))


class _CudaParameter(nn.Parameter):
    @property
    def is_cuda(self) -> bool:
        return True


@pytest.fixture
def capability(monkeypatch):
    _tensors_per_launch.cache_clear()
    yield lambda major_minor: monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: major_minor)
    _tensors_per_launch.cache_clear()


def _compiled_asm(
    kernel, target: GPUTarget, signature: dict, constexprs: dict, divisible: tuple[str, ...], **options
) -> dict:
    """Marked 16-divisible, as Triton's launch specialization marks a 16-byte-aligned pointer or a multiple-of-16
    integer."""
    names = kernel.arg_names
    attrs = {(names.index(name),): [["tt.divisibility", 16]] for name in divisible}
    source = ASTSource(fn=kernel, signature=signature, constexprs=constexprs, attrs=attrs)
    asm = triton.compile(source, target=target, options={"num_warps": _ADAM_NUM_WARPS, **options}).asm
    # With a GPU visible, a compile that drops the target builds for that GPU instead of raising.
    assert f'ttg.target = "cuda:{target.arch}"' in asm["ttgir"], f"not compiled for sm_{target.arch}"
    return asm


def _store_dataflow(ttgir: str, interned: dict) -> list[int]:
    """Each store as a graph of tensor ops with layouts resolved, since FMA association can differ between
    registers. Hash-consed: same ids compute every element alike."""
    layouts = dict(_LAYOUT_DEF.findall(ttgir))
    defs, stores = {}, []
    for line in ttgir.splitlines():
        match = _TENSOR_OP.match(line)
        if not match:
            assert not (_MULTI_RESULT.match(line) and "tensor<" in line), f"unparsed tensor op: {line.strip()}"
            continue
        result, op, rest = match.groups()
        rest = rest.split(" loc(")[0]
        operands, _, types = _ATTRIBUTES.sub("", rest).partition(" : ")
        if "tensor<" not in types:
            continue
        node = (
            op,
            _SSA_NAME.sub("%", operands).strip() + "".join(_ATTRIBUTES.findall(rest)),
            _LAYOUT_NAME.sub(lambda name: layouts.get(name.group(0), name.group(0)), types),
            tuple(_SSA_NAME.findall(operands)),
        )
        if result:
            defs[result] = node
        if op == "tt.store":
            stores.append(node)

    ids: dict[str, int] = {}

    def intern(node: tuple) -> int:
        op, attributes, types, operands = node
        key = (op, attributes, types, tuple(value_id(name) for name in operands))
        return interned.setdefault(key, len(interned))

    def value_id(name: str) -> int:
        if name not in defs:
            return interned.setdefault(("scalar",), len(interned))
        if name not in ids:
            ids[name] = intern(defs[name])
        return ids[name]

    return [intern(store) for store in stores]


def _launcher_marks_divisible(arg) -> bool:
    return native_specialize_impl(BaseBackend, arg, False, True, True)[1] == "D"


def test_tables_address_every_tensor_and_count_its_programs():
    per_program = SR_BLOCK_SIZE * _BLOCKS_PER_PROGRAM
    shared = torch.zeros(2 * per_program + 5000, dtype=torch.bfloat16)
    params = [
        shared[2000:3025],
        torch.zeros(1, dtype=torch.bfloat16),
        shared[7:2106],
        shared[4500 : 4500 + per_program + 1],
        shared[4500 + per_program + 3 : 4500 + 2 * per_program + 3],
    ]
    updates = [_update(p, seed) for p, seed in zip(params, (11, 22, 33, 44, 55), strict=True)]

    index, hparams, num_programs = _launch_tables(updates)
    rows = index.tolist()

    programs = [1, 1, 1, 2, 1]
    assert [triton.cdiv(triton.cdiv(p.numel(), SR_BLOCK_SIZE), _BLOCKS_PER_PROGRAM) for p in params] == programs
    assert num_programs == sum(programs)
    assert rows[_ROW_FIRST_PROGRAM] == [sum(programs[:i]) for i in range(len(programs))]
    assert rows[_ROW_NUMEL] == [p.numel() for p in params]
    assert rows[_ROW_SEED] == [11, 22, 33, 44, 55]
    for row, role in zip(_ROLE_ROWS, range(4), strict=True):
        base = updates[0].tensors[role]
        for update, offset in zip(updates, rows[row], strict=True):
            tensor = update.tensors[role]
            assert base.data_ptr() + offset * tensor.element_size() == tensor.data_ptr()
    assert rows[_ROLE_ROWS[0]][2] < 0, "the third param sits before the base: a negative offset"
    expected = torch.tensor([[torch.tensor(h, dtype=torch.float32).item()] * len(updates) for h in _HPARAMS])
    assert hparams.dtype == torch.float32 and torch.equal(hparams, expected)


def test_tables_keep_per_tensor_scalars_and_seeds():
    """Params at different steps (a resumed run) share a launch."""
    first = _update(torch.zeros(4, dtype=torch.bfloat16), 5, hparams=(0.9, 0.999, 0.5, 0.25, 1e-8, 1.0, 0.1, 0.001))
    second = _update(torch.zeros(4, dtype=torch.bfloat16), 6, hparams=(0.8, 0.99, 0.125, 0.75, 1e-6, 0.9, 0.2, 0.01))

    index, hparams, _ = _launch_tables([first, second])

    assert index.tolist()[_ROW_SEED] == [5, 6]
    assert torch.equal(hparams[:, 0], torch.tensor(first.hparams, dtype=torch.float32))
    assert torch.equal(hparams[:, 1], torch.tensor(second.hparams, dtype=torch.float32))


@pytest.mark.parametrize(
    "grad",
    [
        torch.zeros(8, 4, dtype=torch.bfloat16).t(),  # Strided: the kernel indexes flat storage.
        torch.zeros(64, dtype=torch.bfloat16)[::2],  # Viewable as 1-D, yet not contiguous.
        torch.zeros(31, dtype=torch.bfloat16),
    ],
)
def test_tables_refuse_tensors_the_kernel_would_misread(grad):
    p = torch.zeros(4, 8, dtype=torch.bfloat16)
    good = _update(torch.zeros(3, dtype=torch.bfloat16), 1)
    with pytest.raises(ValueError, match="contiguous, element-aligned local shards"):
        _launch_tables([good, _update(p, 2, grad=grad)])


@pytest.mark.parametrize("table_size", [2, 3], ids=["smaller", "not_a_power_of_two"])
def test_launch_refuses_a_table_its_lookup_cannot_cover(table_size):
    """The lookup halves a power-of-two table to one slot, so a tensor past it would resolve to another tensor's
    slot."""
    updates = [_update(torch.zeros(4, dtype=torch.bfloat16), seed) for seed in range(3)]
    index, hparams, num_programs = _launch_tables(updates)
    with pytest.raises(ValueError, match=f"got a table of {table_size} for 3 tensors"):
        _launch_fused(updates, index, hparams, num_programs, None, None, table_size)


def test_group_key_separates_what_one_launch_cannot_mix():
    p = torch.zeros(4, dtype=torch.bfloat16)
    assert _update(p, 1).group_key == _update(torch.zeros(9, dtype=torch.bfloat16), 2).group_key
    assert _update(p, 1).group_key != _update(p, 1, grad=torch.zeros(4)).group_key
    aligned = _update(torch.zeros(32, dtype=torch.bfloat16), 1)
    assert all(aligned.divisible) and aligned.group_key != _update(p, 1).group_key
    buffer = torch.zeros(64, dtype=torch.bfloat16)
    shifted_grad = _update(torch.zeros(32, dtype=torch.bfloat16), 1, grad=buffer.narrow(0, 4, 32))
    assert shifted_grad.group_key != aligned.group_key, "one role's alignment alone keys a launch apart"


def test_divisibility_is_each_tensors_launch_specialization():
    bf16 = torch.zeros(4096, dtype=torch.bfloat16)
    fp32 = torch.zeros(4096)
    updates = [
        _update(bf16.narrow(0, 64, 1024), 1),
        _update(bf16.narrow(0, 64, 1032), 1),
        _update(bf16.narrow(0, 68, 1024), 1),
        _update(bf16.narrow(0, 64, 1024), 1, grad=bf16.narrow(0, 2049, 1024)),
        _update(bf16.narrow(0, 64, 1024), 1, grad=fp32.narrow(0, 4, 1024)),
        _update(bf16.narrow(0, 64, 1024), 1, grad=fp32.narrow(0, 2, 1024)),
        _update(bf16.narrow(0, 65, 1), 1),
    ]
    for update in updates:
        launcher = (update.tensors[0].numel(), *update.tensors)
        assert update.divisible == tuple(map(_launcher_marks_divisible, launcher)), update.divisible
    assert [update.divisible for update in updates] == [
        (True, True, True, True, True),
        (False, True, True, True, True),
        (True, False, True, True, True),
        (True, True, False, True, True),
        (True, True, True, True, True),
        (True, True, False, True, True),
        (False, False, True, True, True),
    ]
    p = torch.zeros(16, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="one specialization"):
        _specialization((_update(p, 1).divisible, _update(p, 1, grad=bf16.narrow(0, 1, 16)).divisible))


def test_fused_update_carries_its_param_step_scalars_and_seed():
    params = {f"w{i}": nn.Parameter(torch.zeros(32, dtype=torch.bfloat16)) for i in range(4)}
    groups = [
        {"params": [params["w0"], params["w1"]], "param_names": ["w0", "w1"], "weight_decay": 0.1},
        {
            "params": [params["w2"], params["w3"]],
            "param_names": ["w2", "w3"],
            "weight_decay": 0.0,
            "lr": 3e-3,
            "betas": (0.8, 0.95),
            "eps": 1e-6,
        },
    ]
    optimizer = AdamWBF16(groups, lr=1e-2, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.05)
    steps = {"w0": 1, "w1": 7, "w2": 2, "w3": 40}
    checked = 0
    for group in optimizer.param_groups:
        beta1, beta2 = group["betas"]
        lr, eps, wd = group["lr"], group["eps"], group["weight_decay"]
        for p, name in zip(group["params"], group["param_names"], strict=True):
            p.grad = torch.zeros_like(p)
            state = {"step": steps[name], "exp_avg": torch.zeros_like(p), "exp_avg_sq": torch.zeros_like(p)}
            update = _fused_update(p, name, state, group)
            step = steps[name]
            assert update.param is p
            assert [t.data_ptr() for t in update.tensors] == [
                t.data_ptr() for t in (p, p.grad, state["exp_avg"], state["exp_avg_sq"])
            ]
            assert update.hparams == (
                beta1,
                beta2,
                lr / (1.0 - beta1**step),
                math.sqrt(1.0 - beta2**step),
                eps,
                1.0 - lr * wd,
                1.0 - beta1,
                1.0 - beta2,
            ), name
            assert update.seed == sr_seed_pair(_SR_KEY, step, sr_param_index(name))[0], name
            checked += 1
    assert checked == 4


@pytest.mark.parametrize("major_minor", _CAPABILITIES, ids=lambda c: f"sm{c[0]}{c[1]}")
def test_hopper_and_blackwell_launch_many_tensors_at_once(capability, major_minor):
    capability(major_minor)
    expected = _MAX_TENSORS_PER_LAUNCH if major_minor in _MULTI_TENSOR_LAUNCH_CAPABILITIES else 1
    assert _tensors_per_launch(torch.device("cuda", 0)) == expected


@pytest.mark.parametrize(
    ("parameter", "major_minor", "named_step"),
    [
        (_CudaParameter, (10, 3), f"(SR, fused Triton step, up to {_MAX_TENSORS_PER_LAUNCH} per launch)"),
        (_CudaParameter, (9, 0), f"(SR, fused Triton step, up to {_MAX_TENSORS_PER_LAUNCH} per launch)"),
        (_CudaParameter, (8, 0), "(SR, fused Triton step, up to 1 per launch)"),
        (nn.Parameter, (10, 3), "(SR, eager step)"),
    ],
    ids=["sm103", "sm90", "sm80", "off_cuda"],
)
def test_the_build_line_names_the_step_the_bf16_params_take(capability, caplog, parameter, major_minor, named_step):
    """The launch width moves step time between GPUs."""
    capability(major_minor)
    model = nn.Module()
    model.weight = parameter(torch.zeros(4, 4, dtype=torch.bfloat16))
    args = types.SimpleNamespace(
        weight_decay=0.0, learning_rate=1e-3, adam_beta1=0.9, adam_beta2=0.95, adam_epsilon=1e-8
    )
    with caplog.at_level("INFO", logger=adamw_bf16.logger.name):
        adamw_bf16_optimizer_from_args(model, args, ["weight"])
    (line,) = [record.getMessage() for record in caplog.records if "AdamWBF16 optimizer" in record.getMessage()]
    assert named_step in line, line


@pytest.mark.parametrize("major_minor", [(10, 0), (9, 0), (8, 0)], ids=["sm100", "sm90", "sm80"])
def test_step_launches_full_chunks_from_each_steps_tensors(monkeypatch, capability, major_minor):
    """Grads reallocated between steps (an FSDP2 reshard) are addressed where they now live."""
    capability(major_minor)
    launches = []
    monkeypatch.setattr(
        adamw_bf16,
        "_launch_fused",
        lambda updates, index, _, __, scale, ___, table_size: launches.append((updates[:], index, scale, table_size)),
    )
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)
    # Two full launches of the aligned key go out mid-step and leave it empty; the odd-sized key ends partial.
    cap = _MAX_TENSORS_PER_LAUNCH
    sizes = [32] * (cap - 6) + [33] * 5 + [0] + [32] * (cap + 6) + [33] * 5
    params = [_CudaParameter(torch.zeros(n, dtype=torch.bfloat16)) for n in sizes]
    optimizer = AdamWBF16([(f"w{i}", p) for i, p in enumerate(params)], lr=1e-2)

    for step in (1, 2):
        # Allocated while the previous grads still live, so every grad moves.
        grads = [torch.randn(n).bfloat16() for n in sizes]
        moved = [
            p.grad is None or p.grad.data_ptr() != g.data_ptr()
            for p, g in zip(params, grads, strict=True)
            if g.numel()
        ]
        assert all(moved), "a grad kept its storage, so a stale table would go unseen"
        for p, grad in zip(params, grads, strict=True):
            p.grad = grad
        versions = [p._version for p in params]
        scale = torch.tensor(0.5) if step == 2 else None
        if scale is not None:
            optimizer.defer_grad_scale(scale)
        launches.clear()
        optimizer.step()

        aligned = [id(p) for p, n in zip(params, sizes, strict=True) if n == 32]
        odd = [id(p) for p, n in zip(params, sizes, strict=True) if n == 33]
        if major_minor in _MULTI_TENSOR_LAUNCH_CAPABILITIES:
            cap = _MAX_TENSORS_PER_LAUNCH
            expected = [aligned[:cap], aligned[cap : 2 * cap], odd]
        else:
            expected = [[id(p)] for p, n in zip(params, sizes, strict=True) if n]
        assert [[id(update.param) for update in updates] for updates, _, _, _ in launches] == expected, step
        width = _MAX_TENSORS_PER_LAUNCH if major_minor in _MULTI_TENSOR_LAUNCH_CAPABILITIES else 1
        assert {table_size for *_, table_size in launches} == {width}, "every launch searches the device's full table"
        assert all(
            launched is None if scale is None else torch.equal(launched, scale) for _, _, launched, _ in launches
        ), "every launch, the ones sent mid-step included, takes the step's deferred scale"
        assert [p._version for p in params] == [v + 1 for v in versions], "every fused param's version moves"
        for updates, index, _, _ in launches:
            rows = index.tolist()
            assert rows[_ROW_SEED] == [update.seed for update in updates]
            for row, role in zip(_ROLE_ROWS, range(4), strict=True):
                base = updates[0].tensors[role]
                for update, offset in zip(updates, rows[row], strict=True):
                    tensor = update.tensors[role]
                    assert base.data_ptr() + offset * tensor.element_size() == tensor.data_ptr()
            assert [update.tensors[1].data_ptr() for update in updates] == [
                update.param.grad.data_ptr() for update in updates
            ]


@pytest.mark.parametrize("deferred", [False, True], ids=["plain", "clip_and_guard"])
def test_a_changing_set_of_gradients_compiles_one_variant_per_specialization(monkeypatch, capability, deferred):
    """An EP rank whose local experts get no tokens holds no gradient, so the count moves per step. Run on sm_103;
    elsewhere every launch steps one tensor."""
    capability((10, 3))
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)
    kernel = adamw_bf16._adam_bf16_sr_kernel
    bind = create_function_from_signature(kernel.signature, kernel.params, BaseBackend)
    count_arg = kernel.arg_names.index("num_tensors")
    launches: list[tuple[int, int, tuple]] = []
    step = 0

    class _Launcher:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                _, specialization, options = bind(*args, **kwargs)
                launches.append((step, args[count_arg], (tuple(specialization), tuple(sorted(options.items())))))

            return launch

    monkeypatch.setattr(adamw_bf16, "_adam_bf16_sr_kernel", _Launcher())
    sizes = [32] * 300 + [33] * 5
    params = [_CudaParameter(torch.zeros(n, dtype=torch.bfloat16)) for n in sizes]
    optimizer = AdamWBF16([(f"w{i}", p) for i, p in enumerate(params)], lr=1e-2)
    # The 32-element key steps 300, 272, 257, 300 and 200 tensors, the 33-element key 5, 5, 5, 1 and 2.
    with_grads = [range(305), range(28, 305), range(43, 305), range(301), [*range(100, 300), 303, 304]]
    for step, indices in enumerate(with_grads, start=1):
        for p in params:
            p.grad = None
        for i in indices:
            params[i].grad = torch.ones_like(params[i])
        if deferred:
            optimizer.defer_grad_scale(torch.tensor(0.5))
            optimizer.skip_next_step_if(torch.tensor(False))
        optimizer.step()
        if deferred:
            optimizer.settle_step(False)

    counts = [sorted(n for at, n, _ in launches if at == s) for s in range(1, len(with_grads) + 1)]
    assert len({tuple(c) for c in counts}) == len(with_grads), f"the launches did not change between steps: {counts}"
    first = {key for at, _, key in launches if at == 1}
    later = {key for at, _, key in launches if at > 1} - first
    assert len(first) == 2 and not later, (
        f"{len(first)} variants for the step's 2 specializations, and later steps key {len(later)} more"
    )


@pytest.mark.parametrize(
    ("grad_dtype", "has_scale", "divisible", "has_skip", "target"),
    _COMPILED_CELLS,
    ids=[
        f"{g}-{'scale' if s else 'no_scale'}-{''.join(str(int(f)) for f in d)}-{'skip' if k else 'no_skip'}-sm{t.arch}"
        for g, s, d, k, t in _COMPILED_CELLS
    ],
)
def test_compiled_kernel_matches_a_lone_tensor_launch(grad_dtype, has_scale, divisible, has_skip, target):
    """The PTX schedule may place ops around the table loads and block loop; the skip flag adds its one read and
    changes nothing else."""
    scale_ptr = "*fp32" if has_scale else f"*{grad_dtype}"
    oracle_signature = {
        "p_ptr": "*bf16",
        "grad_ptr": f"*{grad_dtype}",
        **dict.fromkeys(("ea_ptr", "easq_ptr"), "*bf16"),
        **dict.fromkeys(
            ("beta1", "beta2", "step_size", "bc2_sqrt", "eps", "wd_factor", "one_minus_beta1", "one_minus_beta2"),
            "fp32",
        ),
        "n_elements": "i32",
        "seed": "i32",
        "grad_scale_ptr": scale_ptr,
        "HAS_GRAD_SCALE": "constexpr",
        "BLOCK_SIZE": "constexpr",
    }
    roles = [name for name, flag in zip(("p", "grad", "ea", "easq"), divisible[1:], strict=True) if flag]
    oracle = _compiled_asm(
        _per_parameter_kernel,
        target,
        oracle_signature,
        {"HAS_GRAD_SCALE": has_scale, "BLOCK_SIZE": SR_BLOCK_SIZE},
        (*(f"{role}_ptr" for role in roles), "grad_scale_ptr", *(("n_elements",) if divisible[0] else ())),
    )
    specialization = _specialization([divisible])
    fused_signature = {
        "p_base": "*bf16",
        "grad_base": f"*{grad_dtype}",
        **dict.fromkeys(("ea_base", "easq_base"), "*bf16"),
        "index_table": "*i64",
        "hparam_table": "*fp32",
        "num_tensors": "i32",
        "grad_scale_ptr": scale_ptr,
        "skip_ptr": "*i1",
        **dict.fromkeys(
            (
                "HAS_GRAD_SCALE",
                "HAS_SKIP",
                *specialization,
                "TABLE_SIZE",
                "BLOCKS_PER_PROGRAM",
                "BLOCK_SIZE",
                "HAS_WEIGHT_DECAY",
            ),
            "constexpr",
        ),
    }
    # The launcher marks each base by the launch's first tensor of that role, which shares the role's flag.
    fused = _compiled_asm(
        _adam_bf16_sr_kernel,
        target,
        fused_signature,
        {
            "HAS_GRAD_SCALE": has_scale,
            "HAS_SKIP": has_skip,
            "TABLE_SIZE": _MAX_TENSORS_PER_LAUNCH
            if divmod(target.arch, 10) in _MULTI_TENSOR_LAUNCH_CAPABILITIES
            else 1,
            "BLOCKS_PER_PROGRAM": _BLOCKS_PER_PROGRAM,
            "BLOCK_SIZE": SR_BLOCK_SIZE,
            "HAS_WEIGHT_DECAY": True,
            **specialization,
        },
        (*(f"{role}_base" for role in roles), "index_table", "hparam_table", "grad_scale_ptr"),
        maxnreg=_ADAM_MAX_REGISTERS,
    )

    def data_accesses(ptx: str) -> collections.Counter:
        return collections.Counter(
            op for op in _GLOBAL_ACCESS.findall(ptx) if op not in _TABLE_LOADS and op != _SKIP_FLAG_LOAD
        )

    def float_ops(ptx: str) -> collections.Counter:
        return collections.Counter(op for op in _FLOAT_OP.findall(ptx) if ".f32" in op or ".bf16" in op)

    expected = data_accesses(oracle["ptx"])
    vectorized = divisible[0] and any(divisible[1:])
    assert any(".v" in op for op in expected) == vectorized, f"the oracle's specialization did not hold: {expected}"
    interned: dict = {}
    assert _store_dataflow(fused["ttgir"], interned) == _store_dataflow(oracle["ttgir"], interned)
    assert data_accesses(fused["ptx"]) == expected
    assert float_ops(fused["ptx"]) == float_ops(oracle["ptx"])
    assert _GLOBAL_ACCESS.findall(fused["ptx"]).count(_SKIP_FLAG_LOAD) == int(has_skip)


@pytest.mark.parametrize("target", _TARGETS, ids=[f"sm{t.arch}" for t in _TARGETS])
def test_compiled_bf16_kernel_no_weight_decay_omits_wd_mul(target):
    """Setting ``HAS_WEIGHT_DECAY=False`` drops the ``p * wd_factor`` multiply and its table read."""
    specialization = _specialization([(True, True, True, True, True)])
    signature = {
        "p_base": "*bf16",
        "grad_base": "*bf16",
        **dict.fromkeys(("ea_base", "easq_base"), "*bf16"),
        "index_table": "*i64",
        "hparam_table": "*fp32",
        "num_tensors": "i32",
        "grad_scale_ptr": "*bf16",
        "skip_ptr": "*i1",
        **dict.fromkeys(
            (
                "HAS_GRAD_SCALE",
                "HAS_SKIP",
                *specialization,
                "TABLE_SIZE",
                "BLOCKS_PER_PROGRAM",
                "BLOCK_SIZE",
                "HAS_WEIGHT_DECAY",
            ),
            "constexpr",
        ),
    }
    common = {
        "HAS_GRAD_SCALE": False,
        "HAS_SKIP": False,
        "TABLE_SIZE": _MAX_TENSORS_PER_LAUNCH,
        "BLOCKS_PER_PROGRAM": _BLOCKS_PER_PROGRAM,
        "BLOCK_SIZE": SR_BLOCK_SIZE,
        **specialization,
    }
    divisible = ("p_base", "grad_base", "ea_base", "easq_base", "index_table", "hparam_table", "grad_scale_ptr")
    with_wd = _compiled_asm(
        _adam_bf16_sr_kernel,
        target,
        signature,
        {**common, "HAS_WEIGHT_DECAY": True},
        divisible,
        maxnreg=_ADAM_MAX_REGISTERS,
    )
    no_wd = _compiled_asm(
        _adam_bf16_sr_kernel,
        target,
        signature,
        {**common, "HAS_WEIGHT_DECAY": False},
        divisible,
        maxnreg=_ADAM_MAX_REGISTERS,
    )
    wd_muls = with_wd["ttgir"].count("arith.mulf")
    no_wd_muls = no_wd["ttgir"].count("arith.mulf")
    assert no_wd_muls < wd_muls, f"expected HAS_WEIGHT_DECAY=False to drop arith.mulf ({no_wd_muls} vs {wd_muls})"
    wd_table_loads = _GLOBAL_ACCESS.findall(with_wd["ptx"]).count("ld.global.b32")
    no_wd_table_loads = _GLOBAL_ACCESS.findall(no_wd["ptx"]).count("ld.global.b32")
    assert no_wd_table_loads < wd_table_loads, (
        f"expected HAS_WEIGHT_DECAY=False to drop wd_factor table load ({no_wd_table_loads} vs {wd_table_loads})"
    )
    assert "st.local" not in no_wd["ptx"] and "ld.local" not in no_wd["ptx"]


def test_lookup_matches_the_block_scan_interpreted():
    assert probe_findings(_LOOKUP_PROBE, _LOOKUP_MARKER) == []


def test_fused_kernel_matches_per_parameter_kernel_interpreted():
    assert probe_findings(_PROBE, _MARKER) == []


def test_fused_first_step_lands_where_float64_adamw_does_interpreted():
    """At beta2 0.999 and 0.9999: ``p = -lr`` under a negative gradient lands on 0 after step 1."""
    assert probe_findings(_CANCELLATION_PROBE, _FIRST_STEP_MARKER) == []


def test_fused_first_step_matches_the_eager_step_interpreted():
    """At beta2 0.99999, against the eager step, which takes 1 - beta from the float64 betas."""
    assert probe_findings(_FUSED_VS_EAGER_PROBE, _FIRST_STEP_MARKER) == []


def test_fused_fp32_kernel_matches_eager_step_interpreted():
    assert probe_findings(_FP32_PROBE, _FP32_MARKER) == []


@pytest.mark.parametrize("grad_ty", ["*fp32", "*bf16"], ids=["gfp32", "gbf16"])
@pytest.mark.parametrize("has_weight_decay", [False, True], ids=["wd0", "wd"])
@pytest.mark.parametrize("target", [GPUTarget("cuda", 90, 32), GPUTarget("cuda", 100, 32)], ids=["sm90", "sm100"])
def test_compiled_fp32_kernel_vectorizes_without_spills(target, has_weight_decay, grad_ty):
    """Aligned fp32 AdamW compiles to 128-bit v4 global accesses with zero local-memory register spills."""
    specialization = _specialization([(True, True, True, True, True)])
    signature = {
        "p_base": "*fp32",
        "grad_base": grad_ty,
        "ea_base": "*fp32",
        "easq_base": "*fp32",
        "index_table": "*i64",
        "hparam_table": "*fp32",
        "num_tensors": "i32",
        "grad_scale_ptr": "*fp32",
        "skip_ptr": "*i1",
        **dict.fromkeys(
            (
                "HAS_GRAD_SCALE",
                "HAS_SKIP",
                "HAS_WEIGHT_DECAY",
                *specialization,
                "TABLE_SIZE",
                "BLOCKS_PER_PROGRAM",
                "BLOCK_SIZE",
            ),
            "constexpr",
        ),
    }
    asm = _compiled_asm(
        _adam_fp32_kernel,
        target,
        signature,
        {
            "HAS_GRAD_SCALE": True,
            "HAS_SKIP": True,
            "HAS_WEIGHT_DECAY": has_weight_decay,
            "TABLE_SIZE": _MAX_FP32_TENSORS_PER_LAUNCH,
            "BLOCKS_PER_PROGRAM": _ADAM_FP32_BLOCKS_PER_PROGRAM,
            "BLOCK_SIZE": SR_BLOCK_SIZE,
            **specialization,
        },
        ("p_base", "grad_base", "ea_base", "easq_base", "index_table", "hparam_table", "grad_scale_ptr"),
        num_warps=_ADAM_FP32_NUM_WARPS,
        maxnreg=_ADAM_FP32_MAX_REGISTERS,
    )
    ptx = asm["ptx"]
    assert re.search(r"ld\.global[\w.:]*\.v4\.b32", ptx), "expected vectorized v4.b32 global loads"
    assert re.search(r"st\.global[\w.:]*\.v4\.b32", ptx), "expected vectorized v4.b32 global stores"
    assert "st.local" not in ptx and "ld.local" not in ptx, "fp32 AdamW spilled registers to local memory"


def test_step_routes_cuda_fp32_and_bf16_params_to_separate_fused_launches(monkeypatch, capability):
    capability((9, 0))
    launches = []
    monkeypatch.setattr(
        adamw_bf16,
        "_launch_fused",
        lambda updates, *_: launches.append([u.tensors[0].dtype for u in updates]),
    )
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)
    bf16_params = [_CudaParameter(torch.zeros(32, dtype=torch.bfloat16)) for _ in range(3)]
    fp32_params = [_CudaParameter(torch.zeros(32, dtype=torch.float32)) for _ in range(4)]
    all_params = bf16_params + fp32_params
    for p in all_params:
        p.grad = torch.ones_like(p)
    optimizer = AdamWBF16([(f"w{i}", p) for i, p in enumerate(all_params)], lr=1e-2)
    versions = [p._version for p in all_params]
    optimizer.step()
    assert sorted(launches, key=len) == [[torch.bfloat16] * 3, [torch.float32] * 4]
    assert [p._version for p in all_params] == [v + 1 for v in versions]


def test_sr_first_seeds_matches_scalar_sr_first_seed():
    indices = [sr_param_index(f"layer.{i}.weight") for i in range(256)]
    indices_u64 = np.array(indices, dtype=np.uint64)
    for step in (1, 7, 1024):
        step_seed = sr_step_seed(_SR_KEY, step)
        expected = [sr_first_seed(step_seed, idx) for idx in indices]
        assert sr_first_seeds(step_seed, indices_u64).tolist() == expected


def test_steady_step_plan_reuses_plan_and_invalidates_on_mutations(monkeypatch, capability):
    """Steady-state stepping reuses static tables across moved grads/LR changes, rolls back skipped steps, leaks no
    state on clear/load, and falls back cleanly on alignment or missing-grad mutations."""
    capability((10, 0))
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)
    recorded = []

    class _Recorder:
        def __init__(self, tag: str):
            self.tag = tag

        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                recorded.append((self.tag, grid, args[4].clone(), args[5].clone(), args[6], dict(kwargs)))

            return launch

    monkeypatch.setattr(adamw_bf16, "_adam_bf16_sr_kernel", _Recorder("bf16"))
    monkeypatch.setattr(adamw_bf16, "_adam_fp32_kernel", _Recorder("fp32"))

    p_bf16_a = _CudaParameter(torch.zeros(32, dtype=torch.bfloat16))
    p_bf16_b = _CudaParameter(torch.zeros(32, dtype=torch.bfloat16))
    p_fp32_a = _CudaParameter(torch.zeros(32, dtype=torch.float32))
    p_fp32_b = _CudaParameter(torch.zeros(32, dtype=torch.float32))
    p_empty = _CudaParameter(torch.zeros(0, dtype=torch.float32))
    params = [p_bf16_a, p_bf16_b, p_fp32_a, p_fp32_b, p_empty]
    groups = [
        {"params": [p_bf16_a, p_fp32_a, p_empty], "param_names": ["b0", "f0", "e0"], "weight_decay": 0.1},
        {"params": [p_bf16_b, p_fp32_b], "param_names": ["b1", "f1"], "weight_decay": 0.0},
    ]
    optimizer = AdamWBF16(groups, lr=1e-2)

    for p in params:
        p.grad = torch.ones_like(p)
    optimizer.step()
    plan1 = optimizer._step_plan
    assert plan1 is not None and len(recorded) == 2

    # Step 2: move every grad to a new buffer, change LR, and arm a skip flag -> reuses plan1 with O(1) skip.
    recorded.clear()
    new_grads = [torch.ones_like(p) for p in params]
    for p, g in zip(params, new_grads, strict=True):
        p.grad = g
    optimizer.param_groups[0]["lr"] = 2e-2
    optimizer.skip_next_step_if(torch.tensor(True))
    optimizer.step()
    assert optimizer._step_plan is plan1
    assert optimizer._state_before_step is None and optimizer._step_only_groups is not None
    assert len(recorded) == 2
    bf16_rec = next(r for r in recorded if r[0] == "bf16")
    fp32_rec = next(r for r in recorded if r[0] == "fp32")
    assert bf16_rec[2].tolist()[_ROW_SEED] == [
        sr_seed_pair(_SR_KEY, 2, sr_param_index("b0"))[0],
        sr_seed_pair(_SR_KEY, 2, sr_param_index("b1"))[0],
    ]
    assert bf16_rec[5]["HAS_SKIP"] is True and bf16_rec[5]["HAS_WEIGHT_DECAY"] is True
    assert fp32_rec[5]["HAS_SKIP"] is True and fp32_rec[5]["HAS_WEIGHT_DECAY"] is True
    assert math.isclose(fp32_rec[3][2, 0].item(), 2e-2 / (1.0 - 0.9**2), rel_tol=1e-6)
    optimizer.settle_step(skipped=True)
    assert all(optimizer.state[p]["step"] == 1 for p in params)

    # Step 3: unaligned grad breaks alignment invariant -> invalidates plan1 and rebuilds cleanly.
    unaligned_buf = torch.ones(64, dtype=torch.bfloat16)
    p_bf16_b.grad = unaligned_buf.narrow(0, 1, 32)
    optimizer.step()
    assert optimizer._step_plan is not None and optimizer._step_plan is not plan1
    assert all(optimizer.state[p]["step"] == 2 for p in params)

    # Step 4: missing grad rebuilds a steady plan tracking no_grad_params (e.g. text-only VLM steps where vision
    # weights have grad=None), reuses it while grad stays None, and invalidates when grad reappears.
    p_fp32_b.grad = None
    optimizer.step()
    plan3 = optimizer._step_plan
    assert plan3 is not None and plan3 is not plan1 and plan3.no_grad_params == (p_fp32_b,)
    assert all(optimizer.state[p]["step"] == 3 for p in params)

    optimizer.step()
    assert optimizer._step_plan is plan3
    assert all(optimizer.state[p]["step"] == 4 for p in params)

    # Clearing state releases old tensors immediately (no strong refs in _step_plan or _param_cache).
    p_fp32_b.grad = torch.ones_like(p_fp32_b)
    optimizer.step()
    assert optimizer._step_plan is not None and optimizer._step_plan is not plan3
    assert optimizer._step_plan.no_grad_params == ()
    assert all(optimizer.state[p]["step"] == 5 for p in params)
    old_ea = weakref.ref(optimizer.state[p_fp32_a]["exp_avg"])
    optimizer.state.clear()
    assert old_ea() is None


def test_defer_param_grad_scale_composes_and_reuses_steady_plan(monkeypatch, capability):
    """Per-subset deferred scaling composes multiplicatively with global clip scale, preserves O(1) steady-plan
    reuse across value changes, clears on zero_grad/clear_deferred_grad_scale, and fails loud on unknown params."""
    # Vectorized in-place sr_first_seeds stays bit-exact against scalar sr_first_seed.
    step_seed = sr_step_seed(_SR_KEY, 7)
    idxs = [sr_param_index(f"layer.{i}.weight") for i in range(16)]
    got_seeds = sr_first_seeds(step_seed, np.array(idxs, dtype=np.uint64)).tolist()
    assert got_seeds == [sr_first_seed(step_seed, idx) for idx in idxs]

    capability((10, 0))
    assert _launch_cap(torch.device("cuda", 0), True) == _MAX_FP32_TENSORS_PER_LAUNCH
    assert _launch_cap(torch.device("cuda", 0), False) == _MAX_TENSORS_PER_LAUNCH

    # 1. Numerical parity on CPU eager path: subset 1/8 + global clip (both call orders) matches in-place pre-scale.
    torch.manual_seed(0)
    p_non_ep_a = torch.nn.Parameter(torch.randn(32, dtype=torch.float32))
    p_ep_a = torch.nn.Parameter(torch.randn(32, dtype=torch.float32))
    p_non_ep_b = torch.nn.Parameter(p_non_ep_a.detach().clone())
    p_ep_b = torch.nn.Parameter(p_ep_a.detach().clone())
    opt_a = AdamWBF16([{"params": [p_non_ep_a, p_ep_a], "param_names": ["n", "e"]}], lr=1e-2, use_triton=False)
    opt_b = AdamWBF16([{"params": [p_non_ep_b, p_ep_b], "param_names": ["n", "e"]}], lr=1e-2, use_triton=False)

    g_non_ep = torch.randn(32, dtype=torch.float32)
    g_ep = torch.randn(32, dtype=torch.float32)
    clip = torch.tensor(0.375, dtype=torch.float32)
    for order in (0, 1):
        p_non_ep_a.grad = g_non_ep.clone()
        p_ep_a.grad = g_ep.clone()
        p_non_ep_b.grad = g_non_ep.clone() * clip
        p_ep_b.grad = (g_ep.clone() * 0.125) * clip
        if order == 0:
            opt_a.defer_param_grad_scale((p_ep_a,), 0.125)
            opt_a.defer_grad_scale(clip)
        else:
            opt_a.defer_grad_scale(clip)
            opt_a.defer_param_grad_scale((p_ep_a,), 0.125)
        opt_a.step()
        opt_b.step()
        assert torch.equal(p_non_ep_a.detach(), p_non_ep_b.detach())
        assert torch.equal(p_ep_a.detach(), p_ep_b.detach())

    # Unknown param fails loud; zero_grad clears deferred scales.
    stranger = torch.nn.Parameter(torch.zeros(16, dtype=torch.float32))
    opt_a.defer_param_grad_scale((stranger,), 0.125)
    with pytest.raises(ValueError, match="not owned"):
        opt_a.step()
    opt_a.defer_param_grad_scale((p_ep_a,), 0.125)
    opt_a.zero_grad()
    assert opt_a._grad_scale is None and not opt_a._param_grad_scales

    # 2. Steady-state CUDA launch partitioning by scale_slot & O(1) reuse when scale values change.
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)
    recorded = []

    class _Rec:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                recorded.append((args[6], args[7].item() if kwargs["HAS_GRAD_SCALE"] else None, dict(kwargs)))

            return launch

    monkeypatch.setattr(adamw_bf16, "_adam_fp32_kernel", _Rec())
    pa = _CudaParameter(torch.zeros(32, dtype=torch.float32))
    pb = _CudaParameter(torch.zeros(32, dtype=torch.float32))
    ep_subset = (pb,)
    opt = AdamWBF16([{"params": [pa, pb], "param_names": ["a", "b"]}], lr=1e-2)
    pa.grad = torch.ones_like(pa)
    pb.grad = torch.ones_like(pb)
    opt.defer_param_grad_scale(ep_subset, 0.125)
    opt.step()
    plan1 = opt._step_plan
    assert plan1 is not None and len(recorded) == 2
    assert {r[1] for r in recorded} == {None, 0.125}
    assert {r[2]["TABLE_SIZE"] for r in recorded} == {_MAX_FP32_TENSORS_PER_LAUNCH}
    assert {r[2]["BLOCKS_PER_PROGRAM"] for r in recorded} == {_ADAM_FP32_BLOCKS_PER_PROGRAM}

    # Step 2: same tuple identity with different clip + subset value reuses plan1 without rebuilding.
    recorded.clear()
    pa.grad = torch.ones_like(pa)
    pb.grad = torch.ones_like(pb)
    opt.defer_param_grad_scale(ep_subset, 0.25)
    opt.defer_grad_scale(torch.tensor(0.5))
    opt.step()
    assert opt._step_plan is plan1
    assert {r[1] for r in recorded} == {0.5, 0.125}


def fused_fp32_kernel_mismatches(device: str) -> list[str]:
    """Step :data:`_FP32_CASE` through the fused fp32 kernel against eager fp32 AdamW: unscaled, scaled, and skipped
    with non-finite gradients."""
    generator = torch.Generator().manual_seed(11)
    fused_roles: list[list[torch.Tensor]] = [[], [], [], []]
    oracle_roles: list[list[torch.Tensor]] = [[], [], [], []]
    for n, _, _, grad_dtype in _FP32_CASE:
        p0 = (torch.randn(n, generator=generator) * 0.05).to(device=device, dtype=torch.float32)
        g0 = torch.randn(n, generator=generator).to(device=device, dtype=grad_dtype)
        ea0 = (torch.randn(n, generator=generator) * 1e-3).to(device=device, dtype=torch.float32)
        easq0 = (torch.rand(n, generator=generator) * 1e-6).to(device=device, dtype=torch.float32)
        for role, tensor in enumerate((p0, g0, ea0, easq0)):
            fused_roles[role].append(tensor.clone())
            oracle_roles[role].append(tensor.clone())

    mismatches = []
    scenarios = (
        ("unscaled", None, None),
        # Power-of-two scale avoids TRITON_INTERPRET's RTZ vs PyTorch's RNE bf16 rounding drift on CPU.
        ("scaled", torch.tensor(0.25, device=device, dtype=torch.float32), None),
        ("skip_true", None, torch.tensor(True, device=device, dtype=torch.bool)),
        ("skip_false", None, torch.tensor(False, device=device, dtype=torch.bool)),
    )
    for label, grad_scale, skip in scenarios:
        if skip is not None and bool(skip.item()):
            before = [[t.clone() for t in role] for role in fused_roles]
            for g in fused_roles[1]:
                if g.numel():
                    g.view(-1)[0] = float("nan")
                    g.view(-1)[-1] = float("inf")
        else:
            before = None
        launches: dict[tuple, list[_FusedUpdate]] = collections.defaultdict(list)
        for i, (n, step, wd, _) in enumerate(_FP32_CASE):
            bc2_sqrt = math.sqrt(1.0 - BETAS[1] ** step)
            step_size = LR / (1.0 - BETAS[0] ** step)
            tensors = tuple(role[i] for role in fused_roles)
            hparams = (
                BETAS[0],
                BETAS[1],
                step_size,
                1.0 / bc2_sqrt,
                EPS,
                1.0 - LR * wd,
                1.0 - BETAS[0],
                1.0 - BETAS[1],
            )
            update = _FusedUpdate(tensors[0], tensors, hparams, 0, _divisibility(tensors))
            if n:
                launches[update.group_key].append(update)
            if before is None and n:
                p_o, g_o, ea_o, easq_o = (role[i] for role in oracle_roles)
                if grad_scale is not None:
                    scaled = (g_o * grad_scale.to(g_o.dtype)).to(g_o.dtype).float()
                else:
                    scaled = g_o.float()
                ea_o.mul_(BETAS[0]).add_(scaled, alpha=1.0 - BETAS[0])
                easq_o.mul_(BETAS[1]).addcmul_(scaled, scaled, value=1.0 - BETAS[1])
                if wd != 0.0:
                    p_o.mul_(1.0 - LR * wd)
                denom = (easq_o.sqrt() / bc2_sqrt).add_(EPS)
                p_o.addcdiv_(ea_o, denom, value=-step_size)
        for live in launches.values():
            index, hparams, num_programs = _launch_tables(live)
            _launch_fused(
                live, index.to(device), hparams.to(device), num_programs, grad_scale, skip, _MAX_TENSORS_PER_LAUNCH
            )
        if before is not None:
            for role, name in ((0, "param"), (2, "exp_avg"), (3, "exp_avg_sq")):
                for i, (expected, got) in enumerate(zip(before[role], fused_roles[role], strict=True)):
                    if not torch.equal(expected, got):
                        mismatches.append(f"{label} {name}[{i}] modified under skip=True")
            # Restore finite gradients for the subsequent skip_false step.
            for i in range(len(_FP32_CASE)):
                fused_roles[1][i].copy_(oracle_roles[1][i])
        else:
            for role, name in ((0, "param"), (2, "exp_avg"), (3, "exp_avg_sq")):
                for i, (expected, got) in enumerate(zip(oracle_roles[role], fused_roles[role], strict=True)):
                    if not torch.allclose(expected, got, rtol=1e-6, atol=1e-7):
                        diff = (expected - got).abs().max().item() if expected.numel() else 0.0
                        mismatches.append(f"{label} {name}[{i}] max_abs_diff={diff:.3e}")
    return mismatches


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
