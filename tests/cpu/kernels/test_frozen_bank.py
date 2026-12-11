"""Frozen NVFP4/MXFP8 expert banks: dequantization against the release's own arithmetic, and the grouped GEMM against
the same GEMM over the dequantized bf16 weight, forward and input gradient, bitwise."""

import gc
import logging
import weakref
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from halo.kernels.lowp import dequant_triton, frozen_bank
from halo.kernels.lowp.dequant_triton import FUSED_DEQUANT_BLOCK, dequantize_bank_triton, supports_fused_dequant
from halo.kernels.lowp.frozen_bank import (
    FrozenExpertBank,
    clear_persistent_bank_cache,
    frozen_bank_grouped_mm,
    warm_fused_dequant_kernels,
)
from tests.common.repo import probe_findings

# e2m1 codes 0..15, low nibble first: what the Inkling 2 release, and every engine serving it, decodes.
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
_NVFP4_DENOMINATOR = 448.0 * 6.0


def _random_nvfp4_bank(experts: int, n: int, k: int, seed: int = 0, *, groups: int = 0) -> FrozenExpertBank:
    """A global scale per expert, or with ``groups`` one per expert and row group, ``[E, groups]``."""
    generator = torch.Generator().manual_seed(seed)
    data = torch.randint(0, 256, (experts, n, k // 2), dtype=torch.uint8, generator=generator)
    # Positive, finite e4m3 block scales spread over several binades.
    scales = (torch.rand((experts, n, k // 16), generator=generator) * 4 + 0.25).to(torch.float8_e4m3fn)
    amax = torch.rand((experts, groups) if groups else (experts,), generator=generator) * 3 + 0.5
    return FrozenExpertBank("nvfp4", data, scales, amax / _NVFP4_DENOMINATOR)


def _random_mxfp8_bank(experts: int, n: int, k: int, seed: int = 0) -> FrozenExpertBank:
    generator = torch.Generator().manual_seed(seed)
    data = (torch.randn((experts, n, k), generator=generator) * 50).to(torch.float8_e4m3fn)
    scales = torch.randint(118, 130, (experts, n, k // 32), dtype=torch.uint8, generator=generator)
    return FrozenExpertBank("mxfp8", data, scales)


def _reference_nvfp4(bank: FrozenExpertBank) -> torch.Tensor:
    """The release arithmetic written out: code x e4m3 block scale x the global scale of the row's expert and group
    (group ``n // (N / G)``), rounded once to bf16."""
    lut = torch.tensor(_E2M1)
    codes = torch.stack([bank.data & 15, bank.data >> 4], dim=-1).long().flatten(-2)
    values = lut[codes]
    block = bank.scales.float().repeat_interleave(16, dim=-1)
    per_expert = bank.global_scale.reshape(bank.num_experts, -1)
    rows = torch.arange(bank.out_features)
    per_row = per_expert[:, rows // (bank.out_features // per_expert.shape[1])]
    # Block scale times global first, then the element, as ModelOpt's dequantize and every engine multiply them.
    return (values * (block * per_row[:, :, None])).to(torch.bfloat16)


def _reference_mxfp8(bank: FrozenExpertBank) -> torch.Tensor:
    block = torch.exp2(bank.scales.float() - 127).repeat_interleave(32, dim=-1)
    return (bank.data.float() * block).to(torch.bfloat16)


def test_nvfp4_dequantization_matches_the_release_arithmetic():
    bank = _random_nvfp4_bank(experts=6, n=8, k=64)
    actual = bank.dequantize_linear()
    expected = _reference_nvfp4(bank)
    assert actual.shape == (6, 8, 64)
    assert expected.abs().max() > 0
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_nvfp4_low_nibble_is_the_first_element():
    """0x71 holds code 1 (0.5) low and code 7 (6.0) high; a swapped decode reads 6.0 first."""
    data = torch.full((1, 1, 8), 0x71, dtype=torch.uint8)
    scales = torch.ones((1, 1, 1), dtype=torch.float8_e4m3fn)
    bank = FrozenExpertBank("nvfp4", data, scales, torch.ones(1))
    row = bank.dequantize_linear()[0, 0, :2].float()
    assert row.tolist() == [0.5, 6.0]


def test_nvfp4_global_scale_is_per_expert():
    bank = _random_nvfp4_bank(experts=2, n=4, k=32)
    doubled = FrozenExpertBank("nvfp4", bank.data, bank.scales, bank.global_scale * torch.tensor([1.0, 2.0]))
    base, scaled = bank.dequantize_linear().float(), doubled.dequantize_linear().float()
    torch.testing.assert_close(scaled[0], base[0], rtol=0, atol=0)
    torch.testing.assert_close(scaled[1], base[1] * 2, rtol=0, atol=0)


def test_a_per_half_global_dequantizes_as_the_release_arithmetic():
    """Muse Spark's fused gate/up: one global scale per expert and half, column 0 the gate rows, column 1 the up."""
    bank = _random_nvfp4_bank(experts=5, n=8, k=64, groups=2)
    assert not torch.equal(bank.global_scale[:, 0], bank.global_scale[:, 1]), "premise: the halves differ"
    torch.testing.assert_close(bank.dequantize_linear(), _reference_nvfp4(bank), rtol=0, atol=0)
    torch.testing.assert_close(bank.dequantize_linear(1, 4), _reference_nvfp4(bank)[1:4], rtol=0, atol=0)


@pytest.mark.parametrize(("column", "scaled_rows"), [(0, slice(0, 4)), (1, slice(4, 8))], ids=["gate", "up"])
def test_each_global_column_scales_only_its_own_half(column, scaled_rows):
    bank = _random_nvfp4_bank(experts=3, n=8, k=32, groups=2)
    factor = torch.ones(2)
    factor[column] = 2.0
    scaled = FrozenExpertBank("nvfp4", bank.data, bank.scales, bank.global_scale * factor)
    base, moved = bank.dequantize_linear().float(), scaled.dequantize_linear().float()
    kept_rows = slice(4, 8) if column == 0 else slice(0, 4)
    assert base[:, scaled_rows].abs().max() > 0
    torch.testing.assert_close(moved[:, scaled_rows], base[:, scaled_rows] * 2, rtol=0, atol=0)
    torch.testing.assert_close(moved[:, kept_rows], base[:, kept_rows], rtol=0, atol=0)


def test_a_one_column_global_dequantizes_as_the_per_expert_one_bit_for_bit():
    """Inkling 2's ``[E]`` and ``[E, 1]`` are one arithmetic."""
    bank = _random_nvfp4_bank(experts=6, n=8, k=64)
    column = FrozenExpertBank("nvfp4", bank.data, bank.scales, bank.global_scale[:, None])
    assert torch.equal(column.dequantize_linear().view(torch.int16), bank.dequantize_linear().view(torch.int16))


def test_mxfp8_dequantization_matches_the_release_arithmetic():
    bank = _random_mxfp8_bank(experts=5, n=8, k=96)
    torch.testing.assert_close(bank.dequantize_linear(), _reference_mxfp8(bank), rtol=0, atol=0)


def test_chunked_dequantization_equals_one_pass():
    """The chunk loop must cover every expert exactly once, including a short tail chunk."""
    bank = _random_nvfp4_bank(experts=7, n=4, k=32)
    torch.testing.assert_close(bank.dequantize_linear(), _reference_nvfp4(bank), rtol=0, atol=0)
    torch.testing.assert_close(bank.dequantize_linear(2, 7), _reference_nvfp4(bank)[2:7], rtol=0, atol=0)


@pytest.mark.parametrize(
    "bad",
    [
        lambda: FrozenExpertBank("nvfp4", torch.zeros(2, 4, 16, dtype=torch.uint8), torch.zeros(2, 4, 2), None),
        lambda: FrozenExpertBank("mxfp8", torch.zeros(2, 4, 32), torch.zeros(2, 4, 1), torch.ones(2)),
        lambda: FrozenExpertBank(
            "nvfp4", torch.zeros(2, 4, 16, dtype=torch.uint8), torch.zeros(2, 4, 3), torch.ones(2)
        ),
        lambda: FrozenExpertBank(
            "nvfp4", torch.zeros(2, 4, 16, dtype=torch.uint8), torch.zeros(2, 4, 2), torch.ones(3)
        ),
        lambda: FrozenExpertBank("mxfp4", torch.zeros(2, 4, 16, dtype=torch.uint8), torch.zeros(2, 4, 1), None),
        lambda: FrozenExpertBank(
            "nvfp4", torch.zeros(2, 4, 16, dtype=torch.uint8), torch.zeros(2, 4, 2), torch.ones(2, 3)
        ),
        lambda: FrozenExpertBank(
            "nvfp4", torch.zeros(2, 4, 16, dtype=torch.uint8), torch.zeros(2, 4, 2), torch.ones(2, 0)
        ),
        lambda: FrozenExpertBank(
            "nvfp4", torch.zeros(2, 4, 16, dtype=torch.uint8), torch.zeros(2, 4, 2), torch.ones(3, 2)
        ),
        lambda: FrozenExpertBank(
            "nvfp4", torch.zeros(2, 4, 16, dtype=torch.uint8), torch.zeros(2, 4, 2), torch.ones(2, 2, 1)
        ),
    ],
    ids=[
        "nvfp4-no-global",
        "mxfp8-with-global",
        "scale-grid",
        "global-count",
        "unknown-format",
        "groups-not-dividing-rows",
        "no-groups",
        "grouped-global-count",
        "global-rank-3",
    ],
)
def test_malformed_banks_are_refused(bad):
    with pytest.raises(ValueError):
        bad()


class _CudaTensor(torch.Tensor):
    """A CPU tensor that reports CUDA, so the bank's CUDA branches run without a GPU; slices keep the class."""

    is_cuda = property(lambda self: True)


def _on_fake_cuda(bank: FrozenExpertBank) -> FrozenExpertBank:
    return FrozenExpertBank(bank.quant_format, bank.data.as_subclass(_CudaTensor), bank.scales, bank.global_scale)


@pytest.fixture
def fused_launches(monkeypatch):
    """The fused kernel replaced by a recorder of its arguments, which answers with the eager dequantization."""
    launches = []

    def record(data, scales, global_scale, quant_format):
        launches.append((data, scales, global_scale, quant_format))
        plain = FrozenExpertBank(quant_format, data.as_subclass(torch.Tensor), scales, global_scale)
        return plain.dequantize_linear()

    monkeypatch.setattr(frozen_bank, "dequantize_bank_triton", record)
    return launches


@pytest.mark.parametrize(
    ("on_cuda", "in_features", "expected"),
    [
        (True, FUSED_DEQUANT_BLOCK, True),
        (True, 18 * FUSED_DEQUANT_BLOCK, True),
        (True, FUSED_DEQUANT_BLOCK // 2, False),
        (True, FUSED_DEQUANT_BLOCK + 32, False),
        (False, FUSED_DEQUANT_BLOCK, False),
    ],
)
def test_the_fused_dequant_takes_cuda_banks_at_a_multiple_of_its_block(on_cuda, in_features, expected):
    data = torch.zeros((1, 1, in_features // 2), dtype=torch.uint8)
    assert supports_fused_dequant(data.as_subclass(_CudaTensor) if on_cuda else data, in_features) is expected


@pytest.mark.parametrize("in_features", [FUSED_DEQUANT_BLOCK, FUSED_DEQUANT_BLOCK // 2])
def test_the_fused_launcher_refuses_a_bank_its_predicate_rejects(in_features):
    """A CPU bank at the fused width is refused by the same rule the bank dispatches on, before any launch."""
    bank = _random_nvfp4_bank(experts=2, n=2, k=in_features)
    assert not supports_fused_dequant(bank.data, bank.in_features)
    with pytest.raises(ValueError, match=f"multiple of {FUSED_DEQUANT_BLOCK}"):
        dequantize_bank_triton(bank.data, bank.scales, bank.global_scale, "nvfp4")


def _random_per_half_nvfp4_bank(experts: int, n: int, k: int) -> FrozenExpertBank:
    return _random_nvfp4_bank(experts, n, k, groups=2)


@pytest.mark.parametrize(
    "make_bank",
    [_random_nvfp4_bank, _random_per_half_nvfp4_bank, _random_mxfp8_bank],
    ids=["nvfp4", "nvfp4-per-half", "mxfp8"],
)
def test_a_cuda_bank_hands_the_fused_kernel_its_expert_slices(make_bank, fused_launches):
    """Experts ``[2, 5)`` reach the kernel with their own rows of data, block scales and global scale."""
    plain = make_bank(6, 4, FUSED_DEQUANT_BLOCK)
    bank = _on_fake_cuda(plain)
    out = bank.dequantize_linear(2, 5)
    ((data, scales, global_scale, quant_format),) = fused_launches
    assert quant_format == plain.quant_format
    for launched, stored in ((data.as_subclass(torch.Tensor), plain.data), (scales, plain.scales)):
        assert torch.equal(launched.view(torch.uint8), stored[2:5].view(torch.uint8))
        assert not torch.equal(stored[2:5].view(torch.uint8), stored[:3].view(torch.uint8))
    if plain.global_scale is None:
        assert global_scale is None
    else:
        assert torch.equal(global_scale, plain.global_scale[2:5])
        assert not torch.equal(plain.global_scale[2:5], plain.global_scale[:3])
    torch.testing.assert_close(out, plain.dequantize_linear()[2:5], rtol=0, atol=0)


def test_a_cuda_bank_off_the_fused_width_warns_once_and_dequantizes_eagerly(fused_launches, caplog, monkeypatch):
    monkeypatch.setattr(frozen_bank, "_eager_cuda_banks_warned", set())
    plain = _random_nvfp4_bank(experts=3, n=4, k=FUSED_DEQUANT_BLOCK // 2)
    bank = _on_fake_cuda(plain)
    with caplog.at_level(logging.WARNING, logger=frozen_bank.__name__):
        first = bank.dequantize_linear()
        _on_fake_cuda(plain).dequantize_linear(1, 2)
    assert not fused_launches
    torch.testing.assert_close(first, _reference_nvfp4(plain), rtol=0, atol=0)
    (record,) = caplog.records
    assert f"K={FUSED_DEQUANT_BLOCK // 2}" in record.getMessage()
    assert f"multiple of {FUSED_DEQUANT_BLOCK}" in record.getMessage()


def test_a_cpu_bank_takes_the_eager_path_without_a_warning(fused_launches, caplog, monkeypatch):
    monkeypatch.setattr(frozen_bank, "_eager_cuda_banks_warned", set())
    bank = _random_nvfp4_bank(experts=2, n=4, k=FUSED_DEQUANT_BLOCK // 2)
    with caplog.at_level(logging.WARNING, logger=frozen_bank.__name__):
        bank.dequantize_linear()
    assert not fused_launches and not caplog.records


def test_the_warm_up_launches_one_expert_per_format_and_width(fused_launches):
    """Two layers' banks of one format and width share a binary, so the second launches nothing; an eager bank (CPU,
    or off the fused width) launches nothing either."""
    wide, narrow = 2 * FUSED_DEQUANT_BLOCK, FUSED_DEQUANT_BLOCK
    banks = [
        _on_fake_cuda(_random_nvfp4_bank(3, 2, wide)),
        _on_fake_cuda(_random_nvfp4_bank(3, 2, narrow)),
        _on_fake_cuda(_random_nvfp4_bank(3, 2, wide, seed=1)),
        _on_fake_cuda(_random_mxfp8_bank(3, 2, narrow)),
        _random_mxfp8_bank(3, 2, wide),
        _on_fake_cuda(_random_mxfp8_bank(3, 2, FUSED_DEQUANT_BLOCK // 2)),
    ]
    warm_fused_dequant_kernels(iter(banks))
    launched = [
        (quant_format, data.shape[0], data.shape[2] * (2 if quant_format == "nvfp4" else 1))
        for data, _scales, _global_scale, quant_format in fused_launches
    ]
    assert launched == [("nvfp4", 1, wide), ("nvfp4", 1, narrow), ("mxfp8", 1, narrow)]


@pytest.mark.parametrize(
    ("kernel", "argument", "setting"),
    (
        (dequant_triton._mxfp8_bank_kernel, "scales_ptr", "do_not_specialize_on_alignment"),
        (dequant_triton._nvfp4_bank_kernel, "global_ptr", "do_not_specialize_on_alignment"),
        (dequant_triton._nvfp4_bank_kernel, "rows_per_scale", "do_not_specialize"),
    ),
)
def test_a_one_expert_slice_runs_the_binary_its_bank_warmed(kernel, argument, setting):
    """Triton compiles per 16-byte alignment of a pointer and per class of an integer (1, a multiple of 16, neither).
    A slice's MXFP8 scales start a multiple of 8 bytes into the bank and its NVFP4 global scale a multiple of 4, and
    a one-row expert hands in a count of 1; unspecialized, each runs the binary the warm-up compiled."""
    params = {param.name: param for param in kernel.params}
    assert getattr(params[argument], setting)


_INTERPRETED_MARKER = "DEQUANT_MISMATCHES:"
_INTERPRETED_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.common.dequant_kernel_reference import interpreted_dequant_findings
print({_INTERPRETED_MARKER!r} + "|".join(interpreted_dequant_findings()))
"""


def test_the_kernel_reads_each_rows_global_from_its_group():
    """The launcher and the kernel source under Triton's interpreter, in a fresh process: a per-expert global, one
    column, Spark's two halves and four groups, whole banks and expert slices, against the written-out arithmetic."""
    assert probe_findings(_INTERPRETED_PROBE, _INTERPRETED_MARKER) == []


def _grouped_inputs(bank: FrozenExpertBank, rows_per_expert: tuple[int, ...]):
    generator = torch.Generator().manual_seed(1)
    x = torch.randn((sum(rows_per_expert), bank.in_features), generator=generator).to(torch.bfloat16)
    offs = torch.tensor(rows_per_expert).cumsum(0).to(torch.int32)
    return x, offs


@pytest.mark.parametrize("make_bank", [_random_nvfp4_bank, _random_mxfp8_bank], ids=["nvfp4", "mxfp8"])
def test_grouped_mm_matches_the_dequantized_weight_forward_and_input_grad(make_bank):
    """Same kernel, same bf16 weight: the bank path must be bitwise the GEMM over the dequantized tensor, and give
    the weight no gradient."""
    bank = make_bank(4, 16, 64)
    rows = (3, 0, 5, 2)  # an expert routed nothing
    x, offs = _grouped_inputs(bank, rows)
    weight = bank.dequantize_linear().transpose(1, 2)

    x_bank = x.clone().requires_grad_(True)
    x_ref = x.clone().requires_grad_(True)
    out_bank = frozen_bank_grouped_mm(x_bank, bank, offs=offs)
    out_ref = F.grouped_mm(x_ref, weight, offs=offs)
    torch.testing.assert_close(out_bank, out_ref, rtol=0, atol=0)

    cotangent = torch.randn(out_ref.shape, generator=torch.Generator().manual_seed(2)).to(torch.bfloat16)
    out_bank.backward(cotangent)
    out_ref.backward(cotangent)
    assert x_ref.grad.abs().max() > 0
    torch.testing.assert_close(x_bank.grad, x_ref.grad, rtol=0, atol=0)
    assert not bank.data.requires_grad and bank.data.grad is None


@pytest.mark.parametrize("make_bank", [_random_nvfp4_bank, _random_mxfp8_bank], ids=["nvfp4", "mxfp8"])
@pytest.mark.parametrize("use_reentrant", [True, False], ids=["reentrant", "non_reentrant"])
def test_recompute_reuses_dequantized_weight_into_backward(make_bank, use_reentrant, monkeypatch):
    """Under both reentrant and non-reentrant gradient checkpointing, Pass 2 recompute keeps the dequantized weight
    for the layer's immediate backward, cutting dequantizations from 3 to 2 while staying bitwise identical and
    leaving zero retained entries after backward."""
    bank = make_bank(4, 16, 64)
    x, offs = _grouped_inputs(bank, (3, 0, 5, 2))
    cotangent = torch.randn((x.shape[0], bank.out_features), generator=torch.Generator().manual_seed(3)).to(
        torch.bfloat16
    )

    weight = bank.dequantize_linear().transpose(1, 2)
    x_ref = x.clone().requires_grad_(True)
    out_ref = F.grouped_mm(x_ref, weight, offs=offs)
    out_ref.backward(cotangent)

    dequant_calls = 0
    original = FrozenExpertBank.dequantize_linear

    def counted(self, start=0, end=None):
        nonlocal dequant_calls
        dequant_calls += 1
        return original(self, start, end)

    monkeypatch.setattr(FrozenExpertBank, "dequantize_linear", counted)

    # Checkpoint: Pass 1 forward (1) + Pass 2 recompute (1) + backward reuse (0) = 2.
    x_gc = x.clone().requires_grad_(True)
    out_gc = torch.utils.checkpoint.checkpoint(
        lambda t: frozen_bank_grouped_mm(t, bank, offs=offs), x_gc, use_reentrant=use_reentrant
    )
    assert dequant_calls == 1
    out_gc.backward(cotangent)
    assert dequant_calls == 2
    assert not frozen_bank._recompute_cache
    torch.testing.assert_close(out_gc, out_ref, rtol=0, atol=0)
    torch.testing.assert_close(x_gc.grad, x_ref.grad, rtol=0, atol=0)

    # When memory headroom is tight, recompute cleanly falls back to a 3rd dequant in backward.
    dequant_calls = 0
    monkeypatch.setattr(frozen_bank, "_has_recompute_cache_headroom", lambda _w, _a=0, **_kw: False)
    x_tight = x.clone().requires_grad_(True)
    out_tight = torch.utils.checkpoint.checkpoint(
        lambda t: frozen_bank_grouped_mm(t, bank, offs=offs), x_tight, use_reentrant=use_reentrant
    )
    out_tight.backward(cotangent)
    assert dequant_calls == 3
    torch.testing.assert_close(x_tight.grad, x_ref.grad, rtol=0, atol=0)


def test_non_gc_and_retain_graph_do_not_retain_weights(monkeypatch):
    """Outside checkpoint recompute, forward never retains weights; ``retain_graph=True`` re-dequantizes cleanly."""
    bank = _random_nvfp4_bank(4, 16, 64)
    x, offs = _grouped_inputs(bank, (3, 0, 5, 2))
    cotangent = torch.randn((x.shape[0], bank.out_features), generator=torch.Generator().manual_seed(4)).to(
        torch.bfloat16
    )
    weight = bank.dequantize_linear().transpose(1, 2)
    x_ref = x.clone().requires_grad_(True)
    F.grouped_mm(x_ref, weight, offs=offs).backward(cotangent)

    dequant_calls = 0
    original = FrozenExpertBank.dequantize_linear

    def counted(self, start=0, end=None):
        nonlocal dequant_calls
        dequant_calls += 1
        return original(self, start, end)

    monkeypatch.setattr(FrozenExpertBank, "dequantize_linear", counted)
    x_nogc = x.clone().requires_grad_(True)
    out_nogc = frozen_bank_grouped_mm(x_nogc, bank, offs=offs)
    assert dequant_calls == 1
    out_nogc.backward(cotangent, retain_graph=True)
    assert dequant_calls == 2
    out_nogc.backward(cotangent)
    assert dequant_calls == 3
    torch.testing.assert_close(x_nogc.grad, x_ref.grad * 2, rtol=0, atol=0)


@pytest.mark.parametrize("make_bank", [_random_nvfp4_bank, _random_mxfp8_bank], ids=["nvfp4", "mxfp8"])
def test_persistent_cache_admits_after_warmup_pins_prefix_and_invalidates_on_mutation_or_gc(make_bank, monkeypatch):
    """Steps 1-2 run uncached; step 3 admits banks inside budget (prefix pinned without thrashing); step 4 hits with
    zero dequants; in-place buffer mutations invalidate immediately; GC drops the cached tensor and hit count."""
    clear_persistent_bank_cache()
    try:
        banks = [make_bank(4, 16, 64, seed=10), make_bank(4, 16, 64, seed=11)]
        bank_a_id, bank_b_id = id(banks[0].data), id(banks[1].data)
        x, offs = _grouped_inputs(banks[0], (3, 0, 5, 2))
        cotangent = torch.randn((x.shape[0], banks[0].out_features), generator=torch.Generator().manual_seed(5)).to(
            torch.bfloat16
        )

        w_a = banks[0].dequantize_linear().transpose(1, 2)
        w_b = banks[1].dequantize_linear().transpose(1, 2)
        x_ref = x.clone().requires_grad_(True)
        out_ref_a = F.grouped_mm(x_ref, w_a, offs=offs)
        out_ref_a.backward(cotangent)
        grad_ref_a = x_ref.grad.clone()

        # Budget fits exactly one bank (banks[0]) so banks[1] stays uncached and never evicts banks[0].
        bank_nbytes = w_a.numel() * w_a.element_size()
        monkeypatch.setattr(frozen_bank, "_resolve_persistent_budget", lambda _dev: (bank_nbytes, 0))

        calls = {"a": 0, "b": 0}
        original = FrozenExpertBank.dequantize_linear

        def counted(self, start=0, end=None):
            if id(self.data) == bank_a_id:
                calls["a"] += 1
            elif id(self.data) == bank_b_id:
                calls["b"] += 1
            return original(self, start, end)

        monkeypatch.setattr(FrozenExpertBank, "dequantize_linear", counted)

        # Inference (no_grad) forwards and repeated passes inside one forward must not advance the warmup step count.
        with torch.no_grad():
            for _ in range(5):
                frozen_bank_grouped_mm(x, banks[0], offs=offs)
        assert not frozen_bank._persistent_cache
        assert all(completed == 0 for _, completed, _ in frozen_bank._bank_step_state.values())

        out_loop = None
        for _ in range(3):
            x_loop = x.clone().requires_grad_(True)
            out_loop = frozen_bank_grouped_mm(x_loop, banks[0], offs=offs)
        out_loop.backward(cotangent)
        out_loop = None
        assert not frozen_bank._persistent_cache
        clear_persistent_bank_cache()

        warmup_steps = frozen_bank._PERSISTENT_CACHE_MIN_COMPLETED_STEPS
        per_step_a, per_step_b = [], []
        for _step in range(warmup_steps + 2):
            calls["a"] = calls["b"] = 0
            xa = x.clone().requires_grad_(True)
            out_a = torch.utils.checkpoint.checkpoint(
                lambda t, b=banks[0]: frozen_bank_grouped_mm(t, b, offs=offs), xa, use_reentrant=True
            )
            out_a.backward(cotangent)
            torch.testing.assert_close(out_a, out_ref_a, rtol=0, atol=0)
            torch.testing.assert_close(xa.grad, grad_ref_a, rtol=0, atol=0)

            xb = x.clone().requires_grad_(True)
            out_b = torch.utils.checkpoint.checkpoint(
                lambda t, b=banks[1]: frozen_bank_grouped_mm(t, b, offs=offs), xb, use_reentrant=True
            )
            out_b.backward(cotangent)
            torch.testing.assert_close(out_b, F.grouped_mm(x, w_b, offs=offs), rtol=0, atol=0)
            per_step_a.append(calls["a"])
            per_step_b.append(calls["b"])

        # Warmup steps: 2 dequants each (fwd + recompute reuse). Next step: 1 (admits in fwd). Final step: 0.
        assert per_step_a == [2] * warmup_steps + [1, 0], f"unexpected bank_a dequant schedule: {per_step_a}"
        assert per_step_b == [2] * (warmup_steps + 2), f"bank_b should stay uncached outside budget: {per_step_b}"
        assert len(frozen_bank._persistent_cache) == 1

        # In-place mutation of data (nvfp4) or scales (mxfp8) invalidates the pinned entry immediately.
        if banks[0].quant_format == "nvfp4":
            banks[0].data.bitwise_xor_(1)
        else:
            banks[0].scales.add_(1)
        expected_mut = F.grouped_mm(x, banks[0].dequantize_linear().transpose(1, 2), offs=offs)
        calls["a"] = 0
        out_mut = frozen_bank_grouped_mm(x, banks[0], offs=offs)
        assert calls["a"] == 1
        torch.testing.assert_close(out_mut, expected_mut, rtol=0, atol=0)

        # HALO_FROZEN_BANK_CACHE=0 bypasses the pinned entry.
        monkeypatch.setenv("HALO_FROZEN_BANK_CACHE", "0")
        calls["a"] = 0
        out_off = frozen_bank_grouped_mm(x, banks[0], offs=offs)
        assert calls["a"] == 1
        torch.testing.assert_close(out_off, expected_mut, rtol=0, atol=0)
        monkeypatch.delenv("HALO_FROZEN_BANK_CACHE")

        # Collecting the banks drops cached weights and hit counters via weakref finalizer.
        out_a = out_b = out_mut = out_off = None
        banks.clear()
        gc.collect()
        assert not frozen_bank._persistent_cache
        assert not frozen_bank._persistent_cache_bytes
        assert not frozen_bank._bank_step_state
        assert not frozen_bank._bank_registered_bytes
    finally:
        clear_persistent_bank_cache()


def test_persistent_budget_gates_sub_bank_and_admits_late_suffix(monkeypatch):
    """When spare VRAM cannot fit even the smallest registered bank, persistent budget resolves to 0; once spare VRAM
    fits at least one bank, suffix (late/MXFP8) layers are admitted first and Step-1 warmup peaks do not pollute the
    steady-state budget."""
    clear_persistent_bank_cache()
    try:
        gib = 1 << 30
        dev = torch.device("cuda:0")
        keys = []
        for i in range(6):
            key = (0, i + 1, i + 101, 0, "nvfp4", (96, 4608, 2304), torch.bfloat16)
            keys.append(key)
            frozen_bank._bank_registered_bytes[key] = 50 * gib

        # Spare VRAM (4 GiB) smaller than smallest bank (50 GiB) -> gated to 0.
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d: (10 * gib, 141 * gib))
        monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _d: 131 * gib)
        monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda _d: 131 * gib)
        budget, headroom = frozen_bank._resolve_persistent_budget(dev)
        assert headroom == int(141 * gib * frozen_bank._PERSISTENT_CACHE_HEADROOM_FRACTION)
        assert budget == 0
        assert not frozen_bank._persistent_allowed_keys[0]

        # Steady-state peak allocated observed on final warmup step ignores inflated Step-1 max_memory_reserved.
        frozen_bank._persistent_device_budget.clear()
        frozen_bank._persistent_device_peak_allocated[0] = 100 * gib
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d: (11 * gib, 141 * gib))
        monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _d: 130 * gib)
        monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda _d: 135 * gib)
        monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _d: 96 * gib)
        frozen_bank._bank_registered_bytes[keys[-1]] = 4 * gib
        budget_h200, headroom_h200 = frozen_bank._resolve_persistent_budget(dev)
        expected_h200 = 141 * gib - (100 * gib + frozen_bank._PERSISTENT_CACHE_ALLOCATOR_SLACK_BYTES) - headroom_h200
        assert budget_h200 == expected_h200
        assert keys[-1] in frozen_bank._persistent_allowed_keys[0]

        # 120 GiB spare (fits 2 of 6 50 GiB banks) -> suffix keys[4], keys[5] admitted, NOT early keys[0], keys[1].
        clear_persistent_bank_cache()
        for key in keys:
            frozen_bank._bank_registered_bytes[key] = 50 * gib
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d: (143 * gib, 288 * gib))
        monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _d: 145 * gib)
        monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda _d: 145 * gib)
        budget_b300, headroom_b300 = frozen_bank._resolve_persistent_budget(dev)
        assert budget_b300 == 288 * gib - 145 * gib - headroom_b300
        assert frozen_bank._persistent_allowed_keys[0] == {keys[4], keys[5]}

        # Steady-state polling at usable - allocated == headroom must not fire cudaMemGetInfo on every call.
        mem_info_calls = [0]

        def counted_mem_info(_d):
            mem_info_calls[0] += 1
            return (10 * gib, 141 * gib)

        frozen_bank._persistent_cache_bytes[0] = 20 * gib
        frozen_bank._persistent_device_usable_total[0] = 141 * gib
        frozen_bank._persistent_device_headroom[0] = 6 * gib
        frozen_bank._persistent_device_poll_count[0] = 0
        monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _d: 135 * gib)
        monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _d: 135 * gib)
        monkeypatch.setattr(torch.cuda, "mem_get_info", counted_mem_info)
        for _ in range(10):
            frozen_bank._observe_and_evict_persistent(dev)
        assert mem_info_calls[0] == 0
        # Cached usable_total also skips cudaMemGetInfo when headroom has >=1 GiB cushion.
        assert frozen_bank._has_prefetch_headroom(dev, 2 * gib, extra_bytes=1 * gib)
        assert mem_info_calls[0] == 0

        # Activity-scaled budget: small activations (<384 MiB) use 2% headroom + 1 GiB slack; large activations scale up.
        clear_persistent_bank_cache()
        frozen_bank._bank_registered_bytes[keys[-1]] = 2 * gib
        frozen_bank._persistent_device_peak_allocated[0] = 100 * gib
        frozen_bank._persistent_device_max_act_bytes[0] = 128 << 20
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d: (11 * gib, 141 * gib))
        monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _d: 130 * gib)
        monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _d: 96 * gib)
        budget_small, headroom_small = frozen_bank._resolve_persistent_budget(dev)
        assert headroom_small == int(141 * gib * frozen_bank._PERSISTENT_CACHE_SMALL_ACT_HEADROOM_FRACTION)
        assert budget_small == 141 * gib - (100 * gib + frozen_bank._PERSISTENT_CACHE_MIN_SLACK_BYTES) - headroom_small

        frozen_bank._persistent_device_budget.clear()
        frozen_bank._persistent_device_max_act_bytes[0] = 1 * gib
        budget_large, headroom_large = frozen_bank._resolve_persistent_budget(dev)
        assert headroom_large == int(141 * gib * frozen_bank._PERSISTENT_CACHE_HEADROOM_FRACTION)
        assert budget_large == 141 * gib - (100 * gib + 3 * gib) - headroom_large

        # evict_persistent_for_headroom drops pinned banks on demand when free VRAM dips below required_bytes.
        t_ev = torch.empty(1)
        frozen_bank._persistent_cache[keys[-1]] = frozen_bank._PersistentEntry(
            data_id=id(t_ev),
            data_ref=weakref.ref(t_ev),
            scales_ref=weakref.ref(t_ev),
            global_ref=None,
            data_ver=0,
            scales_ver=0,
            global_ver=0,
            weight=t_ev,
            nbytes=2 * gib,
            device_index=0,
            finalizer=weakref.finalize(t_ev, lambda: None),
        )
        frozen_bank._persistent_cache_bytes[0] = 2 * gib
        monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _d: 140 * gib)
        monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _d: 140 * gib)
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d: (1 * gib, 141 * gib))
        monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
        assert frozen_bank.evict_persistent_for_headroom(dev, 2 * gib)
        assert frozen_bank._persistent_cache_bytes.get(0, 0) == 0
    finally:
        clear_persistent_bank_cache()


def test_persistent_cache_survives_two_pass_layer_warmup_and_evicts_lowest_first(monkeypatch):
    """Two synthetic forward+grad kernel-warmup passes per layer on step 1 must not trigger premature budget
    resolution before all layers register and two real training steps finish; and low-VRAM eviction drops the lowest
    cached layer first so the peak-saving final layer stays pinned longest."""
    clear_persistent_bank_cache()
    try:
        banks = [_random_nvfp4_bank(4, 16, 64, seed=20 + i) for i in range(6)]
        x, offs = _grouped_inputs(banks[0], (3, 0, 5, 2))
        cotangent = torch.randn((x.shape[0], banks[0].out_features), generator=torch.Generator().manual_seed(6)).to(
            torch.bfloat16
        )
        bank_nbytes = banks[0].num_experts * banks[0].out_features * banks[0].in_features * torch.bfloat16.itemsize
        budget_calls: list[int] = []

        def fake_budget(_dev: torch.device) -> tuple[int, int]:
            total = sum(frozen_bank._bank_registered_bytes.values())
            budget_calls.append(total)
            # Sub-threshold budget (0 bytes) -> must resolve to 0 once all 6 register.
            return 0, 0

        monkeypatch.setattr(frozen_bank, "_resolve_persistent_budget", fake_budget)

        # Step 1: each layer runs 2 synthetic warmup forward+grad passes (like _warm_expert_gemm) then real forward.
        step1_outs = []
        for bank in banks:
            for _ in range(2):
                xw = x.clone().requires_grad_(True)
                torch.autograd.grad(frozen_bank_grouped_mm(xw, bank, offs=offs).sum(), xw)
            xr = x.clone().requires_grad_(True)
            step1_outs.append(
                torch.utils.checkpoint.checkpoint(
                    lambda t, b=bank: frozen_bank_grouped_mm(t, b, offs=offs), xr, use_reentrant=True
                )
            )
        assert not budget_calls, f"budget resolved prematurely during step 1 forward: {budget_calls}"
        assert not frozen_bank._persistent_cache
        for out in reversed(step1_outs):
            out.backward(cotangent)

        # Step 2: real training step still uncached (captures steady-state peak with optimizer states).
        step2_outs = []
        for bank in banks:
            xr = x.clone().requires_grad_(True)
            step2_outs.append(
                torch.utils.checkpoint.checkpoint(
                    lambda t, b=bank: frozen_bank_grouped_mm(t, b, offs=offs), xr, use_reentrant=True
                )
            )
        assert not budget_calls, f"budget resolved prematurely during step 2 forward: {budget_calls}"
        for out in reversed(step2_outs):
            out.backward(cotangent)

        # Step 3: budget resolves seeing ALL 6 registered banks.
        xr = x.clone().requires_grad_(True)
        frozen_bank_grouped_mm(xr, banks[0], offs=offs).backward(cotangent)
        assert budget_calls and budget_calls[0] == 6 * bank_nbytes
        assert not frozen_bank._persistent_cache

        # Defense-in-depth: low-VRAM eviction drops earliest-inserted (lowest) layers first, keeping the final peak
        # layer pinned longest.
        clear_persistent_bank_cache()
        gib = 1 << 30
        dev = torch.device("cuda:0")
        keys = []
        for i in range(3):
            key = (0, i + 1, i + 101, 0, "nvfp4", (96, 4608, 2304), torch.bfloat16)
            keys.append(key)
            frozen_bank._bank_registered_bytes[key] = 4 * gib
        dummy_tensors = [torch.empty(1) for _ in range(3)]
        for i in range(3):
            key = keys[i]
            t = dummy_tensors[i]
            fin = weakref.finalize(t, lambda: None)
            frozen_bank._persistent_cache[key] = frozen_bank._PersistentEntry(
                data_id=id(t),
                data_ref=weakref.ref(t),
                scales_ref=weakref.ref(t),
                global_ref=None,
                data_ver=0,
                scales_ver=0,
                global_ver=0,
                weight=t,
                nbytes=4 * gib,
                device_index=0,
                finalizer=fin,
            )
        frozen_bank._persistent_allowed_keys[0] = set(keys)
        frozen_bank._persistent_cache_bytes[0] = 12 * gib
        frozen_bank._persistent_device_usable_total[0] = 140 * gib
        frozen_bank._persistent_device_headroom[0] = 12 * gib
        frozen_bank._persistent_device_budget[0] = 12 * gib
        # live_free = 5 GiB < 0.75 * 12 = 9 GiB -> evicting 2 earliest banks (keys[0], keys[1]) restores live_free to
        # 13 GiB (>= 12 GiB) while keeping keys[2] (the final peak layer) pinned.
        monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _d: 135 * gib)
        monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _d: 135 * gib)
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d: (5 * gib, 140 * gib))
        monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
        frozen_bank._observe_and_evict_persistent(dev)
        assert list(frozen_bank._persistent_cache.keys()) == [keys[2]]
        assert frozen_bank._persistent_allowed_keys[0] == {keys[2]}
        assert frozen_bank._persistent_cache_bytes[0] == 4 * gib
        assert frozen_bank._persistent_device_budget[0] == 4 * gib
    finally:
        clear_persistent_bank_cache()


def test_recompute_cache_headroom_scales_for_first_vs_final_projection(monkeypatch):
    """First projection (fused square gate/up) reserves sibling (half) + max(1 GiB, 3 * act_bytes); final projection
    (down_proj, when a sibling is already cached) needs only 512 MiB."""
    gib = 1 << 30
    mib = 1 << 20

    class _FakeCudaWeight:
        device = torch.device("cuda:0")
        ndim = 3
        shape = (96, 4608, 4608)
        nbytes = 4 * gib

    weight = _FakeCudaWeight()
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _d: 136 * gib)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _d: 136 * gib)
    try:
        with frozen_bank._recompute_cache_lock:
            frozen_bank._recompute_cache.clear()
        # First projection with default act_bytes needs 2 GiB (half of 4 GiB square fused GLU) + 1 GiB = 3 GiB.
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d: (3 * gib - 1, 141 * gib))
        assert not frozen_bank._has_recompute_cache_headroom(weight)
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d: (3 * gib, 141 * gib))
        assert frozen_bank._has_recompute_cache_headroom(weight)

        # With large MoE activations (e.g. 1 GiB mat_a), first projection reserves 2 GiB + 3 GiB = 5 GiB.
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d: (5 * gib - 1, 141 * gib))
        assert not frozen_bank._has_recompute_cache_headroom(weight, act_bytes=gib)
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d: (5 * gib, 141 * gib))
        assert frozen_bank._has_recompute_cache_headroom(weight, act_bytes=gib)

        # Final projection (1 entry already cached) reserves max(512 MiB, 6 * act_bytes) for unpermute backward.
        dummy = torch.empty(1)
        with frozen_bank._recompute_cache_lock:
            frozen_bank._recompute_cache[(1, 2, 3, "nvfp4", (1,))] = (weakref.ref(dummy), dummy)
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d: (512 * mib - 1, 141 * gib))
        assert not frozen_bank._has_recompute_cache_headroom(weight, act_bytes=0)
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d: (512 * mib, 141 * gib))
        assert frozen_bank._has_recompute_cache_headroom(weight, act_bytes=0)
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d: (6 * gib - 1, 141 * gib))
        assert not frozen_bank._has_recompute_cache_headroom(weight, act_bytes=gib)
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d: (6 * gib, 141 * gib))
        assert frozen_bank._has_recompute_cache_headroom(weight, act_bytes=gib)
    finally:
        with frozen_bank._recompute_cache_lock:
            frozen_bank._recompute_cache.clear()


def test_chained_prefetch_headroom_gating_and_cleanup(monkeypatch):
    """Chained ``next_bank`` prefetch honors ``extra_headroom_bytes``, leaves no leaked reference when allocation
    raises, and clears cleanly via ``clear_prefetched_frozen_bank``."""
    gib = 1 << 30
    dev = torch.device("cuda:0")
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _d: 135 * gib)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _d: 135 * gib)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d: (4 * gib, 141 * gib))
    assert frozen_bank._has_prefetch_headroom(dev, 2 * gib, extra_bytes=1 * gib)
    assert not frozen_bank._has_prefetch_headroom(dev, 2 * gib, extra_bytes=1 * gib + 1)

    bank_a = _random_nvfp4_bank(2, 16, 64, seed=41)
    bank_b = _random_nvfp4_bank(2, 16, 64, seed=42)
    try:
        # On CPU, prefetch_frozen_bank exits early without arming _chained_prefetch_next.
        assert not frozen_bank.prefetch_frozen_bank(bank_a, torch.bfloat16, n_tokens=256, next_bank=bank_b)
        assert not frozen_bank._chained_prefetch_next

        # Simulate a CUDA bank where torch.empty raises OOM: _chained_prefetch_next must not leak bank_b.
        class _FakeTensor:
            is_cuda = True
            device = dev
            dtype = torch.float32
            shape = (2, 16, 32)
            _version = 0

            def is_contiguous(self):
                return True

            def data_ptr(self):
                return 12345

            def record_stream(self, _s):
                pass

        fake_bank = FrozenExpertBank.__new__(FrozenExpertBank)
        object.__setattr__(fake_bank, "quant_format", "nvfp4")
        object.__setattr__(fake_bank, "data", _FakeTensor())
        object.__setattr__(fake_bank, "scales", _FakeTensor())
        object.__setattr__(fake_bank, "global_scale", _FakeTensor())

        monkeypatch.setattr(frozen_bank, "supports_fused_dequant", lambda *_a, **_kw: True)
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
        monkeypatch.setattr(torch.cuda, "current_stream", lambda _d: None)
        monkeypatch.setattr(frozen_bank, "ensure_dequant_dummy_offs", lambda _d: None)
        monkeypatch.setattr(frozen_bank, "_lookup_persistent_weight", lambda *_a, **_kw: None)
        monkeypatch.setattr(frozen_bank, "_has_prefetch_headroom", lambda *_a, **_kw: True)
        monkeypatch.setattr(torch, "empty", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("OOM")))
        with pytest.raises(RuntimeError, match="OOM"):
            frozen_bank.prefetch_frozen_bank(fake_bank, torch.bfloat16, n_tokens=256, next_bank=bank_b)
        assert not frozen_bank._chained_prefetch_next

        # When headroom is tight for bank_a itself, next_bank still arms and clears cleanly.
        monkeypatch.setattr(frozen_bank, "_has_prefetch_headroom", lambda *_a, **_kw: False)
        assert frozen_bank.prefetch_frozen_bank(fake_bank, torch.bfloat16, n_tokens=256, next_bank=bank_b)
        assert frozen_bank._pop_chained_prefetch_bank(fake_bank, torch.bfloat16) is bank_b
        assert frozen_bank._pop_chained_prefetch_bank(fake_bank, torch.bfloat16) is None

        assert frozen_bank.prefetch_frozen_bank(fake_bank, torch.bfloat16, n_tokens=256, next_bank=bank_b)
        frozen_bank.clear_prefetched_frozen_bank(dev)
        assert not frozen_bank._chained_prefetch_next
    finally:
        frozen_bank.clear_prefetched_frozen_bank()


def test_persistent_priority_prefers_unprefetched_and_mxfp8_and_evicts_in_reverse(monkeypatch):
    """Unprefetched banks (critical-path ``down_proj``) pin ahead of prefetched banks (``gate_up_proj``), MXFP8 pins
    ahead of NVFP4 within each group, suffix order is preserved within each tier, and eviction drops lowest-priority
    banks first."""
    clear_persistent_bank_cache()
    try:
        gib = 1 << 30
        dev = torch.device("cuda:0")
        k_gu_nv = (0, 1, 101, 0, "nvfp4", (96, 4608, 4608), torch.bfloat16)
        k_dn_nv = (0, 2, 102, 0, "nvfp4", (96, 4608, 2304), torch.bfloat16)
        k_gu_mx = (0, 3, 103, 0, "mxfp8", (96, 4608, 4608), torch.bfloat16)
        k_dn_mx_early = (0, 4, 104, 0, "mxfp8", (96, 4608, 2304), torch.bfloat16)
        k_dn_mx_late = (0, 5, 105, 0, "mxfp8", (96, 4608, 2304), torch.bfloat16)
        for key, sz in (
            (k_gu_nv, 4 * gib),
            (k_dn_nv, 2 * gib),
            (k_gu_mx, 4 * gib),
            (k_dn_mx_early, 2 * gib),
            (k_dn_mx_late, 2 * gib),
        ):
            frozen_bank._bank_registered_bytes[key] = sz
        frozen_bank._bank_was_prefetched[k_gu_nv] = 1
        frozen_bank._bank_was_prefetched[k_gu_mx] = 3

        # 6 GiB budget fits all three 2 GiB unprefetched banks (both MXFP8 then NVFP4), NOT prefetched 4 GiB banks.
        allowed_6 = frozen_bank._select_suffix_allowed_keys_locked(0, 6 * gib)
        assert allowed_6 == {k_dn_mx_late, k_dn_mx_early, k_dn_nv}

        # 2 GiB budget picks the latest unprefetched MXFP8 bank first.
        allowed_2 = frozen_bank._select_suffix_allowed_keys_locked(0, 2 * gib)
        assert allowed_2 == {k_dn_mx_late}

        # 10 GiB budget picks all three unprefetched banks (6 GiB) + prefetched MXFP8 (4 GiB), NOT prefetched NVFP4.
        allowed_10 = frozen_bank._select_suffix_allowed_keys_locked(0, 10 * gib)
        assert allowed_10 == {k_dn_mx_late, k_dn_mx_early, k_dn_nv, k_gu_mx}

        # Eviction must drop prefetched NVFP4 first, keeping unprefetched MXFP8 pinned.
        # Within the same unprefetched tier, smaller banks (down_proj 2 GiB) pin ahead of unprefetched larger banks (4 GiB).
        k_gu_nv_unpref = (0, 6, 106, 0, "nvfp4", (96, 4608, 4608), torch.bfloat16)
        frozen_bank._bank_registered_bytes[k_gu_nv_unpref] = 4 * gib
        assert frozen_bank._select_suffix_allowed_keys_locked(0, 6 * gib) == {k_dn_mx_late, k_dn_mx_early, k_dn_nv}
        frozen_bank._bank_registered_bytes.pop(k_gu_nv_unpref, None)

        # On 256+ GiB GPUs (e.g. B300 268 GiB usable), 4% headroom is capped at _PERSISTENT_CACHE_MAX_HEADROOM_BYTES (6 GiB).
        clear_persistent_bank_cache()
        frozen_bank._persistent_device_peak_allocated[0] = 150 * gib
        frozen_bank._persistent_device_max_act_bytes[0] = 512 << 20
        frozen_bank._bank_registered_bytes[k_dn_mx_late] = 2 * gib
        monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _d: 150 * gib)
        monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _d: 150 * gib)
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d: (118 * gib, 268 * gib))
        budget_b300, headroom_b300 = frozen_bank._resolve_persistent_budget(dev)
        assert headroom_b300 == frozen_bank._PERSISTENT_CACHE_MAX_HEADROOM_BYTES
        assert budget_b300 > 100 * gib
        clear_persistent_bank_cache()
        for key, sz in (
            (k_gu_nv, 4 * gib),
            (k_dn_nv, 2 * gib),
            (k_gu_mx, 4 * gib),
            (k_dn_mx_early, 2 * gib),
            (k_dn_mx_late, 2 * gib),
        ):
            frozen_bank._bank_registered_bytes[key] = sz
        frozen_bank._bank_was_prefetched[k_gu_nv] = 1
        frozen_bank._bank_was_prefetched[k_gu_mx] = 3

        dummy_tensors = [torch.zeros(1) for _ in range(3)]
        for t, (key, sz) in zip(
            dummy_tensors, ((k_dn_mx_late, 2 * gib), (k_gu_nv, 4 * gib), (k_gu_mx, 4 * gib)), strict=True
        ):
            frozen_bank._persistent_cache[key] = frozen_bank._PersistentEntry(
                data_id=id(t),
                data_ref=weakref.ref(t),
                scales_ref=weakref.ref(t),
                global_ref=None,
                data_ver=0,
                scales_ver=0,
                global_ver=0,
                weight=t,
                nbytes=sz,
                device_index=0,
                finalizer=weakref.finalize(t, lambda: None),
            )
        frozen_bank._persistent_allowed_keys[0] = {k_dn_mx_late, k_gu_nv, k_gu_mx}
        frozen_bank._persistent_cache_bytes[0] = 10 * gib
        frozen_bank._persistent_device_usable_total[0] = 140 * gib
        frozen_bank._persistent_device_headroom[0] = 10 * gib
        frozen_bank._persistent_device_budget[0] = 10 * gib
        monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _d: 133 * gib)
        monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _d: 133 * gib)
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d: (7 * gib, 140 * gib))
        monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
        # live_free = 7 GiB < 0.75 * 10 = 7.5 GiB -> evicting only k_gu_nv (+4 GiB) restores live_free to 11 GiB.
        frozen_bank._observe_and_evict_persistent(dev)
        assert set(frozen_bank._persistent_cache.keys()) == {k_dn_mx_late, k_gu_mx}
    finally:
        clear_persistent_bank_cache()


def test_prefetched_bank_does_not_double_count_extra_alloc_and_no_grad_bypasses_autograd(monkeypatch):
    """A bank already allocated by side-stream prefetch must pass ``extra_alloc_bytes=0`` to peak observation on the
    final warmup step, and ``torch.no_grad()`` must bypass ``_FrozenBankGroupedMM.apply`` with bit-identical output."""
    clear_persistent_bank_cache()
    try:
        bank = _random_nvfp4_bank(4, 16, 64, seed=77)
        x, offs = _grouped_inputs(bank, (3, 0, 5, 2))
        w_ref = bank.dequantize_linear().transpose(1, 2)
        expected = F.grouped_mm(x, w_ref, offs=offs)

        with torch.no_grad():
            out_ng = frozen_bank_grouped_mm(x, bank, offs=offs)
        assert not out_ng.requires_grad and out_ng.grad_fn is None
        torch.testing.assert_close(out_ng, expected, rtol=0, atol=0)

        # Simulate warmup step completed == MIN_COMPLETED_STEPS - 1 with a pre-populated prefetched weight.
        observed: list[tuple[bool, int]] = []

        def record_observe(_dev, *, observe_peak=False, extra_alloc_bytes=0, act_bytes=0, **_kw):
            observed.append((observe_peak, extra_alloc_bytes))

        monkeypatch.setattr(frozen_bank, "_observe_and_evict_persistent", record_observe)
        monkeypatch.setattr(frozen_bank, "_lookup_persistent_weight", lambda _b, _dt, **_kw: None)
        monkeypatch.setattr(frozen_bank, "_pop_prefetched_weight", lambda _b, _dt, **_kw: w_ref)
        monkeypatch.setattr(frozen_bank, "_maybe_store_persistent_weight", lambda _b, _w, _dt, **_kw: None)
        monkeypatch.setattr(frozen_bank, "_pop_chained_prefetch_bank", lambda _b, _dt, **_kw: None)
        monkeypatch.setattr(
            frozen_bank, "_bank_completed_steps", lambda _b, _dt: frozen_bank._PERSISTENT_CACHE_MIN_COMPLETED_STEPS - 1
        )
        monkeypatch.setattr(frozen_bank, "_device_key", lambda _d: 0)
        fake_bank = SimpleNamespace(
            data=SimpleNamespace(is_cuda=True, device=torch.device("cuda:0")),
            num_experts=bank.num_experts,
            out_features=bank.out_features,
            in_features=bank.in_features,
        )
        out_pref = frozen_bank._run_frozen_bank_grouped_mm_fwd(
            x, offs.to(torch.int32), fake_bank, need_input_grad=False
        )
        torch.testing.assert_close(out_pref, expected, rtol=0, atol=0)
        assert observed == [(True, 0)], f"prefetched bank double-counted extra_alloc_bytes: {observed}"
    finally:
        clear_persistent_bank_cache()


def test_symmetric_headroom_fast_path_and_cached_env_flag(monkeypatch):
    """``_has_cuda_headroom`` fast-paths both True and False when usable total is populated, refreshes on poll 64,
    and ``_cached_env_flag`` immediately observes ``monkeypatch.setenv``/``delenv`` and ``env_flag`` patches."""
    clear_persistent_bank_cache()
    gib = 1 << 30
    dev = torch.device("cuda:0")
    calls = 0
    free_state = [2 * gib]

    def fake_mem_get_info(_d):
        nonlocal calls
        calls += 1
        return free_state[0], 141 * gib

    try:
        frozen_bank._persistent_device_usable_total[0] = 141 * gib
        monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _d: 139 * gib)
        monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _d: 139 * gib)
        monkeypatch.setattr(torch.cuda, "mem_get_info", fake_mem_get_info)
        # est_free = 2 GiB, required = 4 GiB -> est_free + 1 GiB < required -> False fast-path for 63 calls!
        for _ in range(frozen_bank._PERSISTENT_MEM_POLL_INTERVAL - 1):
            assert not frozen_bank._has_cuda_headroom(dev, 4 * gib)
        assert calls == 0
        # 64th call refreshes usable_total via mem_get_info; simulate freed VRAM so call 65 fast-paths True!
        free_state[0] = 6 * gib
        assert frozen_bank._has_cuda_headroom(dev, 4 * gib)
        assert calls == 1
        assert frozen_bank._has_cuda_headroom(dev, 4 * gib)
        assert calls == 1
        # Inside uncertainty band [required - 1 GiB, required + 1 GiB): always queries mem_get_info.
        assert frozen_bank._has_cuda_headroom(dev, 6 * gib)
        assert calls == 2

        monkeypatch.setenv("HALO_FROZEN_BANK_CACHE", "0")
        assert not frozen_bank._uses_persistent_bank_cache()
        monkeypatch.setenv("HALO_FROZEN_BANK_CACHE", "1")
        assert frozen_bank._uses_persistent_bank_cache()
        monkeypatch.delenv("HALO_FROZEN_BANK_PREFETCH", raising=False)
        assert frozen_bank._uses_frozen_bank_prefetch()
        monkeypatch.setenv("HALO_FROZEN_BANK_PREFETCH", "0")
        assert not frozen_bank._uses_frozen_bank_prefetch()
    finally:
        clear_persistent_bank_cache()


def test_recompute_fwd_depth_clears_phantom_sibling_reserve(monkeypatch):
    """When ``gate_up_proj`` hits persistent cache (leaving ``_recompute_cache`` empty), ``down_proj`` still sees
    ``fwd_depth == 1`` and checks ``max(512 MiB, 6 * act_bytes)`` instead of reserving a phantom 1.9 GiB sibling."""
    clear_persistent_bank_cache()
    gib = 1 << 30
    mib = 1 << 20

    class _FakeDownWeight:
        device = torch.device("cuda:0")
        ndim = 3
        shape = (96, 2304, 4608)
        nbytes = 2 * gib

    weight = _FakeDownWeight()
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _d: 139 * gib)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _d: 139 * gib)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d: (600 * mib, 141 * gib))
    monkeypatch.setattr(frozen_bank, "_current_graph_task_id", lambda: 777)
    try:
        with frozen_bank._recompute_cache_lock:
            frozen_bank._recompute_callbacks_queued.add(777)
        # Depth 0 (gate_up_proj): needs 2 GiB sibling + 1 GiB = 3 GiB -> False at 600 MiB free.
        assert not frozen_bank._has_recompute_cache_headroom(weight, act_bytes=0)
        # Note first projection completed (even though persistent / skipped recompute cache).
        frozen_bank._note_recompute_fwd_proj(weight.device)
        # Depth 1 (down_proj): final projection only needs 512 MiB -> True at 600 MiB free!
        assert frozen_bank._has_recompute_cache_headroom(weight, act_bytes=0)
        # Backward entry resets depth for the next layer.
        fake_bank = SimpleNamespace(
            data=SimpleNamespace(device=weight.device, data_ptr=lambda: 1, shape=(1,)),
            scales=SimpleNamespace(data_ptr=lambda: 2),
            quant_format="nvfp4",
        )
        frozen_bank._pop_recompute_weight(fake_bank)
        assert not frozen_bank._has_recompute_cache_headroom(weight, act_bytes=0)
    finally:
        with frozen_bank._recompute_cache_lock:
            frozen_bank._recompute_callbacks_queued.discard(777)
            frozen_bank._recompute_fwd_depth.clear()
            frozen_bank._recompute_fwd_task_id.clear()
        clear_persistent_bank_cache()


def test_b300_small_act_persistent_headroom_capped_at_3gib(monkeypatch):
    """Small-act persistent headroom caps at 3 GiB on 268 GiB B300 (instead of 2% = 5.36 GiB)."""
    clear_persistent_bank_cache()
    gib = 1 << 30
    dev = torch.device("cuda:0")
    try:
        frozen_bank._persistent_device_max_act_bytes[0] = 128 << 20
        frozen_bank._persistent_device_peak_allocated[0] = 100 * gib
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d: (168 * gib, 268 * gib))
        monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _d: 100 * gib)
        monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _d: 100 * gib)
        _, headroom = frozen_bank._resolve_persistent_budget(dev)
        assert headroom == 3 * gib
    finally:
        clear_persistent_bank_cache()


def test_high_token_oom_guards_recompute_persistent_and_dual_prefetch(monkeypatch):
    """High-token (16k/32k/64k) OOM guards: ``down_proj`` reserves ``6 * act_bytes``, persistent cache scales slack
    and eviction floor with ``act_bytes``, and dual-bank prefetch enforces ``dual_extra_headroom_bytes``."""
    clear_persistent_bank_cache()
    gib = 1 << 30
    mib = 1 << 20
    dev = torch.device("cuda:0")
    try:
        # 1. Final projection (down_proj) recompute headroom requires 6 * act_bytes (not 4 * act_bytes).
        class _FakeDownWeight:
            device = dev
            ndim = 3
            shape = (96, 2304, 4608)
            nbytes = 2 * gib

        w_down = _FakeDownWeight()
        monkeypatch.setattr(frozen_bank, "_current_graph_task_id", lambda: 901)
        with frozen_bank._recompute_cache_lock:
            frozen_bank._recompute_callbacks_queued.add(901)
        frozen_bank._note_recompute_fwd_proj(dev)
        monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _d: 135 * gib)
        monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _d: 135 * gib)
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d: (5 * gib, 140 * gib))
        assert not frozen_bank._has_recompute_cache_headroom(w_down, act_bytes=1 * gib)
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d: (6 * gib + 64 * mib, 141 * gib))
        assert frozen_bank._has_recompute_cache_headroom(w_down, act_bytes=1 * gib)

        # 2. Persistent cache slack scales above 4 GiB at large max_act and eviction raises floor to 3 * act_bytes.
        clear_persistent_bank_cache()
        frozen_bank._persistent_device_peak_allocated[0] = 200 * gib
        frozen_bank._persistent_device_max_act_bytes[0] = 4 * gib
        monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _d: 200 * gib)
        monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _d: 200 * gib)
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d: (68 * gib, 268 * gib))
        budget, headroom = frozen_bank._resolve_persistent_budget(dev)
        # slack = min(max(4 GiB, 2.5 * 4 GiB = 10 GiB), 3 * 4 GiB) = 10 GiB;
        # headroom = 6 GiB -> budget = 268 - 210 - 6 = 52 GiB.
        assert headroom == 6 * gib
        assert budget == 52 * gib

        dummy_t = torch.zeros(1)
        key = (0, 11, 12, 0, "mxfp8", (96, 4608, 2304), torch.bfloat16)
        frozen_bank._persistent_cache[key] = frozen_bank._PersistentEntry(
            data_id=id(dummy_t),
            data_ref=weakref.ref(dummy_t),
            scales_ref=weakref.ref(dummy_t),
            global_ref=None,
            data_ver=0,
            scales_ver=0,
            global_ver=0,
            weight=dummy_t,
            nbytes=2 * gib,
            device_index=0,
            finalizer=weakref.finalize(dummy_t, lambda: None),
        )
        frozen_bank._persistent_cache_bytes[0] = 2 * gib
        frozen_bank._persistent_allowed_keys[0] = {key}
        monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _d: 261 * gib)
        monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _d: 261 * gib)
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d: (7 * gib, 268 * gib))
        monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
        # With act_bytes=4 GiB, eff_headroom = max(6, 12) = 12 GiB -> live_free 7 GiB < 0.75 * 12 GiB -> must evict!
        frozen_bank._observe_and_evict_persistent(dev, act_bytes=4 * gib)
        assert not frozen_bank._persistent_cache

        # Observation step resets CUDA peak stats once and _resolve_persistent_budget respects max_memory_allocated
        # and max_memory_reserved (catching peaks outside frozen_bank_grouped_mm and allocator fragmentation).
        clear_persistent_bank_cache()
        resets = 0

        def _fake_reset(_d):
            nonlocal resets
            resets += 1

        monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", _fake_reset)
        monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _d: 180 * gib)
        monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _d: 185 * gib)
        monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda _d: 215 * gib)
        monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda _d: 230 * gib)
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d: (83 * gib, 268 * gib))
        frozen_bank._observe_and_evict_persistent(dev, observe_peak=True, act_bytes=4 * gib, out_bytes=8 * gib)
        frozen_bank._observe_and_evict_persistent(dev, observe_peak=True, act_bytes=4 * gib, out_bytes=8 * gib)
        assert resets == 1
        # Simulate EfficiencyCallback.on_step_begin() wiping CUDA peak stats before step k+1 budget resolution:
        # snapshotted peak_allocated (215 GiB) and peak_reserved (230 GiB) must still govern the budget.
        monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda _d: 90 * gib)
        monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda _d: 95 * gib)
        budget_true, headroom_true = frozen_bank._resolve_persistent_budget(dev)
        # true_peak_alloc=215 + slack=10 = 225, peak_reserved=230 -> peak=230, headroom=6 -> budget=32 GiB.
        assert headroom_true == 6 * gib
        assert budget_true == 32 * gib

        # out_bytes (down_proj 2x width) raises eviction floor to 3 * out_bytes even when act_bytes is half as large.
        frozen_bank._persistent_cache[key] = frozen_bank._PersistentEntry(
            data_id=id(dummy_t),
            data_ref=weakref.ref(dummy_t),
            scales_ref=weakref.ref(dummy_t),
            global_ref=None,
            data_ver=0,
            scales_ver=0,
            global_ver=0,
            weight=dummy_t,
            nbytes=2 * gib,
            device_index=0,
            finalizer=weakref.finalize(dummy_t, lambda: None),
        )
        frozen_bank._persistent_cache_bytes[0] = 2 * gib
        frozen_bank._persistent_allowed_keys[0] = {key}
        frozen_bank._persistent_device_headroom[0] = 6 * gib
        frozen_bank._persistent_device_usable_total[0] = 268 * gib
        monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _d: 256 * gib)
        monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _d: 256 * gib)
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d: (12 * gib, 268 * gib))
        # act_bytes=2 GiB (3*act=6), out_bytes=6 GiB (3*out=18 -> 0.75*18=13.5 > 12 GiB free) -> must evict!
        frozen_bank._observe_and_evict_persistent(dev, act_bytes=2 * gib, out_bytes=6 * gib)
        assert not frozen_bank._persistent_cache

        # 3. Dual-bank prefetch respects dual_extra_headroom_bytes and falls back to single bank + retry_banks.
        class _FakeCudaBuf:
            def __init__(self, ptr: int, shape: tuple[int, ...]):
                self.device = dev
                self._ptr = ptr
                self.shape = shape

            def data_ptr(self):
                return self._ptr

        def _fake_bank(ptr: int, out_f: int, in_f: int):
            b = FrozenExpertBank.__new__(FrozenExpertBank)
            object.__setattr__(b, "quant_format", "nvfp4")
            object.__setattr__(b, "data", _FakeCudaBuf(ptr, (96, out_f, in_f // 2)))
            object.__setattr__(b, "scales", _FakeCudaBuf(ptr + 1, (96, out_f, in_f // 16)))
            object.__setattr__(b, "global_scale", _FakeCudaBuf(ptr + 2, (96,)))
            return b

        b0 = _fake_bank(100, 4608, 4608)
        b1 = _fake_bank(200, 4608, 2304)
        launched_calls = []
        monkeypatch.setattr(frozen_bank, "_uses_frozen_bank_prefetch", lambda: True)
        monkeypatch.setattr(frozen_bank, "_can_prefetch_bank", lambda *_a: True)
        monkeypatch.setattr(frozen_bank, "_lookup_persistent_weight", lambda *_a, **_kw: None)
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
        monkeypatch.setattr(frozen_bank, "clear_prefetched_frozen_bank", lambda *_a: None)
        monkeypatch.setattr(
            frozen_bank,
            "_launch_prefetch_banks",
            lambda _d, items, _dt, **_kw: launched_calls.append([b for _, b in items]),
        )
        # Require extra=1 GiB, dual_extra=3 GiB: 7 GiB fits b0 (3.8+1 GiB) but not b0+b1+dual_extra (9.7 GiB).
        monkeypatch.setattr(
            frozen_bank,
            "_has_prefetch_headroom",
            lambda _d, out_b, extra_b: (out_b + extra_b) <= 7 * gib,
        )
        count, retry = frozen_bank.try_prefetch_frozen_banks(
            (b0, b1), torch.bfloat16, n_tokens=256, extra_headroom_bytes=1 * gib, dual_extra_headroom_bytes=3 * gib
        )
        assert count == 1 and retry == (b1,) and launched_calls == [[b0]]

        # Retry with clear_existing=False and b0 already pinned must still enforce dual_extra_headroom_bytes!
        k0 = frozen_bank._persistent_cache_key(b0, torch.bfloat16)
        with frozen_bank._prefetch_lock:
            frozen_bank._prefetch_slots[0] = {k0: None}
        try:
            # b1 (1.9 GiB) + extra (1 GiB) + dual_extra (3 GiB) = 5.9 GiB > 5 GiB limit -> must reject.
            monkeypatch.setattr(
                frozen_bank,
                "_has_prefetch_headroom",
                lambda _d, out_b, extra_b: (out_b + extra_b) <= 5 * gib,
            )
            count_r, retry_r = frozen_bank.try_prefetch_frozen_banks(
                (b1,),
                torch.bfloat16,
                n_tokens=256,
                extra_headroom_bytes=1 * gib,
                dual_extra_headroom_bytes=3 * gib,
                clear_existing=False,
            )
            assert count_r == 0 and retry_r == (b1,)
        finally:
            with frozen_bank._prefetch_lock:
                frozen_bank._prefetch_slots.clear()

        # When down_proj sibling is persistently cached, gate_up recompute headroom drops the 1.9 GiB sibling reserve.
        w_gu = SimpleNamespace(device=torch.device("cuda:0"), ndim=3, shape=(96, 4608, 4608), nbytes=3800 * (1 << 20))
        observed_req: list[int] = []
        monkeypatch.setattr(frozen_bank, "_has_cuda_headroom", lambda _d, req: observed_req.append(req) or True)
        with frozen_bank._recompute_cache_lock:
            frozen_bank._recompute_fwd_depth[0] = 0
        frozen_bank._has_recompute_cache_headroom(w_gu, act_bytes=gib, sibling_cached=False)
        frozen_bank._has_recompute_cache_headroom(w_gu, act_bytes=gib, sibling_cached=True)
        assert observed_req[0] == w_gu.nbytes // 2 + 3 * gib
        assert observed_req[1] == 3 * gib

        # Sibling registration tracks (first_data_id, sib_data_id, sib_key), survives mismatched-data_id finalizers,
        # and clears on matching finalizer or clear_persistent_bank_cache().
        k1 = frozen_bank._persistent_cache_key(b1, torch.bfloat16)
        monkeypatch.setattr(frozen_bank, "_has_prefetch_headroom", lambda *_a, **_kw: False)
        frozen_bank.try_prefetch_frozen_banks((b0, b1), torch.bfloat16, n_tokens=256)
        assert frozen_bank._bank_sibling_key[k0] == (id(b0.data), id(b1.data), k1)
        frozen_bank._bank_step_state[k0] = (id(b0.data), 1, False)
        frozen_bank._finalize_bank_step_state(k0, id(b0.data) + 1)
        assert k0 in frozen_bank._bank_sibling_key
        frozen_bank._finalize_bank_step_state(k0, id(b0.data))
        assert k0 not in frozen_bank._bank_sibling_key
    finally:
        with frozen_bank._recompute_cache_lock:
            frozen_bank._recompute_callbacks_queued.discard(901)
            frozen_bank._recompute_fwd_depth.clear()
            frozen_bank._recompute_fwd_task_id.clear()
        clear_persistent_bank_cache()


def test_prefetch_no_raw_record_stream_and_explicit_stream_sync(monkeypatch):
    """Prefetch skips ``raw.record_stream`` (no deferred-free zombies), synchronizes ``alloc_stream`` on
    pop/clear/stale/exception while ``raw`` is still alive, flushes idle reserved segments once before Step-2 peak
    reset, and treats prefetched siblings as cached in recompute headroom."""
    dev = torch.device("cuda:0")
    clear_persistent_bank_cache()

    class _Stream:
        def __init__(self, name: str):
            self.name = name
            self.waited_events: list[tuple[object, bool]] = []
            self.waited_streams: list[tuple[object, bool]] = []

        def wait_event(self, ev):
            self.waited_events.append((ev, _live_check()))

        def wait_stream(self, st):
            self.waited_streams.append((st, _live_check()))

    class _Event:
        def __init__(self):
            self.recorded: list[object] = []

        def record(self, st):
            self.recorded.append(st)

    class _FakeTensor:
        def __init__(self, ptr: int, shape: tuple[int, ...], *, version: int = 0):
            self.device = dev
            self.is_cuda = True
            self._ptr = ptr
            self.shape = shape
            self._version = version
            self.recorded_streams: list[object] = []

        def data_ptr(self):
            return self._ptr

        def record_stream(self, st):
            self.recorded_streams.append(st)

        def transpose(self, d0: int, d1: int):
            return self

    class _StreamCtx:
        def __init__(self, _st):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    live_refs: list[weakref.ReferenceType] = []

    def _live_check() -> bool:
        return all(r() is not None for r in live_refs)

    alloc_stream = _Stream("alloc")
    other_stream = _Stream("other")
    prefetch_stream = _Stream("prefetch")
    cur_stream_box = [alloc_stream]
    created_raws: list[_FakeTensor] = []

    def _fake_empty(shape, dtype=None, device=None):
        t = _FakeTensor(9000 + len(created_raws), tuple(shape))
        created_raws.append(t)
        return t

    def _fake_bank(ptr: int, out_f: int, in_f: int):
        b = FrozenExpertBank.__new__(FrozenExpertBank)
        object.__setattr__(b, "quant_format", "nvfp4")
        object.__setattr__(b, "data", _FakeTensor(ptr, (4, out_f, in_f // 2)))
        object.__setattr__(b, "scales", _FakeTensor(ptr + 1, (4, out_f, in_f // 16)))
        object.__setattr__(b, "global_scale", _FakeTensor(ptr + 2, (4,)))
        return b

    monkeypatch.setattr(torch.cuda, "current_stream", lambda _d=None: cur_stream_box[0])
    monkeypatch.setattr(torch.cuda, "stream", lambda st: _StreamCtx(st))
    monkeypatch.setattr(torch, "empty", _fake_empty)
    monkeypatch.setattr(frozen_bank, "ensure_dequant_dummy_offs", lambda _d: None)
    monkeypatch.setattr(frozen_bank, "_get_prefetch_stream", lambda _d: prefetch_stream)
    monkeypatch.setattr(frozen_bank, "_get_prefetch_event", lambda _d: _Event())
    monkeypatch.setattr(frozen_bank, "dequantize_bank_triton", lambda *_a, **_kw: None)

    try:
        # 1. Launch prefetch: raw.record_stream is NOT called; bank buffers ARE recorded; same-stream pop waits once.
        b0 = _fake_bank(100, 64, 64)
        k0 = frozen_bank._persistent_cache_key(b0, torch.bfloat16)
        frozen_bank._launch_prefetch_banks(dev, ((k0, b0),), torch.bfloat16)
        raw0 = created_raws[-1]
        assert raw0.recorded_streams == []
        assert b0.data.recorded_streams == [prefetch_stream]
        assert b0.scales.recorded_streams == [prefetch_stream]
        assert b0.global_scale.recorded_streams == [prefetch_stream]
        popped = frozen_bank._pop_prefetched_weight(b0, torch.bfloat16, key=k0)
        assert popped is raw0 and len(alloc_stream.waited_events) == 1

        # 2. Cross-stream pop waits on BOTH cur and alloc_stream and calls raw.record_stream(cur).
        frozen_bank._launch_prefetch_banks(dev, ((k0, b0),), torch.bfloat16)
        raw1 = created_raws[-1]
        cur_stream_box[0] = other_stream
        popped2 = frozen_bank._pop_prefetched_weight(b0, torch.bfloat16, key=k0)
        assert popped2 is raw1
        assert len(other_stream.waited_events) == 1 and len(alloc_stream.waited_events) == 2
        assert raw1.recorded_streams == [other_stream]
        cur_stream_box[0] = alloc_stream

        # 3. clear_prefetched_frozen_bank waits on alloc_stream while raw is still alive.
        frozen_bank._launch_prefetch_banks(dev, ((k0, b0),), torch.bfloat16)
        live_refs[:] = [weakref.ref(created_raws[-1])]
        created_raws.clear()
        frozen_bank.clear_prefetched_frozen_bank(dev)
        assert len(alloc_stream.waited_events) == 3 and alloc_stream.waited_events[-1][1] is True

        # 4. Stale version pop drops entry and waits on alloc_stream while raw is alive.
        frozen_bank._launch_prefetch_banks(dev, ((k0, b0),), torch.bfloat16)
        live_refs[:] = [weakref.ref(created_raws[-1])]
        created_raws.clear()
        b0.data._version = 1
        assert frozen_bank._pop_prefetched_weight(b0, torch.bfloat16, key=k0) is None
        assert len(alloc_stream.waited_events) == 4 and alloc_stream.waited_events[-1][1] is True
        assert 0 not in frozen_bank._prefetch_slots
        b0.data._version = 0

        # 5. Exception on second bank dequant calls compute_stream.wait_stream(prefetch_stream) while raws are alive.
        b1 = _fake_bank(200, 64, 32)
        k1 = frozen_bank._persistent_cache_key(b1, torch.bfloat16)
        deq_calls = [0]

        def _fail_second(*_a, **_kw):
            deq_calls[0] += 1
            if deq_calls[0] == 2:
                live_refs[:] = [weakref.ref(r) for r in created_raws]
                created_raws.clear()
                raise RuntimeError("boom")

        monkeypatch.setattr(frozen_bank, "dequantize_bank_triton", _fail_second)
        created_raws.clear()
        with pytest.raises(RuntimeError, match="boom"):
            frozen_bank._launch_prefetch_banks(dev, ((k0, b0), (k1, b1)), torch.bfloat16)
        assert len(alloc_stream.waited_streams) == 1
        assert alloc_stream.waited_streams[0] == (prefetch_stream, True)
        monkeypatch.setattr(frozen_bank, "dequantize_bank_triton", lambda *_a, **_kw: None)

        # 6. One-time Step-2 empty_cache() runs outside _persistent_cache_lock before reset_peak_memory_stats().
        events: list[str] = []

        def _spy_empty_cache():
            acquired = frozen_bank._persistent_cache_lock.acquire(blocking=False)
            assert acquired, "_persistent_cache_lock must not be held during torch.cuda.empty_cache()"
            frozen_bank._persistent_cache_lock.release()
            events.append("empty_cache")

        monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
        monkeypatch.setattr(torch.cuda, "get_sync_debug_mode", lambda: 0)
        monkeypatch.setattr(torch.cuda, "empty_cache", _spy_empty_cache)
        monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda _d: events.append("reset_peak"))
        monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _d: 100)
        monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda _d: 200)
        monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda _d: 300)
        frozen_bank._observe_and_evict_persistent(dev, observe_peak=True, act_bytes=50)
        frozen_bank._observe_and_evict_persistent(dev, observe_peak=True, act_bytes=50)
        assert events == ["empty_cache", "reset_peak"]
        assert 0 in frozen_bank._persistent_peak_stats_reset
        assert 0 not in frozen_bank._persistent_peak_reset_inflight

        # 7. Prefetched sibling in _prefetch_slots counts as sib_cached in _run_frozen_bank_grouped_mm_fwd.
        frozen_bank._launch_prefetch_banks(dev, ((k1, b1),), torch.bfloat16)
        with frozen_bank._persistent_cache_lock:
            frozen_bank._bank_sibling_key[k0] = (id(b0.data), id(b1.data), k1)
        sib_flags: list[bool] = []
        monkeypatch.setattr(frozen_bank, "_current_graph_task_id", lambda: 42)
        monkeypatch.setattr(frozen_bank, "_lookup_persistent_weight", lambda *_a, **_kw: None)
        monkeypatch.setattr(frozen_bank, "_observe_and_evict_persistent", lambda *_a, **_kw: None)
        monkeypatch.setattr(frozen_bank, "_note_recompute_fwd_proj", lambda _d: None)
        monkeypatch.setattr(frozen_bank, "_pop_chained_prefetch_bank", lambda *_a, **_kw: None)
        monkeypatch.setattr(
            frozen_bank,
            "_has_recompute_cache_headroom",
            lambda _w, _act, *, sibling_cached=False: sib_flags.append(sibling_cached) or False,
        )
        dummy_w = torch.zeros(4, 64, 64, dtype=torch.bfloat16)
        monkeypatch.setattr(FrozenExpertBank, "dequantize_linear", lambda _self, **_kw: dummy_w)
        monkeypatch.setattr(frozen_bank.F, "grouped_mm", lambda a, w, offs=None: a)
        frozen_bank._run_frozen_bank_grouped_mm_fwd(
            torch.zeros(4, 64, dtype=torch.bfloat16), None, b0, need_input_grad=True
        )
        assert sib_flags == [True]
    finally:
        clear_persistent_bank_cache()


def test_chunked_oom_rescue_grouped_mm_fwd_and_bwd(monkeypatch):
    """Tight-VRAM chunked OOM-rescue matches full-bank forward and backward exactly across empty/non-empty chunks,
    triggers proactively under low headroom or reactively on ``OutOfMemoryError``, and passes ``evict_out=True`` on
    prefetch."""
    torch.manual_seed(11)
    num_experts, out_f, in_f = 12, 16, 32
    full_w = torch.randn(num_experts, out_f, in_f, dtype=torch.bfloat16)
    # Sparse counts including an all-empty middle chunk (experts 3..5) and a padded tail row.
    counts = (2, 0, 3, 0, 0, 0, 1, 4, 0, 0, 2, 1)
    offs = torch.tensor(counts, dtype=torch.int32).cumsum(0, dtype=torch.int32)
    total_toks = int(offs[-1].item())
    mat_a = torch.randn(total_toks + 1, in_f, dtype=torch.bfloat16)
    grad_out = torch.randn(total_toks + 1, out_f, dtype=torch.bfloat16)

    def _cpu_grouped_mm(a, w, *, offs):
        out = torch.zeros((a.shape[0], w.shape[2]), dtype=a.dtype)
        prev = 0
        for e, end in enumerate(offs.tolist()):
            if end > prev:
                out[prev:end] = a[prev:end] @ w[e]
            prev = end
        return out

    class _MockBank(FrozenExpertBank):
        def dequantize_linear(self, start=0, end=None, *, offs=None):
            stop = num_experts if end is None else end
            return full_w[start:stop]

    bank = _MockBank.__new__(_MockBank)
    object.__setattr__(bank, "quant_format", "nvfp4")
    object.__setattr__(bank, "data", torch.zeros(num_experts, out_f, in_f // 2, dtype=torch.uint8))
    object.__setattr__(bank, "scales", torch.zeros(num_experts, out_f, in_f // 16, dtype=torch.uint8))
    object.__setattr__(bank, "global_scale", torch.ones(num_experts, dtype=torch.float32))

    monkeypatch.setattr(frozen_bank.F, "grouped_mm", _cpu_grouped_mm)
    monkeypatch.setattr(frozen_bank, "supports_fused_dequant", lambda *_a, **_kw: False)

    ref_fwd = _cpu_grouped_mm(mat_a, full_w.transpose(1, 2), offs=offs)
    got_fwd = frozen_bank._chunked_frozen_bank_grouped_mm(mat_a, offs, bank, transpose_weight=True, num_chunks=4)
    torch.testing.assert_close(got_fwd, ref_fwd, rtol=0, atol=0)

    ref_bwd = _cpu_grouped_mm(grad_out, full_w, offs=offs)
    got_bwd = frozen_bank._chunked_frozen_bank_grouped_mm(grad_out, offs, bank, transpose_weight=False, num_chunks=4)
    torch.testing.assert_close(got_bwd, ref_bwd, rtol=0, atol=0)

    # Reactive OutOfMemoryError rescue in _run_frozen_bank_grouped_mm_fwd releases caches and falls back to chunked.
    released: list[object] = []
    monkeypatch.setattr(frozen_bank, "_can_chunk_frozen_bank_mm", lambda *_a, **_kw: True)
    monkeypatch.setattr(frozen_bank, "_has_cuda_headroom", lambda *_a, **_kw: True)
    monkeypatch.setattr(frozen_bank, "_release_caches_for_oom", lambda d: released.append(d))
    monkeypatch.setattr(frozen_bank, "_observe_and_evict_persistent", lambda *_a, **_kw: None)
    monkeypatch.setattr(frozen_bank, "_lookup_persistent_weight", lambda *_a, **_kw: None)
    monkeypatch.setattr(frozen_bank, "_pop_prefetched_weight", lambda *_a, **_kw: None)
    monkeypatch.setattr(frozen_bank, "_pop_chained_prefetch_bank", lambda *_a, **_kw: None)

    orig_deq = _MockBank.dequantize_linear

    def _oom_on_full(self, start=0, end=None, *, offs=None):
        if start == 0 and end is None:
            raise torch.cuda.OutOfMemoryError("simulated OOM")
        return orig_deq(self, start, end, offs=offs)

    monkeypatch.setattr(_MockBank, "dequantize_linear", _oom_on_full)
    rescued = frozen_bank._run_frozen_bank_grouped_mm_fwd(mat_a, offs, bank, need_input_grad=False)
    assert len(released) == 1
    torch.testing.assert_close(rescued, ref_fwd, rtol=0, atol=0)

    # Proactive low-headroom trigger evicts persistent cache and falls back to chunked without calling full dequant.
    evicted: list[int] = []
    full_calls: list[int] = []
    monkeypatch.setattr(frozen_bank, "_has_cuda_headroom", lambda *_a, **_kw: False)
    monkeypatch.setattr(frozen_bank, "evict_persistent_for_headroom", lambda _d, req: evicted.append(req) or False)

    def _track_full(self, start=0, end=None, *, offs=None):
        if start == 0 and end is None:
            full_calls.append(1)
        return orig_deq(self, start, end, offs=offs)

    monkeypatch.setattr(_MockBank, "dequantize_linear", _track_full)
    proactive = frozen_bank._run_frozen_bank_grouped_mm_fwd(mat_a, offs, bank, need_input_grad=False)
    assert len(evicted) == 1 and full_calls == []
    torch.testing.assert_close(proactive, ref_fwd, rtol=0, atol=0)

    # Verify _launch_prefetch_banks forwards evict_out=True to dequantize_bank_triton.
    evict_flags: list[bool] = []
    monkeypatch.setattr(
        frozen_bank,
        "dequantize_bank_triton",
        lambda *_a, evict_out=False, **_kw: evict_flags.append(evict_out),
    )

    class _DummyStream:
        def wait_event(self, _e):
            pass

        def wait_stream(self, _s):
            pass

    class _DummyEvent:
        def record(self, _s):
            pass

    class _DummyCtx:
        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    monkeypatch.setattr(torch.cuda, "current_stream", lambda _d=None: _DummyStream())
    monkeypatch.setattr(torch.cuda, "stream", lambda _s: _DummyCtx())
    monkeypatch.setattr(frozen_bank, "ensure_dequant_dummy_offs", lambda _d: None)
    monkeypatch.setattr(frozen_bank, "_get_prefetch_stream", lambda _d: _DummyStream())
    monkeypatch.setattr(frozen_bank, "_get_prefetch_event", lambda _d: _DummyEvent())

    class _PrefBuf:
        def __init__(self, shape, ptr):
            self.shape = shape
            self._ptr = ptr
            self._version = 0
            self.is_cuda = True
            self.device = torch.device("cuda:0")

        def data_ptr(self):
            return self._ptr

        def record_stream(self, _s):
            pass

    pref_bank = FrozenExpertBank.__new__(FrozenExpertBank)
    object.__setattr__(pref_bank, "quant_format", "nvfp4")
    object.__setattr__(pref_bank, "data", _PrefBuf((4, 16, 16), 1001))
    object.__setattr__(pref_bank, "scales", _PrefBuf((4, 16, 2), 1002))
    object.__setattr__(pref_bank, "global_scale", _PrefBuf((4,), 1003))
    orig_empty = torch.empty
    monkeypatch.setattr(torch, "empty", lambda shape, dtype=None, device=None: orig_empty(shape, dtype=dtype))
    try:
        dev = torch.device("cuda:0")
        k_p = frozen_bank._persistent_cache_key(pref_bank, torch.bfloat16)
        frozen_bank._launch_prefetch_banks(dev, ((k_p, pref_bank),), torch.bfloat16)
        assert evict_flags == [True]
    finally:
        clear_persistent_bank_cache()


def test_chunked_rescue_accounts_for_chunk_temp_and_retries_8_chunks(monkeypatch):
    """_choose_rescue_chunks accounts for F.grouped_mm's per-chunk output slice, and _run_chunked_rescue_grouped_mm
    retries at 8 chunks when 4-chunk rescue hits OutOfMemoryError."""
    dev = torch.device("cpu")
    bank_bytes = 4 << 30
    out_bytes = 2 << 30
    # 4-chunk needs 1 GiB (bank/4) + 2 GiB (out) + 0.5 GiB (out/4) + 0.25 GiB (floor) = 3.75 GiB.
    # At 3.5 GiB free it must step down to 8 chunks; at 4.0 GiB free it keeps 4 chunks.
    monkeypatch.setattr(frozen_bank, "_has_cuda_headroom", lambda _d, need: need <= int(3.5 * (1 << 30)))
    assert frozen_bank._choose_rescue_chunks(dev, bank_bytes, out_bytes) == 8
    monkeypatch.setattr(frozen_bank, "_has_cuda_headroom", lambda _d, need: need <= (4 << 30))
    assert frozen_bank._choose_rescue_chunks(dev, bank_bytes, out_bytes) == 4

    seen_chunks: list[int] = []
    released: list[object] = []
    monkeypatch.setattr(frozen_bank, "_release_caches_for_oom", lambda d: released.append(d))

    def _fail_4_pass_8(_a, _offs, _bank, *, transpose_weight, num_chunks):
        seen_chunks.append(num_chunks)
        if num_chunks == 4:
            raise torch.cuda.OutOfMemoryError("skewed 4-chunk OOM")
        return torch.ones((2, 4), dtype=torch.bfloat16)

    monkeypatch.setattr(frozen_bank, "_chunked_frozen_bank_grouped_mm", _fail_4_pass_8)
    dummy_bank = SimpleNamespace(data=torch.empty(0))
    res = frozen_bank._run_chunked_rescue_grouped_mm(
        torch.zeros((2, 4), dtype=torch.bfloat16),
        torch.tensor([2], dtype=torch.int32),
        dummy_bank,
        transpose_weight=True,
        bank_bytes=bank_bytes,
        out_bytes=out_bytes,
    )
    assert seen_chunks == [4, 8] and len(released) == 1 and res.shape == (2, 4)


def test_frozen_bank_output_replay_skips_pass2_and_matches_exact_grads(monkeypatch):
    """Reentrant Pass-1 stash + Pass-2 replay skips Pass-2 dequantization and matches exact outputs and input grads."""
    monkeypatch.setenv("HALO_FROZEN_BANK_REPLAY", "1")
    torch.manual_seed(17)
    bank = _random_mxfp8_bank(experts=2, n=16, k=32, seed=17)
    offs = torch.tensor([3, 6], dtype=torch.int32)
    x_ref = torch.randn(6, 32, dtype=torch.bfloat16, requires_grad=True)
    x_rep = x_ref.detach().clone().requires_grad_(True)
    go = torch.randn(6, 16, dtype=torch.bfloat16)

    out_ref = torch.utils.checkpoint.checkpoint(
        lambda t: frozen_bank_grouped_mm(t, bank, offs=offs), x_ref, use_reentrant=True
    )
    out_ref.backward(go)

    dequant_calls = 0
    orig_dequant = FrozenExpertBank.dequantize_linear

    def counted_dequant(self, *args, **kwargs):
        nonlocal dequant_calls
        dequant_calls += 1
        return orig_dequant(self, *args, **kwargs)

    monkeypatch.setattr(FrozenExpertBank, "dequantize_linear", counted_dequant)
    slot: dict = {}
    pass_count = 0

    def run_replayed(t: torch.Tensor) -> torch.Tensor:
        nonlocal pass_count
        pass_count += 1
        with frozen_bank.frozen_bank_output_replay(slot, is_recompute=pass_count > 1):
            return frozen_bank_grouped_mm(t, bank, offs=offs)

    out_rep = torch.utils.checkpoint.checkpoint(run_replayed, x_rep, use_reentrant=True)
    out_rep.backward(go)

    # Pass 1 dequantizes once, Pass 2 replays (0 dequants), backward dequantizes once -> 2 total instead of 3.
    assert pass_count == 2
    assert dequant_calls == 2
    assert torch.equal(out_ref, out_rep)
    assert torch.equal(x_ref.grad, x_rep.grad)


def test_frozen_bank_auto_replay_guards_budget_and_releases_lease(monkeypatch):
    """Auto post-budget replay refuses when budget==0, when any allowed bank is unpinned, or when spare budget above
    the 2 GiB cushion is exhausted; when spare budget exists, leases track live bytes and release cleanly."""
    monkeypatch.delenv("HALO_FROZEN_BANK_REPLAY", raising=False)
    assert frozen_bank._frozen_bank_replay_mode() == "auto"
    assert frozen_bank.uses_frozen_bank_output_replay() is True
    monkeypatch.setenv("HALO_FROZEN_BANK_REPLAY", "0")
    assert frozen_bank.uses_frozen_bank_output_replay() is False
    monkeypatch.delenv("HALO_FROZEN_BANK_REPLAY", raising=False)

    fake_dev = SimpleNamespace(type="cuda", index=0)
    k1 = (0, 1, 2, 0, "nvfp4", (2, 4, 4), torch.bfloat16)
    monkeypatch.setattr(frozen_bank, "_has_output_replay_headroom", lambda *_a, **_kw: True)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda _d: 102 << 30)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _d: 100 << 30)

    clear_persistent_bank_cache()
    frozen_bank._auto_replay_live_bytes.clear()
    try:
        # 1. Unbudgeted or budget==0 -> refused (zero OOM risk).
        assert frozen_bank._reserve_post_budget_auto_replay(fake_dev, 1 << 20) is None
        frozen_bank._persistent_device_budget[0] = 0
        frozen_bank._persistent_allowed_keys[0] = set()
        assert frozen_bank._reserve_post_budget_auto_replay(fake_dev, 1 << 20) is None

        # 2. Allowed bank not yet pinned -> refused (zero persistent-bank shrinkage).
        frozen_bank._persistent_device_budget[0] = 10 << 30
        frozen_bank._persistent_allowed_keys[0] = {k1}
        frozen_bank._persistent_cache_bytes[0] = 0
        frozen_bank._persistent_device_usable_total[0] = 125 << 30
        frozen_bank._persistent_device_peak_allocated[0] = 102 << 30
        frozen_bank._persistent_device_headroom[0] = 6 << 30
        assert frozen_bank._reserve_post_budget_auto_replay(fake_dev, 1 << 30) is None

        # 3. Allowed bank pinned (10 GiB), so post-pin peak = 102 + 10 = 112 GiB -> spare = 125 - 112 - 6 - 2 = 5 GiB.
        #    _reserve_post_budget_auto_replay reserves a 2 GiB cushion by default (leaving 3 GiB), admits pinned keys
        #    too (replaying a pinned bank still skips Pass-2 F.grouped_mm), honors explicit reserve_margin_bytes, and
        #    tracks live bytes with clean release.
        k2 = (0, 3, 4, 0, "nvfp4", (2, 4, 4), torch.bfloat16)
        frozen_bank._persistent_cache[k1] = SimpleNamespace(device_index=0, nbytes=10 << 30)  # type: ignore[assignment]
        frozen_bank._persistent_cache_bytes[0] = 10 << 30
        lease_pinned = frozen_bank._reserve_post_budget_auto_replay(fake_dev, 1 << 30, key=k1)
        assert lease_pinned is not None
        assert frozen_bank._auto_replay_live_bytes.get(0) == (1 << 30)
        lease_pinned.release()
        assert frozen_bank._auto_replay_live_bytes.get(0, 0) == 0
        lease1 = frozen_bank._reserve_post_budget_auto_replay(fake_dev, 2 << 30, key=k2)
        assert lease1 is not None
        assert frozen_bank._auto_replay_live_bytes.get(0) == (2 << 30)
        assert frozen_bank._reserve_post_budget_auto_replay(fake_dev, 2 << 30, key=k2) is None
        lease_margin0 = frozen_bank._reserve_post_budget_auto_replay(fake_dev, 2 << 30, key=k2, reserve_margin_bytes=0)
        assert lease_margin0 is not None
        lease_margin0.release()
        lease1.release()
        assert frozen_bank._auto_replay_live_bytes.get(0, 0) == 0
        lease2 = frozen_bank._reserve_post_budget_auto_replay(fake_dev, 2 << 30, key=k2)
        assert lease2 is not None
        lease2.release()

        # 4. Eviction disables further post-budget replay to prevent eviction-vs-replay feedback loops.
        frozen_bank._persistent_evicted_devices.add(0)
        assert frozen_bank.resolve_post_budget_replay_spare_bytes(fake_dev) == 0
        assert frozen_bank._reserve_post_budget_auto_replay(fake_dev, 1 << 20, key=k2) is None
    finally:
        frozen_bank._persistent_cache.pop(k1, None)
        frozen_bank._auto_replay_live_bytes.clear()
        clear_persistent_bank_cache()


def test_post_budget_replay_spare_bytes_waits_for_pinning_and_bounds_headroom(monkeypatch):
    """``resolve_post_budget_replay_spare_bytes`` returns ``None`` with no registered banks, ``0`` during calibration,
    partial Step-5 pinning, eviction, or ``budget==0``, and ``usable - post_pin_peak - headroom - 2 GiB`` once
    all allowed banks pin."""
    gib = 1 << 30
    fake_dev = SimpleNamespace(type="cuda", index=0)
    k1 = (0, 1, 2, 0, "nvfp4", (2, 4, 4), torch.bfloat16)
    cur_max_alloc = [124 * gib]
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda _d: cur_max_alloc[0])
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _d: 104 * gib)

    clear_persistent_bank_cache()
    try:
        # No registered frozen banks -> None (caller uses standard VRAM floor).
        assert frozen_bank.resolve_post_budget_replay_spare_bytes(fake_dev) is None
        assert not frozen_bank.is_persistent_bank_budget_pending(fake_dev)

        # Registered bank before calibration -> pending, spare=0.
        frozen_bank._bank_registered_bytes[k1] = 2 * gib
        assert frozen_bank.is_persistent_bank_budget_pending(fake_dev)
        assert frozen_bank.resolve_post_budget_replay_spare_bytes(fake_dev) == 0

        # Tight-VRAM budget==0 -> settled but spare=0 (refuses replay to prevent OOM).
        frozen_bank._persistent_device_budget[0] = 0
        frozen_bank._persistent_allowed_keys[0] = set()
        assert frozen_bank.resolve_post_budget_replay_spare_bytes(fake_dev) == 0

        # Step-5 partial pinning (budget>0 but k1 not yet pinned) -> pending, spare=0.
        frozen_bank._persistent_device_budget[0] = 10 * gib
        frozen_bank._persistent_allowed_keys[0] = {k1}
        frozen_bank._persistent_device_usable_total[0] = 140 * gib
        frozen_bank._persistent_device_headroom[0] = 8 * gib
        frozen_bank._persistent_device_peak_allocated[0] = 120 * gib
        assert frozen_bank.is_persistent_bank_budget_pending(fake_dev)
        assert frozen_bank.resolve_post_budget_replay_spare_bytes(fake_dev) == 0

        # Step-6+ after k1 (2 GiB) pinned -> post_pin_peak = max(120 + 2, 124, 104) = 124 GiB -> spare = 6 GiB.
        frozen_bank._persistent_cache[k1] = SimpleNamespace(device_index=0, nbytes=2 * gib)  # type: ignore[assignment]
        frozen_bank._persistent_cache_bytes[0] = 2 * gib
        assert not frozen_bank.is_persistent_bank_budget_pending(fake_dev)
        assert frozen_bank.resolve_post_budget_replay_spare_bytes(fake_dev) == 6 * gib

        # When reset_peak_memory_stats() lowers max_memory_allocated, high_water resets to live so steady_peak + cached
        # (122 GiB) bounds spare accurately rather than letting stale high_water blind peak tracking.
        frozen_bank._auto_replay_high_water_bytes[0] = 4 * gib
        cur_max_alloc[0] = 106 * gib
        assert frozen_bank.resolve_post_budget_replay_spare_bytes(fake_dev) == 8 * gib
        assert frozen_bank._auto_replay_high_water_bytes[0] == 0
    finally:
        frozen_bank._persistent_cache.pop(k1, None)
        clear_persistent_bank_cache()


def test_persistent_budget_carves_out_replay_reserve_and_preserves_matching_prefetch(monkeypatch):
    """``_resolve_persistent_budget`` carves out Pass-1 replay headroom ahead of persistent bank pinning on multi-bank
    MoE models (keeping ``resolve_post_budget_replay_spare_bytes > 0`` even when replay claims the full budget and
    ``persistent_budget == 0``), and ``try_prefetch_frozen_banks(..., clear_existing=True)`` preserves matching keys."""
    gib = 1 << 30
    mib = 1 << 20
    dev = torch.device("cuda:0")
    clear_persistent_bank_cache()
    try:
        # Register 120 banks (60 MoE layers, 2 GiB each) with max_act = 80 MiB (like Inkling-2 1024x1): below
        # _PERSISTENT_REPLAY_MIN_ACT_BYTES (160 MiB), replay carve-out stays 0 so small batches pin all banks.
        for idx in range(120):
            key = (0, idx + 1, idx + 1001, 0, "nvfp4", (96, 4608, 2304), torch.bfloat16)
            frozen_bank._bank_registered_bytes[key] = 2 * gib
        frozen_bank._persistent_device_peak_allocated[0] = 108 * gib
        frozen_bank._persistent_device_max_act_bytes[0] = 80 * mib
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d: (33 * gib, 141 * gib))
        monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _d: 108 * gib)
        monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _d: 108 * gib)
        monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda _d: 108 * gib)
        budget_1k, headroom_1k = frozen_bank._resolve_persistent_budget(dev)
        raw_1k = frozen_bank._persistent_device_raw_budget[0]
        assert raw_1k > 25 * gib
        assert budget_1k == raw_1k
        assert headroom_1k < 4 * gib

        # Medium-activation case (max_act = 170 MiB >= 160 MiB): partial replay carve-out leaves persistent banks AND
        # post-pinning replay spare.
        frozen_bank._persistent_device_budget.clear()
        frozen_bank._persistent_device_raw_budget.clear()
        frozen_bank._persistent_device_peak_allocated[0] = 95 * gib
        frozen_bank._persistent_device_max_act_bytes[0] = 170 * mib
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d: (46 * gib, 141 * gib))
        monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _d: 95 * gib)
        monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _d: 95 * gib)
        monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda _d: 95 * gib)
        budget_2k, _ = frozen_bank._resolve_persistent_budget(dev)
        raw_2k = frozen_bank._persistent_device_raw_budget[0]
        assert raw_2k > 35 * gib
        assert 4 * gib <= budget_2k < raw_2k - 20 * gib

        # Explicit HALO_FROZEN_BANK_REPLAY=1 ("on") already includes replay peaks in warmup, so must NOT double-count.
        monkeypatch.setenv("HALO_FROZEN_BANK_REPLAY", "1")
        frozen_bank._persistent_device_budget.clear()
        frozen_bank._persistent_device_raw_budget.clear()
        budget_on, _ = frozen_bank._resolve_persistent_budget(dev)
        assert budget_on == frozen_bank._persistent_device_raw_budget[0]
        monkeypatch.delenv("HALO_FROZEN_BANK_REPLAY", raising=False)

        # Large-activation partial-VRAM case (4096x1 H200): replay claims entire raw_budget -> persistent_budget == 0,
        # allowed == empty, yet resolve_post_budget_replay_spare_bytes still returns the full spare VRAM!
        frozen_bank._persistent_device_budget.clear()
        frozen_bank._persistent_device_raw_budget.clear()
        frozen_bank._persistent_device_peak_allocated[0] = 118 * gib
        frozen_bank._persistent_device_max_act_bytes[0] = 300 * mib
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d: (23 * gib, 141 * gib))
        monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _d: 118 * gib)
        monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _d: 118 * gib)
        monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda _d: 118 * gib)
        budget_4k, headroom_4k = frozen_bank._resolve_persistent_budget(dev)
        assert frozen_bank._persistent_device_raw_budget[0] > 10 * gib
        assert budget_4k == 0
        assert not frozen_bank._persistent_allowed_keys[0]
        spare_4k = frozen_bank.resolve_post_budget_replay_spare_bytes(dev)
        assert spare_4k == 141 * gib - 118 * gib - headroom_4k - frozen_bank._OUTPUT_REPLAY_POST_PERSIST_CUSHION_BYTES
        assert spare_4k > 14 * gib

        # Matching-key preservation in try_prefetch_frozen_banks(..., clear_existing=True).
        class _FakeEv:
            def __init__(self):
                self.waited = 0

        class _FakeStream:
            def __init__(self):
                self.waited = []

            def wait_event(self, ev):
                self.waited.append(ev)

        def _fake_bank(ptr):
            return SimpleNamespace(
                data=SimpleNamespace(device=dev, data_ptr=lambda: ptr, shape=(96, 4608, 2304), _version=0),
                scales=SimpleNamespace(data_ptr=lambda: ptr + 1, _version=0),
                global_scale=None,
                quant_format="nvfp4",
                num_experts=96,
                out_features=4608,
                in_features=2304,
            )

        b_keep = _fake_bank(5001)
        b_stale = _fake_bank(5002)
        b_new = _fake_bank(5003)
        k_keep = frozen_bank._persistent_cache_key(b_keep, torch.bfloat16)
        k_stale = frozen_bank._persistent_cache_key(b_stale, torch.bfloat16)
        st = _FakeStream()
        ev_keep, ev_stale = _FakeEv(), _FakeEv()
        launched_items = []
        monkeypatch.setattr(frozen_bank, "_uses_frozen_bank_prefetch", lambda: True)
        monkeypatch.setattr(frozen_bank, "_can_prefetch_bank", lambda *_a: True)
        monkeypatch.setattr(frozen_bank, "_lookup_persistent_weight", lambda *_a, **_kw: None)
        monkeypatch.setattr(frozen_bank, "_has_prefetch_headroom", lambda *_a, **_kw: True)
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
        monkeypatch.setattr(
            frozen_bank,
            "_launch_prefetch_banks",
            lambda _d, items, _dt, **_kw: launched_items.append([b for _, b in items]),
        )
        with frozen_bank._prefetch_lock:
            frozen_bank._prefetch_slots[0] = {
                k_keep: (id(b_keep.data), 0, 0, 0, torch.empty(1), ev_keep, st),
                k_stale: (id(b_stale.data), 0, 0, 0, torch.empty(1), ev_stale, st),
            }
        count, retry = frozen_bank.try_prefetch_frozen_banks(
            (b_keep, b_new), torch.bfloat16, n_tokens=256, clear_existing=True
        )
        assert count == 2 and retry == ()
        assert launched_items == [[b_new]]
        assert st.waited == [ev_stale]
        with frozen_bank._prefetch_lock:
            assert k_keep in frozen_bank._prefetch_slots[0]
            assert k_stale not in frozen_bank._prefetch_slots[0]
            frozen_bank._prefetch_slots.clear()
    finally:
        clear_persistent_bank_cache()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
