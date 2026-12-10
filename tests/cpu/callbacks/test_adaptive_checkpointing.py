"""Per-layer adaptive gradient-checkpointing relaxation: ROI selection, unpacked worst-case scaling, refusal guards,
and bit-exact loss/gradient parity on tiny models."""

from __future__ import annotations

from types import SimpleNamespace

import pyarrow as pa
import pytest
import torch
import torch.nn as nn
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.callbacks import adaptive_checkpointing as adaptive_cb
from halo.callbacks.adaptive_checkpointing import (
    AdaptiveCheckpointingCallback,
    AdaptiveStepProbe,
    build_adaptive_checkpointing_callback,
)
from halo.callbacks.gradient_checkpointing_plan import MEASURE_STEP, MemoryReader
from halo.models.adaptive_checkpointing import (
    AdaptiveLayerMemory,
    adaptive_probe_active,
    apply_adaptive_plan,
    apply_relaxed_layers,
    can_adapt_checkpointing,
    find_layer_subblocks,
    is_adaptive_probe_active,
    is_subblock_checkpointed,
    layer_fsdp_frozen_unsharded_bytes,
    layer_subblock_fsdp_frozen_unsharded_bytes,
    predict_adaptive_peak,
    resolve_adaptive_budget_bytes,
    resolve_adaptive_plan,
    resolve_relaxed_layers,
    restore_adaptive_plan,
    restore_checkpointing_flags,
)
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from halo.models.gradient_checkpointing_plan import PlanContext, StepMemory

GIB = 1 << 30


def _ctx(**overrides) -> PlanContext:
    base = {
        "num_layers": 8,
        "gradient_checkpointing": True,
        "every_n_layers_configured": False,
        "offload": False,
        "pp_size": 1,
        "torch_compile": False,
        "trains_on_generated_rollouts": False,
        "auto_find_batch_size": False,
        "packed_rows": True,
        "multimodal_rows": False,
        "ep_group_size": 1,
        "looped_layers": False,
    }
    base.update(overrides)
    return PlanContext(**base)


def _mem(
    extra: tuple[int, ...],
    us: tuple[int, ...] | None = None,
    *,
    peak: int = 20 * GIB,
    head: int = 18 * GIB,
    bwd: int = 20 * GIB,
    inp: int = 64 << 20,
    single_recompute: int | None = None,
    measured_tokens: int = 4096,
    max_tokens: int = 4096,
    packed_rows: bool = True,
) -> AdaptiveLayerMemory:
    rec = tuple(e + inp for e in extra)
    if us is None:
        us = tuple(1000 for _ in extra)
    step = StepMemory(
        peak=peak,
        head_phase_peak=head,
        backward_peak=bwd,
        layer_recompute_bytes=max(rec, default=0) if single_recompute is None else single_recompute,
        layer_input_bytes=inp,
        reserved_peak=peak,
        non_torch_bytes=0,
    )
    return AdaptiveLayerMemory(
        step=step,
        layer_extra_bytes=extra,
        layer_recompute_bytes=rec,
        layer_recompute_us=us,
        measured_tokens=measured_tokens,
        max_tokens=max_tokens,
        packed_rows=packed_rows,
    )


def test_refusal_guards():
    assert can_adapt_checkpointing(_ctx(), max_tokens=4096)
    assert can_adapt_checkpointing(_ctx(packed_rows=False), max_tokens=4096)
    assert can_adapt_checkpointing(_ctx(looped_layers=True), max_tokens=4096)
    assert not can_adapt_checkpointing(_ctx(packed_rows=False), max_tokens=0)
    assert not can_adapt_checkpointing(_ctx(packed_rows=False), max_tokens=None)
    assert not can_adapt_checkpointing(_ctx(gradient_checkpointing=False), max_tokens=4096)
    assert not can_adapt_checkpointing(_ctx(num_layers=0), max_tokens=4096)
    assert not can_adapt_checkpointing(_ctx(every_n_layers_configured=True), max_tokens=4096)
    assert not can_adapt_checkpointing(_ctx(offload=True), max_tokens=4096)
    assert not can_adapt_checkpointing(_ctx(pp_size=2), max_tokens=4096)
    assert not can_adapt_checkpointing(_ctx(torch_compile=True), max_tokens=4096)
    assert not can_adapt_checkpointing(_ctx(trains_on_generated_rollouts=True), max_tokens=4096)
    assert not can_adapt_checkpointing(_ctx(auto_find_batch_size=True), max_tokens=4096)
    assert not can_adapt_checkpointing(_ctx(multimodal_rows=True), max_tokens=4096)


def test_full_relaxation_reclaims_single_pass_backward_recompute_bytes():
    # 4 layers, each 2 GiB extra + 1 GiB inp -> layer_recompute_bytes = 3 GiB.
    # head=18, bwd=20, extra_all=8 -> head+8=26, bwd+8-3=25 -> all_pred=26 GiB.
    mem = _mem((2 * GIB,) * 4, peak=20 * GIB, head=18 * GIB, bwd=20 * GIB, inp=1 * GIB)
    relaxed, pred = resolve_relaxed_layers(mem, budget_bytes=26 * GIB)
    assert relaxed == frozenset({0, 1, 2, 3})
    assert pred == 26 * GIB

    # Looped layer with 3 passes (6 GiB total extra, 2 GiB single pass): all_relaxed reclaims only 2 GiB, NOT 6 GiB!
    mem_looped = _mem((6 * GIB,) * 2, peak=20 * GIB, head=20 * GIB, bwd=20 * GIB, inp=0, single_recompute=2 * GIB)
    # head + 12 = 32 GiB; bwd + 12 - 2 = 30 GiB -> fits 32 GiB, does NOT fit 30 GiB!
    assert predict_adaptive_peak(mem_looped, frozenset({0, 1})) == 32 * GIB


def test_greedy_roi_and_suffix_tiebreak():
    extra = (2 * GIB, 2 * GIB, 2 * GIB, 2 * GIB)
    us = (1000, 5000, 1000, 1000)
    mem = _mem(extra, us, peak=20 * GIB, head=18 * GIB, bwd=20 * GIB, inp=0)
    relaxed, pred = resolve_relaxed_layers(mem, budget_bytes=24 * GIB)
    assert relaxed == frozenset({1, 3})
    assert pred == 24 * GIB


def test_unpacked_scaling_never_negative_and_prevents_overcommit():
    # Mild ratio 1.25 -> eff = 1.25 * 1.15 = 1.4375; all_relaxed must still add strictly positive base_growth.
    mem_mild = _mem(
        (1 * GIB,) * 4,
        peak=20 * GIB,
        head=20 * GIB,
        bwd=20 * GIB,
        inp=256 << 20,
        measured_tokens=3276,
        max_tokens=4096,
        packed_rows=False,
    )
    all_pred = predict_adaptive_peak(mem_mild, frozenset({0, 1, 2, 3}))
    assert all_pred is not None and all_pred > 24 * GIB

    # Measured 2048 tokens on an unpacked run with max_tokens=4096 (ratio=2.0 -> 2.5x scaled extra).
    mem = _mem(
        (1 * GIB,) * 4,
        peak=20 * GIB,
        head=20 * GIB,
        bwd=20 * GIB,
        inp=0,
        measured_tokens=2048,
        max_tokens=4096,
        packed_rows=False,
    )
    relaxed, pred = resolve_relaxed_layers(mem, budget_bytes=25 * GIB)
    assert relaxed == frozenset({3})
    assert pred <= 25 * GIB

    # Unknown max_tokens on unpacked run refuses cleanly (K=0).
    mem_unknown = _mem((1 * GIB,) * 4, measured_tokens=2048, max_tokens=0, packed_rows=False)
    assert predict_adaptive_peak(mem_unknown, frozenset({0})) is None
    relaxed_u, _ = resolve_relaxed_layers(mem_unknown, budget_bytes=100 * GIB)
    assert relaxed_u == frozenset()


class _TinyLayer(GradientCheckpointingLayer):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, dim * 2, bias=False)
        self.fc2 = nn.Linear(dim * 2, dim, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return hidden_states + self.fc2(torch.relu(self.fc1(hidden_states)))


class _TinyModel(nn.Module):
    def __init__(self, num_layers: int = 4, dim: int = 16) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_TinyLayer(dim) for _ in range(num_layers)])
        self.lm_head = nn.Linear(dim, dim, bias=False)
        self.config = SimpleNamespace(get_text_config=lambda: SimpleNamespace())

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None, **_extra) -> None:
        kwargs = {
            k: v
            for k, v in (gradient_checkpointing_kwargs or {"use_reentrant": False}).items()
            if k == "use_reentrant"
        }
        for layer in self.model.layers:
            layer.gradient_checkpointing = True
            layer._gradient_checkpointing_func = lambda fn, *a, _kw=kwargs, **k: torch.utils.checkpoint.checkpoint(
                fn, *a, **_kw, **k
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for layer in self.model.layers:
            h = layer(h)
        return self.lm_head(h)


@pytest.mark.parametrize("use_reentrant", [True, False])
def test_end_to_end_probe_relax_parity_and_restore(use_reentrant: bool):
    torch.manual_seed(0)
    ref_model = _TinyModel(num_layers=4, dim=16)
    test_model = _TinyModel(num_layers=4, dim=16)
    test_model.load_state_dict(ref_model.state_dict())

    enable_scoped_gradient_checkpointing(ref_model, gradient_checkpointing_kwargs={"use_reentrant": use_reentrant})
    enable_scoped_gradient_checkpointing(test_model, gradient_checkpointing_kwargs={"use_reentrant": use_reentrant})

    counter = [100 * (1 << 20)]

    def _alloc() -> int:
        counter[0] += 8 << 20
        return counter[0]

    reader = MemoryReader(
        allocated=_alloc,
        peak=lambda: counter[0],
        reserved_peak=lambda: counter[0],
        reset_peak=lambda: None,
        non_torch=lambda: 0,
    )
    cb = AdaptiveCheckpointingCallback(
        _ctx(num_layers=4, packed_rows=True),
        total_device_bytes=64 * GIB,
        max_tokens=32,
        reader=reader,
    )

    x = torch.randn(2, 16, 16, requires_grad=True)
    state = SimpleNamespace(global_step=0)

    for step in range(1, MEASURE_STEP + 1):
        state.global_step = step
        cb.on_step_begin(None, state, None, model=test_model)
        test_model.zero_grad(set_to_none=True)
        loss = test_model(x).pow(2).mean()
        loss.backward()
        cb.on_pre_optimizer_step(None, state, None)
        cb.on_step_end(None, state, None, model=test_model)

    assert cb.relaxed_layers == frozenset({0, 1, 2, 3})
    assert all(not layer.gradient_checkpointing for layer in test_model.model.layers)

    ref_model.zero_grad(set_to_none=True)
    test_model.zero_grad(set_to_none=True)
    x_ref = x.detach().clone().requires_grad_(True)
    x_test = x.detach().clone().requires_grad_(True)
    loss_ref = ref_model(x_ref).pow(2).mean()
    loss_test = test_model(x_test).pow(2).mean()
    loss_ref.backward()
    loss_test.backward()

    torch.testing.assert_close(loss_test, loss_ref, rtol=0.0, atol=0.0)
    torch.testing.assert_close(x_test.grad, x_ref.grad, rtol=0.0, atol=0.0)
    for (n1, p1), (n2, p2) in zip(ref_model.named_parameters(), test_model.named_parameters(), strict=True):
        assert n1 == n2
        torch.testing.assert_close(p2.grad, p1.grad, rtol=0.0, atol=0.0)

    cb.restore()
    assert all(layer.gradient_checkpointing for layer in test_model.model.layers)


def test_apply_and_restore_preserves_mixed_flags():
    model = _TinyModel(num_layers=4, dim=8)
    for idx, layer in enumerate(model.model.layers):
        layer.gradient_checkpointing = idx % 2 == 0
    saved = apply_relaxed_layers(model, frozenset({0, 1, 2}))
    assert [layer.gradient_checkpointing for layer in model.model.layers] == [False, False, False, False]
    restore_checkpointing_flags(model, saved)
    assert [layer.gradient_checkpointing for layer in model.model.layers] == [True, False, True, False]


def test_builder_detects_active_layer_gc_after_ep_args_cleared(monkeypatch):
    """EP trainers enable scoped GC on decoder layers and clear ``args.gradient_checkpointing=False``."""
    model = _TinyModel(num_layers=4, dim=8)
    model.config = SimpleNamespace()
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})

    monkeypatch.setattr(adaptive_cb.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(adaptive_cb.torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        adaptive_cb.torch.cuda,
        "get_device_properties",
        lambda _dev: SimpleNamespace(total_memory=140 * GIB),
    )
    monkeypatch.setattr(adaptive_cb, "_model_has_cuda_param", lambda _m: True)
    monkeypatch.setattr(adaptive_cb, "rank_min", lambda vals: vals)

    args = SimpleNamespace(
        use_cpu=False,
        gradient_checkpointing=False,
        gradient_checkpointing_kwargs={"use_reentrant": True},
        torch_compile=False,
        auto_find_batch_size=False,
        max_length=1024,
        per_device_train_batch_size=1,
    )
    trainer = SimpleNamespace(
        args=args, model=model, callback_handler=SimpleNamespace(callbacks=[]), data_collator=None
    )
    ctx = SimpleNamespace(
        parallelism_config=SimpleNamespace(pp_size=1, cp_size=1, ep_group_size=4),
        trainer_cls=SimpleNamespace(SYNCS_TO_EXTERNAL_GENERATOR=False),
    )
    cb = build_adaptive_checkpointing_callback(trainer, ctx, single_forward=True)
    assert isinstance(cb, AdaptiveCheckpointingCallback)
    assert cb.context.gradient_checkpointing is True
    assert cb.context.num_layers == 4

    # Partial layer flags must NOT be misclassified as full-GC adaptive candidates.
    model.model.layers[0].gradient_checkpointing = False
    assert build_adaptive_checkpointing_callback(trainer, ctx, single_forward=True) is None


def test_probe_measures_tokens_from_keyword_hidden_states():
    class _KwLayer(GradientCheckpointingLayer):
        def __init__(self, dim: int):
            super().__init__()
            self.proj = nn.Linear(dim, dim, bias=False)

        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            return self.proj(hidden_states)

    model = _TinyModel(num_layers=2, dim=8)
    model.model.layers = nn.ModuleList([_KwLayer(8) for _ in range(2)])
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": False})

    counter = [16 << 20]

    def _alloc() -> int:
        counter[0] += 4 << 20
        return counter[0]

    reader = MemoryReader(
        allocated=_alloc,
        peak=lambda: counter[0],
        reserved_peak=lambda: counter[0],
        reset_peak=lambda: None,
        non_torch=lambda: 0,
    )
    probe = AdaptiveStepProbe(model, reader, max_tokens=64, packed_rows=False)
    x = torch.randn(2, 16, 8, requires_grad=True)
    h = x
    for layer in model.model.layers:
        h = layer(hidden_states=h)
    h.pow(2).mean().backward()
    reading = probe.close(collect=True)
    assert reading is not None
    assert reading.measured_tokens == 32
    assert reading.step.layer_input_bytes == x.untyped_storage().nbytes()


def test_activation_aware_ep_budget_and_lockstep_frozen_pricing():
    # Inkling-2-Small EP4 on 141 GiB H200: 111.8 GiB static peak, 118 GiB reserved, 0.4 GiB recompute swing.
    inkling_step = StepMemory(
        peak=int(111.8 * GIB),
        head_phase_peak=int(111.4 * GIB),
        backward_peak=int(111.8 * GIB),
        layer_recompute_bytes=int(0.4 * GIB),
        layer_input_bytes=18 << 20,
        reserved_peak=118 * GIB,
        non_torch_bytes=2 * GIB,
    )
    budget = resolve_adaptive_budget_bytes(inkling_step, 141 * GIB, ep_group_size=4)
    assert budget > int(119.0 * GIB), f"Expected >119 GiB usable budget, got {budget / GIB:.2f} GiB"
    assert budget < int(124.0 * GIB)

    # Tight Nemotron 8192x6 on 141 GiB H200: 107.8 GiB peak, 135.2 GiB reserved -> must stay below peak (0 relaxed).
    tight_step = StepMemory(
        peak=int(107.8 * GIB),
        head_phase_peak=int(100.0 * GIB),
        backward_peak=int(107.8 * GIB),
        layer_recompute_bytes=int(1.2 * GIB),
        layer_input_bytes=256 << 20,
        reserved_peak=int(135.2 * GIB),
        non_torch_bytes=3 * GIB,
    )
    tight_budget = resolve_adaptive_budget_bytes(tight_step, 141 * GIB, ep_group_size=4)
    assert tight_budget < tight_step.peak

    # Small-static EP8 on 288 GiB B300 must keep 25% EP margin on remaining dynamic capacity (never exceeding 85% cap).
    small_static_step = StepMemory(
        peak=42 * GIB,
        head_phase_peak=35 * GIB,
        backward_peak=42 * GIB,
        layer_recompute_bytes=2 * GIB,
        layer_input_bytes=64 << 20,
        reserved_peak=46 * GIB,
        non_torch_bytes=4 * GIB,
    )
    small_budget = resolve_adaptive_budget_bytes(small_static_step, 288 * GIB, ep_group_size=8)
    assert small_budget < int(215 * GIB)

    # Zero peak/reserved must not raise ZeroDivisionError.
    zero_step = StepMemory(0, 0, 0, 0, 0, 0, 0)
    assert resolve_adaptive_budget_bytes(zero_step, 141 * GIB, ep_group_size=4) == 0

    # Lockstep FSDP2 frozen pricing must read ``_lockstep_frozen_tracker`` (matching fsdp.py).
    model = _TinyModel(num_layers=2, dim=8)
    for layer in model.model.layers:
        layer.fc1.weight.requires_grad_(False)
        layer.fc1._get_fsdp_state = lambda: object()
    assert layer_fsdp_frozen_unsharded_bytes(model) == (0, 0)
    model._lockstep_frozen_tracker = object()
    expected = model.model.layers[0].fc1.weight.numel() * model.model.layers[0].fc1.weight.element_size()
    assert layer_fsdp_frozen_unsharded_bytes(model) == (expected, expected)

    # Process-wide adaptive_probe_active refcount cleans up on exit and exception.
    assert not is_adaptive_probe_active()
    with adaptive_probe_active():
        assert is_adaptive_probe_active()
    assert not is_adaptive_probe_active()
    with pytest.raises(RuntimeError):
        with adaptive_probe_active():
            assert is_adaptive_probe_active()
            raise RuntimeError("boom")
    assert not is_adaptive_probe_active()


def test_resolve_max_tokens_offline_grpo_and_arrow_dataset_bound():
    """Offline GRPO derives nominal tokens from prompt+completion caps and tightens to exact Arrow max row length."""

    class _FakeDataset:
        def __init__(self, table: pa.Table):
            self.data = table

        def __len__(self) -> int:
            return self.data.num_rows

    grpo_cfg = SimpleNamespace(
        max_length=None,
        max_prompt_length=512,
        max_completion_length=4096,
        per_device_train_batch_size=8,
    )
    pcfg = SimpleNamespace(cp_size=1)
    assert adaptive_cb._resolve_max_tokens(grpo_cfg, pcfg) == 8 * (512 + 4096)

    # OfflineGRPO pads prompts and completions independently: max(p) + max(c), not max(p_i + c_i).
    tbl = pa.table(
        {
            "prompt_input_ids": [[1] * 512, [2] * 200],
            "completion_input_ids": [[3] * 100, [4] * 1042],
        }
    )
    assert adaptive_cb._resolve_max_tokens(grpo_cfg, pcfg, train_dataset=_FakeDataset(tbl), scan_dataset=True) == 8 * (
        512 + 1042
    )

    # Nominal cap still bounds rows longer than max_length in unpacked SFT.
    sft_cfg = SimpleNamespace(max_length=1024, per_device_train_batch_size=2)
    long_tbl = pa.table({"input_ids": [[1] * 2048, [2] * 500]})
    assert (
        adaptive_cb._resolve_max_tokens(sft_cfg, pcfg, train_dataset=_FakeDataset(long_tbl), scan_dataset=True)
        == 2 * 1024
    )
    short_tbl = pa.table({"input_ids": [[1] * 600, [2] * 500]})
    assert (
        adaptive_cb._resolve_max_tokens(sft_cfg, pcfg, train_dataset=_FakeDataset(short_tbl), scan_dataset=True)
        == 2 * 600
    )

    # Non-Arrow / streaming dataset cleanly falls back to nominal cap.
    assert adaptive_cb._resolve_max_tokens(grpo_cfg, pcfg, train_dataset=iter([1, 2, 3]), scan_dataset=True) == 8 * (
        512 + 4096
    )


class _SubblockAttn(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, dim, bias=False)

    def forward(self, *, hidden_states: torch.Tensor, key_hidden_states: torch.Tensor | None = None):
        k_in = hidden_states if key_hidden_states is None else key_hidden_states
        return torch.tanh(self.q(hidden_states) + self.k(k_in)), None


class _SubblockMLP(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, dim * 2, bias=False)
        self.fc2 = nn.Linear(dim * 2, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.nn.functional.silu(self.fc1(x)))


class _TwoSubblockLayer(GradientCheckpointingLayer):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.self_attn = _SubblockAttn(dim)
        self.mlp = _SubblockMLP(dim)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        attn_out, _ = self.self_attn(hidden_states=hidden_states, key_hidden_states=hidden_states)
        h = hidden_states + attn_out
        return h + self.mlp(h)


class _TwoSubblockModel(nn.Module):
    def __init__(self, num_layers: int = 3, dim: int = 8) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_TwoSubblockLayer(dim) for _ in range(num_layers)])
        self.config = SimpleNamespace(get_text_config=lambda: SimpleNamespace())

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None, **_extra) -> None:
        kwargs = {
            k: v
            for k, v in (gradient_checkpointing_kwargs or {"use_reentrant": False}).items()
            if k == "use_reentrant"
        }
        for layer in self.model.layers:
            layer.gradient_checkpointing = True
            layer._gradient_checkpointing_func = lambda fn, *a, _kw=kwargs, **k: torch.utils.checkpoint.checkpoint(
                fn, *a, **_kw, **k
            )


def test_subblock_discovery_and_mckp_solver():
    # Discovery accepts standard (self_attn, mlp) and rejects parallel-MoE (Gemma4) and single-mixer (Nemotron) layers.
    model = _TwoSubblockModel(num_layers=2, dim=8)
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
    pair = find_layer_subblocks(model.model.layers[0])
    assert pair == (model.model.layers[0].self_attn, model.model.layers[0].mlp)

    model.model.layers[0].experts = nn.Linear(8, 8)
    assert find_layer_subblocks(model.model.layers[0]) is None

    single_mixer = _TwoSubblockLayer(8)
    single_mixer._gradient_checkpointing_func = model.model.layers[1]._gradient_checkpointing_func
    del single_mixer.mlp
    assert find_layer_subblocks(single_mixer) is None

    # Inkling-2-Small EP4 profile: 48 layers; Attn = 80 MiB / 1200 us (15.4 ms/GiB), MoE = 460 MiB / 1000 us (2.2 ms/GiB).
    # With frozen-bank ROI floor 4000 us/GiB and 6.5 GiB max_relax_bytes -> all 48 layers choose unckpt_attn, 0 full.
    n = 48
    attn_b = 80 << 20
    full_b = 540 << 20
    mlp_b = 460 << 20
    step = StepMemory(
        peak=112 * GIB,
        head_phase_peak=111 * GIB,
        backward_peak=112 * GIB,
        layer_recompute_bytes=560 << 20,
        layer_input_bytes=16 << 20,
        reserved_peak=116 * GIB,
        non_torch_bytes=2 * GIB,
    )
    mem_inkling = AdaptiveLayerMemory(
        step=step,
        layer_extra_bytes=(full_b,) * n,
        layer_recompute_bytes=(full_b + (16 << 20),) * n,
        layer_recompute_us=(2200,) * n,
        measured_tokens=1024,
        max_tokens=1024,
        packed_rows=True,
        unckpt_attn_extra_bytes=(attn_b,) * n,
        unckpt_attn_saved_us=(1200,) * n,
        unckpt_mlp_extra_bytes=(mlp_b,) * n,
        unckpt_mlp_saved_us=(1000,) * n,
    )
    plan, pred = resolve_adaptive_plan(
        mem_inkling,
        budget_bytes=122 * GIB,
        min_roi_us_per_gib=4_000.0,
        max_relax_bytes=int(6.5 * GIB),
    )
    assert len(plan) == n
    assert all(m == "unckpt_attn" for m in plan.values())
    assert pred <= 122 * GIB

    # Concave upgrade + leftover packing: 2 layers with full=2 GiB/3000 us, attn=0.5 GiB/1500 us -> budget +2.5 GiB
    # selects both attn first (3000 us/GiB), then upgrades suffix layer 1 to full_unckpt (+1.5 GiB -> +1500 us).
    mem_upgrade = AdaptiveLayerMemory(
        step=StepMemory(10 * GIB, 10 * GIB, 10 * GIB, 2 * GIB, 0, 10 * GIB, 0),
        layer_extra_bytes=(2 * GIB, 2 * GIB),
        layer_recompute_bytes=(2 * GIB, 2 * GIB),
        layer_recompute_us=(3000, 3000),
        measured_tokens=1024,
        max_tokens=1024,
        packed_rows=True,
        unckpt_attn_extra_bytes=(GIB // 2, GIB // 2),
        unckpt_attn_saved_us=(1500, 1500),
        unckpt_mlp_extra_bytes=(int(1.5 * GIB), int(1.5 * GIB)),
        unckpt_mlp_saved_us=(1500, 1500),
    )
    plan_up, pred_up = resolve_adaptive_plan(mem_upgrade, budget_bytes=int(12.5 * GIB))
    assert plan_up == {0: "unckpt_attn", 1: "full_unckpt"}
    assert pred_up == int(12.5 * GIB)

    # Zero-cost layer that still executed recompute (rec = inp > 0, extra = 0) must be relaxed cleanly.
    mem_zero = _mem((0, 2 * GIB), us=(500, 500), peak=10 * GIB, head=10 * GIB, bwd=10 * GIB, inp=64 << 20)
    plan_zero, _ = resolve_adaptive_plan(mem_zero, budget_bytes=11 * GIB)
    assert plan_zero == {0: "full_unckpt"}


@pytest.mark.parametrize("use_reentrant", [True, False])
def test_subblock_checkpointing_hook_free_and_gradient_parity(use_reentrant: bool):
    torch.manual_seed(7)
    ref = _TwoSubblockModel(num_layers=3, dim=8)
    sub = _TwoSubblockModel(num_layers=3, dim=8)
    sub.load_state_dict(ref.state_dict())

    # Freeze Layer 0's input AND Layer 0's self_attn to verify reentrant sub-block checkpointing still delivers
    # exact gradients to Layer 0's trainable mlp even when all tensor inputs to mlp have requires_grad=False!
    for m in (ref, sub):
        for p in m.model.layers[0].self_attn.parameters():
            p.requires_grad_(False)

    enable_scoped_gradient_checkpointing(sub, gradient_checkpointing_kwargs={"use_reentrant": use_reentrant})
    for layer in sub.model.layers:
        layer.gradient_checkpointing = True

    # Measure via AdaptiveStepProbe first and confirm subblock probe cleanup leaves zero attributes or hooks.
    alloc_state = [1024]

    def _bump_alloc() -> int:
        alloc_state[0] += 4096
        return alloc_state[0]

    reader = MemoryReader(
        allocated=_bump_alloc,
        peak=lambda: alloc_state[0],
        reserved_peak=lambda: alloc_state[0],
        non_torch=lambda: 0,
        reset_peak=lambda: None,
    )
    probe = AdaptiveStepProbe(sub, reader, max_tokens=16, packed_rows=True)
    x_probe = torch.randn(2, 8, 8)
    h = x_probe
    for layer in sub.model.layers:
        h = layer(h)
    h.pow(2).mean().backward()
    reading = probe.close(collect=True)
    assert reading is not None
    assert len(reading.unckpt_attn_extra_bytes) == 3
    assert all(b > 0 for b in reading.unckpt_attn_extra_bytes)
    assert all(b > 0 for b in reading.unckpt_mlp_extra_bytes)
    for layer in sub.model.layers:
        assert not hasattr(layer.self_attn, "_halo_subblock_probe")
        assert not hasattr(layer.mlp, "_halo_subblock_probe")
    sub.zero_grad()

    # Apply mixed plan: Layer 0 unckpt_attn (mlp checkpointed with frozen input!), Layer 1 unckpt_mlp, Layer 2 full.
    plan = {0: "unckpt_attn", 1: "unckpt_mlp", 2: "full_unckpt"}
    saved = apply_adaptive_plan(sub, plan)

    assert is_subblock_checkpointed(sub.model.layers[0], "mlp")
    assert not is_subblock_checkpointed(sub.model.layers[0], "attn")
    assert is_subblock_checkpointed(sub.model.layers[1], "attn")
    assert not is_subblock_checkpointed(sub.model.layers[1], "mlp")
    assert not is_subblock_checkpointed(sub.model.layers[2], "attn")
    assert not is_subblock_checkpointed(sub.model.layers[2], "mlp")

    # Verify zero hooks, zero instance-level forward patches, and exact original classes preserved.
    for layer in sub.model.layers:
        for child in (layer.self_attn, layer.mlp):
            assert not child._forward_hooks
            assert not child._forward_pre_hooks
            assert not child._backward_hooks
            assert not child._backward_pre_hooks
            assert "forward" not in vars(child)
        assert type(layer.self_attn) is _SubblockAttn
        assert type(layer.mlp) is _SubblockMLP

    # Frozen input tensor (requires_grad=False) -> Layer 0 mlp must STILL receive bit-exact non-zero gradients!
    x = torch.randn(2, 8, 8, requires_grad=False)
    h_ref = x
    for layer in ref.model.layers:
        h_ref = layer(h_ref)
    loss_ref = h_ref.pow(2).mean()
    loss_ref.backward()

    h_sub = x
    for layer in sub.model.layers:
        h_sub = layer(h_sub)
    loss_sub = h_sub.pow(2).mean()
    loss_sub.backward()

    assert torch.allclose(loss_sub, loss_ref, atol=1e-6, rtol=1e-6)
    for (n_r, p_r), (n_s, p_s) in zip(ref.named_parameters(), sub.named_parameters(), strict=True):
        assert n_r == n_s
        if p_r.requires_grad:
            assert p_s.grad is not None, f"missing grad on {n_s}"
            assert p_s.grad.abs().max() > 0, f"zero grad on {n_s}"
            assert torch.allclose(p_s.grad, p_r.grad, atol=1e-6, rtol=1e-6), f"grad mismatch on {n_s}"
        else:
            assert p_s.grad is None

    # Lockstep FSDP subblock frozen byte accounting matches attn/mlp split on FSDP-wrapped leaf linears.
    sub._lockstep_frozen_tracker = object()
    sub.model.layers[0].self_attn.q._get_fsdp_state = lambda: object()
    sub.model.layers[0].self_attn.k._get_fsdp_state = lambda: object()
    attn_frz, mlp_frz = layer_subblock_fsdp_frozen_unsharded_bytes(sub)
    expected_attn = sum(p.numel() * p.element_size() for p in sub.model.layers[0].self_attn.parameters())
    assert attn_frz[0] == expected_attn and mlp_frz[0] == 0

    # Restore cleans all flags and sub-block state.
    restore_adaptive_plan(sub, saved)
    for layer in sub.model.layers:
        assert layer.gradient_checkpointing is True
        assert not hasattr(layer, "_halo_subblock_mode")
        assert not hasattr(layer.self_attn, "_halo_subblock_ckpt")
        assert not hasattr(layer.mlp, "_halo_subblock_ckpt")
        assert not is_subblock_checkpointed(layer, "attn")
        assert not is_subblock_checkpointed(layer, "mlp")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
