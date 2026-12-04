"""MoEMetricsCallback's expert-load all-reduce must be reached by every rank, or none. A rank with no captured router
logits returning early is a NCCL hang, and a payload shaped by the local max is a size mismatch."""

from __future__ import annotations

import pytest
import torch

from halo.callbacks import moe_metrics
from halo.callbacks.moe_metrics import MoEMetricsCallback


class _State:
    def __init__(self, global_step: int):
        self.global_step = global_step


class _RecordingDist:
    """Records every all-reduce payload shape. ``get_world_size`` also stands in for :func:`get_global_world_size`, and
    ``rank_max`` for the dims agreement."""

    ReduceOp = torch.distributed.ReduceOp

    def __init__(self, world_size: int = 2):
        self._world_size = world_size
        self.calls: list[tuple[int, ...]] = []

    def get_world_size(self):
        return self._world_size

    def all_reduce(self, tensor, op=None, group=None):
        self.calls.append(tuple(tensor.shape))
        return None

    def rank_max(self, values, group=None):
        self.calls.append((len(values),))
        return list(values)


def _install(monkeypatch, stub: _RecordingDist) -> None:
    monkeypatch.setattr(moe_metrics, "dist", stub)
    monkeypatch.setattr(moe_metrics, "rank_max", stub.rank_max)
    monkeypatch.setattr(moe_metrics, "get_global_world_size", stub.get_world_size)


@pytest.fixture
def recording_dist(monkeypatch):
    stub = _RecordingDist()
    _install(monkeypatch, stub)
    return stub


def _callback(counters):
    cb = MoEMetricsCallback(topk=1)
    cb._counters = counters
    return cb


@pytest.mark.parametrize("counters", [[], [None, None]], ids=["never-captured", "hooked-but-idle"])
def test_rank_with_no_counters_still_joins_the_collective(recording_dist, counters):
    """Both spellings of captured-nothing behave alike: no hook ever fired, and hooked routers that never ran."""
    cb = _callback(counters)

    cb.on_step_end(args=None, state=_State(global_step=1), control=None)

    assert recording_dist.calls, (
        "a rank with no captured router logits issued NO collective on a logging step, while a rank "
        "with counters issues two — that is a NCCL hang"
    )
    assert recording_dist.calls[0] == (2,), "the first collective must be the 2-element dims agreement"


def test_rank_with_counters_agrees_dims_before_reducing_payload(recording_dist):
    cb = _callback([torch.ones(4), torch.ones(4)])

    cb.on_step_end(args=None, state=_State(global_step=1), control=None)

    assert recording_dist.calls[0] == (2,), "dims must be agreed before the payload is built"
    assert len(recording_dist.calls) == 2, "expected dims agreement + payload reduce"


def test_non_logging_step_issues_no_collective_on_any_rank(recording_dist):
    """The skip gate is rank-uniform trainer state, so skipping entirely is safe."""
    cb = MoEMetricsCallback(topk=1, log_every_n_steps=10)
    cb._counters = [torch.ones(4)]

    cb.on_step_end(args=None, state=_State(global_step=3), control=None)

    assert recording_dist.calls == [], "a non-logging step must issue no collective at all"
    assert torch.equal(cb._counters[0], torch.zeros(4)), "counters must still be zeroed each step"


def test_subsequent_logging_steps_reuse_agreed_shape_without_rank_max(recording_dist):
    """After step 1 agrees a non-empty (num_layers, max_e) across ranks, later steps skip the extra rank_max sync."""
    cb = _callback([torch.tensor([3.0, 1.0, 2.0, 2.0]), torch.tensor([2.0, 2.0, 2.0, 2.0])])

    cb.on_step_end(args=None, state=_State(global_step=1), control=None)
    assert recording_dist.calls == [(2,), (2, 4)], "step 1 must agree shape then all-reduce payload"

    cb._counters = [torch.tensor([4.0, 0.0, 2.0, 2.0]), torch.tensor([1.0, 3.0, 2.0, 2.0])]
    cb.on_step_end(args=None, state=_State(global_step=2), control=None)
    assert recording_dist.calls == [(2,), (2, 4), (2, 4)], "step 2 must reuse agreed shape without a second rank_max"
    assert [row.tolist() for row in cb._run_counts] == [[7, 1, 4, 4], [3, 5, 4, 4]]

    cb._counters = [torch.ones(5), torch.ones(5)]
    with pytest.raises(RuntimeError, match="router counts grew mid-run"):
        cb.on_step_end(args=None, state=_State(global_step=3), control=None)


def test_declined_wiring_issues_no_collective_on_any_step(recording_dist):
    """When on_train_begin declines wiring from rank-uniform config (e.g. moe_balancing=none), on_step_end must not
    issue per-step rank_max collectives."""
    model = torch.nn.Linear(2, 2)
    model.config = type("Cfg", (), {"output_router_logits": False})()
    cb = MoEMetricsCallback(topk=1, enable_router_logits=False, log_every_n_steps=1)
    cb.on_train_begin(args=None, state=_State(global_step=0), control=None, model=model)

    cb.on_step_end(args=None, state=_State(global_step=1), control=None)
    cb.on_step_end(args=None, state=_State(global_step=2), control=None)
    assert recording_dist.calls == [], "declined wiring must never trigger rank_max collectives"


def test_wired_empty_hooks_cache_zero_shape_after_step_one(recording_dist):
    """When hooks are wired but capture nothing on step 1 (e.g. EP bypasses HF routers), later steps skip rank_max."""
    cb = _callback([None, None])
    cb._hook_handles = [object()]

    cb.on_step_end(args=None, state=_State(global_step=1), control=None)
    assert recording_dist.calls == [(2,)], "step 1 checks global shape once"

    cb.on_step_end(args=None, state=_State(global_step=2), control=None)
    assert recording_dist.calls == [(2,)], "step 2 reuses cached empty shape without another rank_max"


def test_non_main_rank_joins_collective_but_skips_metric_reduction(recording_dist, monkeypatch):
    """Non-main ranks still join all_reduce to avoid deadlocks, while skipping the D2H metric reduction."""
    called = []
    monkeypatch.setattr(moe_metrics, "is_global_main_process", lambda: False)
    monkeypatch.setattr(moe_metrics, "compute_moe_load_metrics", lambda *a, **kw: called.append(True) or {})
    cb = _callback([torch.tensor([3.0, 1.0, 2.0, 2.0])])
    cb.on_step_end(args=None, state=_State(global_step=1), control=None)

    assert recording_dist.calls == [(2,), (1, 4)], "non-main rank must still join dims agreement and payload all_reduce"
    assert called == [], "non-main rank must skip compute_moe_load_metrics D2H transfer"
    assert cb._pending == {}
    assert [row.tolist() for row in cb._run_counts] == [[3, 1, 2, 2]]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
