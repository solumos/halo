#!/usr/bin/env python
"""CPU contract for ``halo/kernels/selective_log_softmax.py``: exact fallback parity vs TRL, scoped trainer binding
and cleanup on error, and zero-padded logits metadata validation."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from torch.utils import _pytree as torch_pytree
from transformers.modeling_outputs import CausalLMOutputWithPast
from trl.trainer import grpo_trainer as trl_grpo_mod
from trl.trainer import utils as trl_utils
from trl.trainer.utils import selective_log_softmax as trl_selective_log_softmax

from halo.kernels import selective_log_softmax as slsm
from halo.models.attention import backend_setup
from halo.trainers.grpo.offline import trainer as offline_trainer_mod
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from halo.trainers.grpo.online import DistributedOnlineGRPOTrainer


def test_cpu_fallback_matches_trl_across_dtypes_views_and_row_mask(monkeypatch):
    torch.manual_seed(0)
    for dtype in (torch.float32, torch.bfloat16):
        logits = torch.randn(3, 9, 37, dtype=dtype)
        # Non-contiguous slice matching OfflineGRPOTrainer's logits[:, :-1, :][:, -K:].
        sliced = logits[:, :-1, :][:, -6:]
        index = torch.randint(0, 37, (3, 6), dtype=torch.long)
        row_mask = torch.tensor([[1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 0], [1, 0, 0, 0, 0, 0]], dtype=torch.long)

        ref = trl_selective_log_softmax(sliced, index)
        got = slsm.fused_selective_log_softmax(sliced, index)
        assert got.dtype == ref.dtype
        assert torch.allclose(got.float(), ref.float(), atol=1e-5, rtol=1e-5)

        ref_m = trl_selective_log_softmax(sliced, index, row_mask=row_mask)
        got_m = slsm.fused_selective_log_softmax(sliced, index, row_mask=row_mask)
        assert torch.equal(got_m[row_mask == 0], torch.zeros_like(got_m[row_mask == 0]))
        assert torch.allclose(got_m.float(), ref_m.float(), atol=1e-5, rtol=1e-5)

        monkeypatch.setenv("HALO_FUSED_SELECTIVE_LOG_SOFTMAX", "0")
        assert slsm.uses_fused_selective_log_softmax() is False
        got_off = slsm.fused_selective_log_softmax(sliced, index, fallback=trl_selective_log_softmax)
        assert torch.equal(got_off, ref)
        monkeypatch.setenv("HALO_FUSED_SELECTIVE_LOG_SOFTMAX", "1")


def test_scoped_binding_rebinds_trainer_and_restores_on_exception(monkeypatch):
    monkeypatch.setenv("HALO_FUSED_SELECTIVE_LOG_SOFTMAX", "1")
    assert offline_trainer_mod.selective_log_softmax is trl_selective_log_softmax

    with slsm.scoped_fused_selective_log_softmax(OfflineGRPOTrainer._get_per_token_logps):
        assert offline_trainer_mod.selective_log_softmax is not trl_selective_log_softmax
        # Global TRL symbol must remain untouched so TRLPreferenceMixin assertions stay valid.
        assert trl_utils.selective_log_softmax is trl_selective_log_softmax
    assert offline_trainer_mod.selective_log_softmax is trl_selective_log_softmax

    with pytest.raises(RuntimeError, match="boom"):
        with slsm.scoped_fused_selective_log_softmax(OfflineGRPOTrainer):
            assert offline_trainer_mod.selective_log_softmax is not trl_selective_log_softmax
            raise RuntimeError("boom")
    assert offline_trainer_mod.selective_log_softmax is trl_selective_log_softmax

    # Online GRPO decorates _get_per_token_logps_and_entropies with @profiling_decorator and dispatches via
    # _full_logits_logps; scoped_fused_selective_log_softmax must unwrap decorators and rebind trl_grpo_mod too.
    assert trl_grpo_mod.selective_log_softmax is trl_selective_log_softmax
    with slsm.scoped_fused_selective_log_softmax(DistributedOnlineGRPOTrainer):
        assert trl_grpo_mod.selective_log_softmax is not trl_selective_log_softmax
        assert trl_utils.selective_log_softmax is trl_selective_log_softmax
    assert trl_grpo_mod.selective_log_softmax is trl_selective_log_softmax


def test_compact_logits_slicing_pytree_materialization_and_scope(monkeypatch):
    """_CompactLogits slices O(1) without scattering, exposes _compact as its sole pytree leaf (for FSDP2
    post-forward hooks and Halo lockstep backward cleanup), transparently materializes on non-slice ops, and
    scoped_compact_full_logits resets cleanly even on exception."""
    monkeypatch.setenv("HALO_FUSED_SELECTIVE_LOG_SOFTMAX", "1")
    assert not slsm.is_compact_full_logits_enabled()
    with slsm.scoped_compact_full_logits():
        assert slsm.is_compact_full_logits_enabled()
        monkeypatch.setenv("HALO_FUSED_SELECTIVE_LOG_SOFTMAX", "0")
        assert not slsm.is_compact_full_logits_enabled()
        monkeypatch.setenv("HALO_FUSED_SELECTIVE_LOG_SOFTMAX", "1")
    assert not slsm.is_compact_full_logits_enabled()

    with pytest.raises(RuntimeError, match="compact-boom"):
        with slsm.scoped_compact_full_logits():
            assert slsm.is_compact_full_logits_enabled()
            raise RuntimeError("compact-boom")
    assert not slsm.is_compact_full_logits_enabled()

    torch.manual_seed(11)
    bsz, full_seq, vocab = 2, 9, 17
    mask = torch.tensor(
        [[1, 1, 1, 1, 1, 0, 0, 0, 0], [0, 0, 1, 1, 1, 1, 1, 1, 1]],
        dtype=torch.bool,
    )
    active_idx = torch.nonzero(mask.reshape(-1), as_tuple=False).flatten()
    inv_idx = torch.full((bsz * full_seq,), -1, dtype=torch.int32)
    inv_idx[active_idx] = torch.arange(active_idx.numel(), dtype=torch.int32)
    compact = torch.randn(active_idx.numel(), vocab, dtype=torch.float32, requires_grad=True)

    scatter_calls = 0

    def _cpu_scatter(src: torch.Tensor, a_idx: torch.Tensor, _inv: torch.Tensor, total: int) -> torch.Tensor:
        nonlocal scatter_calls
        scatter_calls += 1
        out = src.new_zeros((total, src.shape[-1]))
        out[a_idx] = src
        return out

    wrapped = slsm.build_compact_logits(compact, active_idx, inv_idx.view(bsz, full_seq), scatter_fn=_cpu_scatter)
    assert wrapped.shape == (bsz, full_seq, vocab)
    assert wrapped.size(1) == full_seq and wrapped.numel() == bsz * full_seq * vocab
    assert wrapped.dtype == torch.float32 and wrapped.requires_grad

    # O(1) chained sequence slices and detach() must never trigger scatter_fn.
    s1 = wrapped[:, :-1, :]
    s2 = s1[:, -6:]
    assert isinstance(s2, slsm._CompactLogits)
    assert s2.shape == (bsz, 6, vocab)
    assert s2._t_start == 2 and s2._t_end == 8
    assert isinstance(s2.detach(), slsm._CompactLogits) and not s2.detach().requires_grad
    empty_s = s2[:, 5:2, :]
    assert isinstance(empty_s, slsm._CompactLogits) and empty_s.shape == (bsz, 0, vocab)
    assert scatter_calls == 0

    # PyTorch pytree integration (used by FSDP2 post-forward and Halo _attach_backward_cleanup):
    # _compact must be the sole Tensor leaf inside CausalLMOutputWithPast, and tree_map must preserve _CompactLogits.
    out_obj = CausalLMOutputWithPast(logits=wrapped)
    leaves = torch_pytree.tree_leaves(out_obj)
    assert len(leaves) == 1 and leaves[0] is compact
    mapped = torch_pytree.tree_map(lambda t: t * 2.0, out_obj)
    assert isinstance(mapped.logits, slsm._CompactLogits)
    assert scatter_calls == 0

    # Transparent materialization on torch functions, tensor methods, arithmetic, and CPU selective_log_softmax.
    dense_ref = torch.zeros(bsz * full_seq, vocab)
    dense_ref[active_idx] = compact.detach()
    dense_slice = dense_ref.view(bsz, full_seq, vocab)[:, 2:8, :]

    assert torch.allclose(s2 + 1.0, dense_slice + 1.0)
    assert torch.allclose(s2.float(), dense_slice)
    assert torch.allclose(F.log_softmax(s2, dim=-1), F.log_softmax(dense_slice, dim=-1))
    assert scatter_calls == 3

    # Backward through materialized CPU fallback reaches compact cleanly with exact zero grad outside the slice.
    idx = torch.randint(0, vocab, (bsz, 6), dtype=torch.long)
    logps = slsm.fused_selective_log_softmax(s2, idx)
    logps.sum().backward()
    assert compact.grad is not None
    t_coords = active_idx % full_seq
    outside = (t_coords < 2) | (t_coords >= 8)
    assert outside.any() and not compact.grad[outside].any()


def test_deferred_softcap_and_compact_softcap_pytree_and_materialize():
    """Wave 15A deferred softcap wrappers (both dense and compact) slice O(1) without calling transform_fn/scatter_fn,
    preserve softcap metadata through pytree round-trips, and apply transform_fn + scatter_fn on materialization."""
    torch.manual_seed(19)
    bsz, full_seq, vocab = 2, 8, 19
    scale, cap = 0.25, 15.0

    def _apply_softcap(x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(x * (scale / cap)) * cap

    # 1. Dense deferred softcap wrapper (inv_idx_2d is None).
    transform_calls = 0

    def _counting_transform(x: torch.Tensor) -> torch.Tensor:
        nonlocal transform_calls
        transform_calls += 1
        return _apply_softcap(x)

    raw = torch.randn(bsz, full_seq, vocab, dtype=torch.float32, requires_grad=True)
    wrapped_dense = slsm.build_deferred_softcap_logits(
        raw, logit_scale=scale, softcap=cap, transform_fn=_counting_transform
    )
    assert wrapped_dense.shape == (bsz, full_seq, vocab)
    s_dense = wrapped_dense[:, :-1, :][:, -5:]
    assert isinstance(s_dense, slsm._CompactLogits)
    assert s_dense.shape == (bsz, 5, vocab)
    assert s_dense._logit_scale == scale and s_dense._softcap == cap
    assert transform_calls == 0

    # Pytree flatten/unflatten must expose raw as sole leaf and preserve softcap metadata.
    out_obj = CausalLMOutputWithPast(logits=s_dense)
    leaves = torch_pytree.tree_leaves(out_obj)
    assert len(leaves) == 1 and leaves[0] is raw
    mapped = torch_pytree.tree_map(lambda t: t + 0.0, out_obj)
    assert isinstance(mapped.logits, slsm._CompactLogits)
    assert mapped.logits._logit_scale == scale and mapped.logits._softcap == cap
    assert transform_calls == 0

    # CPU fallback materializes via transform_fn and matches explicit softcap + selective_log_softmax fwd & bwd.
    idx = torch.randint(0, vocab, (bsz, 5), dtype=torch.long)
    logps_got = slsm.fused_selective_log_softmax(s_dense, idx)
    logps_got.sum().backward()
    assert transform_calls == 1
    raw_ref = raw.detach().clone().requires_grad_(True)
    logps_ref = trl_selective_log_softmax(_apply_softcap(raw_ref[:, 2:7, :]), idx)
    logps_ref.sum().backward()
    torch.testing.assert_close(logps_got, logps_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(raw.grad, raw_ref.grad, rtol=1e-5, atol=1e-5)

    # 2. Compact deferred softcap wrapper (inv_idx_2d != None): materialization transforms THEN scatters.
    mask = torch.tensor([[1, 1, 1, 1, 0, 0, 0, 0], [0, 1, 1, 1, 1, 1, 1, 0]], dtype=torch.bool)
    a_idx = torch.nonzero(mask.reshape(-1), as_tuple=False).flatten()
    inv_idx = torch.full((bsz * full_seq,), -1, dtype=torch.int32)
    inv_idx[a_idx] = torch.arange(a_idx.numel(), dtype=torch.int32)
    c_raw = torch.randn(a_idx.numel(), vocab, dtype=torch.float32, requires_grad=True)
    scatter_calls = 0

    def _cpu_scatter(src: torch.Tensor, ai: torch.Tensor, _inv: torch.Tensor, total: int) -> torch.Tensor:
        nonlocal scatter_calls
        scatter_calls += 1
        out = src.new_zeros((total, src.shape[-1]))
        out[ai] = src
        return out

    wrapped_c = slsm.build_compact_logits(
        c_raw,
        a_idx,
        inv_idx.view(bsz, full_seq),
        scatter_fn=_cpu_scatter,
        logit_scale=scale,
        softcap=cap,
        transform_fn=_counting_transform,
    )
    s_c = wrapped_c[:, :-1, :][:, -5:]
    assert transform_calls == 1 and scatter_calls == 0
    lp_c = slsm.fused_selective_log_softmax(s_c, idx)
    lp_c.sum().backward()
    assert transform_calls == 2 and scatter_calls == 1

    c_ref = c_raw.detach().clone().requires_grad_(True)
    full_ref = c_ref.new_zeros((bsz * full_seq, vocab))
    full_ref[a_idx] = _apply_softcap(c_ref)
    lp_c_ref = trl_selective_log_softmax(full_ref.view(bsz, full_seq, vocab)[:, 2:7, :], idx)
    lp_c_ref.sum().backward()
    torch.testing.assert_close(lp_c, lp_c_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(c_raw.grad, c_ref.grad, rtol=1e-5, atol=1e-5)


def test_compact_logits_consume_in_bwd_safety_invariants():
    """consume_in_bwd=True requires a non-leaf non-view tensor, preserves its inplace state across slices and
    identity pytree traversals, cancels on detach()/_materialize()/non-identity or non-tensor pytree maps, and
    raises on post-backward reads after its buffer was consumed."""
    bsz, full_seq, vocab = 2, 6, 11
    mask = torch.tensor([[1, 1, 1, 0, 0, 0], [0, 1, 1, 1, 1, 0]], dtype=torch.bool)
    a_idx = torch.nonzero(mask.reshape(-1), as_tuple=False).flatten()
    inv_idx = torch.full((bsz * full_seq,), -1, dtype=torch.int32)
    inv_idx[a_idx] = torch.arange(a_idx.numel(), dtype=torch.int32)

    def _cpu_scatter(src: torch.Tensor, ai: torch.Tensor, _inv: torch.Tensor, total: int) -> torch.Tensor:
        out = src.new_zeros((total, src.shape[-1]))
        out[ai] = src
        return out

    # Leaf and view tensors must refuse consume_in_bwd=True so caller/base storage is never overwritten.
    c_leaf = torch.randn(a_idx.numel(), vocab, requires_grad=True)
    w_leaf = slsm.build_compact_logits(
        c_leaf, a_idx, inv_idx.view(bsz, full_seq), scatter_fn=_cpu_scatter, consume_in_bwd=True
    )
    assert w_leaf._inplace_state is None
    c_view = (c_leaf * 1.0).view(a_idx.numel(), vocab)
    w_view = slsm.build_compact_logits(
        c_view, a_idx, inv_idx.view(bsz, full_seq), scatter_fn=_cpu_scatter, consume_in_bwd=True
    )
    assert w_view._inplace_state is None

    # Identity slice + identity pytree traversal keep inplace enabled on non-leaf non-view tensors.
    c1 = torch.randn(a_idx.numel(), vocab, requires_grad=True) * 1.0
    w1 = slsm.build_compact_logits(
        c1, a_idx, inv_idx.view(bsz, full_seq), scatter_fn=_cpu_scatter, consume_in_bwd=True
    )
    s1 = w1[:, :-1, :]
    assert s1._inplace_state is w1._inplace_state and w1._inplace_state is not None
    assert w1._inplace_state.allowed and not w1._inplace_state.claimed and w1._inplace_state.data_ptr == c1.data_ptr()
    id_mapped = torch_pytree.tree_map(lambda t: t, CausalLMOutputWithPast(logits=s1))
    assert id_mapped.logits._inplace_state is w1._inplace_state and w1._inplace_state.allowed

    # Non-tensor pytree maps (e.g. shape/device inspection) must not crash and must cancel inplace safely.
    shapes = torch_pytree.tree_map(lambda t: t.shape, CausalLMOutputWithPast(logits=s1))
    assert shapes.logits._compact == c1.shape
    assert not w1._inplace_state.allowed

    # Detached pytree map (same data_ptr, requires_grad=False) must cancel inplace.
    c1d = torch.randn(a_idx.numel(), vocab, requires_grad=True) * 1.0
    w1d = slsm.build_compact_logits(
        c1d, a_idx, inv_idx.view(bsz, full_seq), scatter_fn=_cpu_scatter, consume_in_bwd=True
    )
    det_mapped = torch_pytree.tree_map(lambda t: t.detach(), CausalLMOutputWithPast(logits=w1d))
    assert w1d._inplace_state is not None and not w1d._inplace_state.allowed
    assert det_mapped.logits._inplace_state is None

    # Non-identity pytree transform disables original and drops inplace_state on transformed copy.
    c1s = torch.randn(a_idx.numel(), vocab, requires_grad=True) * 1.0
    w1s = slsm.build_compact_logits(
        c1s, a_idx, inv_idx.view(bsz, full_seq), scatter_fn=_cpu_scatter, consume_in_bwd=True
    )
    scaled = torch_pytree.tree_map(lambda t: t * 2.0, CausalLMOutputWithPast(logits=w1s))
    assert w1s._inplace_state is not None and not w1s._inplace_state.allowed
    assert scaled.logits._inplace_state is None

    # detach() cancels inplace on the shared wrapper.
    c2 = torch.randn(a_idx.numel(), vocab, requires_grad=True) * 1.0
    w2 = slsm.build_compact_logits(
        c2, a_idx, inv_idx.view(bsz, full_seq), scatter_fn=_cpu_scatter, consume_in_bwd=True
    )
    assert w2._inplace_state is not None and w2._inplace_state.allowed
    _ = w2.detach()
    assert not w2._inplace_state.allowed

    # _materialize() cancels inplace on the shared wrapper.
    c3 = torch.randn(a_idx.numel(), vocab, requires_grad=True) * 1.0
    w3 = slsm.build_compact_logits(
        c3, a_idx, inv_idx.view(bsz, full_seq), scatter_fn=_cpu_scatter, consume_in_bwd=True
    )
    assert w3._inplace_state is not None and w3._inplace_state.allowed
    _ = w3._materialize()
    assert not w3._inplace_state.allowed

    # Once consumed in backward, any post-backward read or detach must fail loudly.
    c4 = torch.randn(a_idx.numel(), vocab, requires_grad=True) * 1.0
    w4 = slsm.build_compact_logits(
        c4, a_idx, inv_idx.view(bsz, full_seq), scatter_fn=_cpu_scatter, consume_in_bwd=True
    )
    assert w4._inplace_state is not None
    w4._inplace_state.consumed = True
    with pytest.raises(RuntimeError, match="consumed its buffer in place"):
        w4._materialize()
    with pytest.raises(RuntimeError, match="consumed its buffer in place"):
        w4.detach()

    # Dense build_deferred_softcap_logits accepts fresh 3D nn.Linear views (same numel as non-leaf _base),
    # rejects leaves and partial slices, and preserves/cancels _inplace_state identically.
    lin = torch.nn.Linear(4, vocab, bias=False)
    h3 = torch.randn(bsz, full_seq, 4, requires_grad=True)
    raw3 = lin(h3)
    w_d = slsm.build_deferred_softcap_logits(
        raw3, logit_scale=0.25, softcap=15.0, transform_fn=lambda x: x, consume_in_bwd=True
    )
    assert w_d._inplace_state is not None and w_d._inplace_state.allowed
    assert w_d[:, :-1, :]._inplace_state is w_d._inplace_state
    w_d_leaf = slsm.build_deferred_softcap_logits(
        torch.randn(bsz, full_seq, vocab, requires_grad=True),
        logit_scale=0.25,
        softcap=15.0,
        transform_fn=lambda x: x,
        consume_in_bwd=True,
    )
    assert w_d_leaf._inplace_state is None
    w_d_part = slsm.build_deferred_softcap_logits(
        raw3[:, :-1, :].clone()[:, :2, :],
        logit_scale=0.25,
        softcap=15.0,
        transform_fn=lambda x: x,
        consume_in_bwd=True,
    )
    assert w_d_part._inplace_state is None


def test_resolve_unpad_stats_cpu_parity():
    """resolve_unpad_stats returns exact (n_real, max_seqlen, min_seqlen, safe_pad, n_kept_active) across masks."""
    cases = [
        (torch.ones((2, 6), dtype=torch.long), 0, (12, 6, 6, 1, 12)),
        (torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 0, 0, 0, 0]]), 0, (6, 4, 2, 1, 6)),
        (torch.tensor([[0, 0, 1, 1, 1, 1], [0, 0, 1, 1, 0, 0]]), 0, (6, 4, 2, 0, 6)),
        (torch.tensor([[0, 0, 1, 1, 1, 1], [0, 0, 1, 1, 0, 0]]), 4, (6, 4, 2, 1, 6)),
        (torch.tensor([[0, 0, 0, 1, 1, 1], [0, 0, 1, 1, 0, 0]]), 4, (5, 3, 2, 0, 5)),
    ]
    for mask, keep_tail, expected in cases:
        mask_bool, seqlens, n_real, max_s, min_s, safe_pad, n_kept = backend_setup.resolve_unpad_stats(mask, keep_tail)
        assert mask_bool.dtype == torch.bool and seqlens.dtype == torch.int32
        assert (n_real, max_s, min_s, safe_pad, n_kept) == expected


def test_deferred_head_linear_live_bridge_and_invalidation_cpu():
    """Wave 22D _DeferredHeadLinear matches F.linear on fallback, live-compacted backward, and n_live==0 (returning
    exact zeros for d_w so FSDP2 post-accumulate-grad hooks fire), and invalidates live_bridge on detach/materialize."""
    torch.manual_seed(19)
    n_rows, hidden, vocab = 6, 8, 13
    h_base = torch.randn(n_rows, hidden)
    w_base = torch.randn(vocab, hidden)
    go_full = torch.randn(n_rows, vocab)
    live_idx = torch.tensor([1, 4], dtype=torch.long)
    go_sparse = torch.zeros_like(go_full)
    go_sparse[live_idx] = go_full[live_idx]

    # 1. Fallback path (live_bridge.grad_ready == False) matches F.linear bit-for-bit.
    h_ref = h_base.clone().requires_grad_(True)
    w_ref = w_base.clone().requires_grad_(True)
    y_ref = F.linear(h_ref, w_ref)
    y_ref.backward(go_sparse)

    h_fb = h_base.clone().requires_grad_(True)
    w_fb = w_base.clone().requires_grad_(True)
    y_fb, br_fb = slsm.deferred_head_linear(h_fb, w_fb)
    assert torch.equal(y_fb, y_ref)
    y_fb.backward(go_sparse)
    torch.testing.assert_close(h_fb.grad, h_ref.grad)
    torch.testing.assert_close(w_fb.grad, w_ref.grad)

    # 2. Live-compacted path (grad_ready == True) skips dead rows and matches F.linear exactly.
    h_lv = h_base.clone().requires_grad_(True)
    w_lv = w_base.clone().requires_grad_(True)
    y_lv, br_lv = slsm.deferred_head_linear(h_lv, w_lv)
    br_lv.live_idx = live_idx
    br_lv.grad_live = go_sparse[live_idx].clone()
    br_lv.grad_ready = True
    # Pass garbage dummy grad_output to prove backward reads bridge.grad_live instead.
    y_lv.backward(torch.full_like(y_lv, 999.0))
    assert not br_lv.grad_ready and br_lv.grad_live is None and br_lv.live_idx is None
    torch.testing.assert_close(h_lv.grad, h_ref.grad)
    torch.testing.assert_close(w_lv.grad, w_ref.grad)

    # 3. n_live == 0 must return exact zero tensors (NOT None) for both d_h and d_w.
    h_z = h_base.clone().requires_grad_(True)
    w_z = w_base.clone().requires_grad_(True)
    y_z, br_z = slsm.deferred_head_linear(h_z, w_z)
    br_z.live_idx = torch.empty((0,), dtype=torch.long)
    br_z.grad_live = None
    br_z.grad_ready = True
    y_z.backward(torch.full_like(y_z, 999.0))
    assert h_z.grad is not None and torch.equal(h_z.grad, torch.zeros_like(h_z))
    assert w_z.grad is not None and torch.equal(w_z.grad, torch.zeros_like(w_z))

    # 4. _CompactLogits detach() and _materialize() must disable live_bridge.
    h3 = torch.randn(2, 3, hidden, requires_grad=True)
    w3 = w_base.clone().requires_grad_(True)
    y3, br3 = slsm.deferred_head_linear(h3, w3)
    wrap3 = slsm.build_deferred_softcap_logits(
        y3, logit_scale=0.2, softcap=20.0, transform_fn=lambda x: x, live_bridge=br3
    )
    assert wrap3._live_bridge is br3 and br3.active
    _ = wrap3.detach()
    assert not br3.active

    y4, br4 = slsm.deferred_head_linear(h3, w3)
    wrap4 = slsm.build_deferred_softcap_logits(
        y4, logit_scale=0.2, softcap=20.0, transform_fn=lambda x: x, live_bridge=br4
    )
    assert br4.active
    _ = wrap4._materialize()
    assert not br4.active


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
