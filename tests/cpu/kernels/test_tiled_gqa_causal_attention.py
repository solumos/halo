#!/usr/bin/env python
"""Query-tiled GQA causal attention parity against an fp64 reference on CPU across tile budgets, GQA groups, batched
inputs, packed multi-document masks and partial input-gradient requirements."""

from __future__ import annotations

import pytest
import torch

from halo.kernels import tiled_gqa_causal_attention as tiled_attn


def _reference_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float, doc_ids: torch.Tensor | None
) -> torch.Tensor:
    batch, heads, seq, _ = q.shape
    group = heads // k.shape[1]
    k_rep = k.repeat_interleave(group, dim=1)
    v_rep = v.repeat_interleave(group, dim=1)
    scores = (q @ k_rep.transpose(-1, -2)) * scale
    pos = torch.arange(seq, device=q.device)
    allowed = pos[None, :] <= pos[:, None]
    if doc_ids is None:
        mask = allowed[None, None, :, :]
    else:
        mask = (doc_ids[:, :, None] == doc_ids[:, None, :]) & allowed[None, :, :]
        mask = mask[:, None, :, :]
    probs = torch.softmax(scores.masked_fill(~mask, float("-inf")), dim=-1)
    return (probs @ v_rep).transpose(1, 2)


@pytest.mark.parametrize("packed", [False, True], ids=["causal", "packed"])
@pytest.mark.parametrize("batch,seq", [(1, 150), (3, 73)], ids=["b1_s150", "b3_s73"])
@pytest.mark.parametrize("budget", [1 << 14, 1 << 26], ids=["multi_tile", "single_tile"])
def test_tiled_gqa_causal_attention_matches_fp64_reference(monkeypatch, packed, batch, seq, budget):
    monkeypatch.setattr(tiled_attn, "TILE_SCORE_ELEMENTS", budget)
    monkeypatch.setattr(tiled_attn, "_MIN_TILE_Q", 16)
    monkeypatch.setattr(tiled_attn, "_MAX_TILE_Q", 64)

    torch.manual_seed(0)
    heads, kv_heads, dim, scale = 8, 2, 32, 1.0
    q = torch.randn(batch, heads, seq, dim, dtype=torch.float64, requires_grad=True)
    k = torch.randn(batch, kv_heads, seq, dim, dtype=torch.float64, requires_grad=True)
    v = torch.randn(batch, kv_heads, seq, dim, dtype=torch.float64, requires_grad=True)
    grad = torch.randn(batch, seq, heads, dim, dtype=torch.float64)

    if packed:
        doc_ids = torch.zeros(batch, seq, dtype=torch.int32)
        for row in range(batch):
            cut1 = seq // 3 + row
            cut2 = (2 * seq) // 3
            doc_ids[row, cut1:cut2] = 1
            doc_ids[row, cut2:] = 2
    else:
        doc_ids = None

    q_ref, k_ref, v_ref = (t.detach().clone().requires_grad_(True) for t in (q, k, v))
    expected = _reference_attention(q_ref, k_ref, v_ref, scale, doc_ids)
    expected.backward(grad)

    out = tiled_attn.tiled_gqa_causal_attention(q, k, v, scale, doc_ids=doc_ids)
    out.backward(grad)

    torch.testing.assert_close(out, expected, rtol=1e-11, atol=1e-11)
    torch.testing.assert_close(q.grad, q_ref.grad, rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(k.grad, k_ref.grad, rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(v.grad, v_ref.grad, rtol=1e-10, atol=1e-10)

    # 5D pre-transposed [B, H_kv, S, group, D] query input must match 4D output and gradients identically.
    q_gh = (
        q.detach().view(batch, kv_heads, heads // kv_heads, seq, dim).transpose(2, 3).contiguous().requires_grad_(True)
    )
    k_gh = k.detach().clone().requires_grad_(True)
    v_gh = v.detach().clone().requires_grad_(True)
    out_gh = tiled_attn.tiled_gqa_causal_attention(q_gh, k_gh, v_gh, scale, doc_ids=doc_ids)
    out_gh.backward(grad)
    torch.testing.assert_close(out_gh, expected, rtol=1e-11, atol=1e-11)
    torch.testing.assert_close(
        q_gh.grad.transpose(2, 3).reshape(batch, heads, seq, dim), q_ref.grad, rtol=1e-10, atol=1e-10
    )
    torch.testing.assert_close(k_gh.grad, k_ref.grad, rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(v_gh.grad, v_ref.grad, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("trainable", [(True, False, False), (False, True, False), (False, False, True)])
def test_tiled_gqa_causal_attention_respects_partial_grad_flags(monkeypatch, trainable):
    monkeypatch.setattr(tiled_attn, "TILE_SCORE_ELEMENTS", 1 << 13)
    monkeypatch.setattr(tiled_attn, "_MIN_TILE_Q", 16)
    monkeypatch.setattr(tiled_attn, "_MAX_TILE_Q", 32)

    torch.manual_seed(3)
    q = torch.randn(2, 4, 48, 16, dtype=torch.float64, requires_grad=trainable[0])
    k = torch.randn(2, 1, 48, 16, dtype=torch.float64, requires_grad=trainable[1])
    v = torch.randn(2, 1, 48, 16, dtype=torch.float64, requires_grad=trainable[2])
    grad = torch.randn(2, 48, 4, 16, dtype=torch.float64)

    q_ref = q.detach().clone().requires_grad_(trainable[0])
    k_ref = k.detach().clone().requires_grad_(trainable[1])
    v_ref = v.detach().clone().requires_grad_(trainable[2])

    expected = _reference_attention(q_ref, k_ref, v_ref, 0.25, None)
    expected.backward(grad)
    out = tiled_attn.tiled_gqa_causal_attention(q, k, v, 0.25)
    out.backward(grad)

    torch.testing.assert_close(out, expected, rtol=1e-11, atol=1e-11)
    for got, want, req in (
        (q.grad, q_ref.grad, trainable[0]),
        (k.grad, k_ref.grad, trainable[1]),
        (v.grad, v_ref.grad, trainable[2]),
    ):
        if req:
            torch.testing.assert_close(got, want, rtol=1e-10, atol=1e-10)
        else:
            assert got is None


def test_plan_query_tiles_covers_sequence_and_bounds_score_elements():
    for batch, heads, seq in ((1, 16, 1024), (48, 16, 1024), (12, 16, 4096), (1, 16, 16384), (1, 16, 32768)):
        tiles = tiled_attn._plan_query_tiles(batch, heads, seq)
        covered: set[tuple[int, int]] = set()
        for tile in tiles:
            assert 0 <= tile.b_start < tile.b_end <= batch
            assert 0 <= tile.q_start < tile.q_end <= seq
            score_elems = (tile.b_end - tile.b_start) * heads * (tile.q_end - tile.q_start) * tile.q_end
            assert score_elems <= tiled_attn.TILE_SCORE_ELEMENTS
            for b in range(tile.b_start, tile.b_end):
                covered.add((b, tile.q_start))
        assert len({b for b, _ in covered}) == batch


def test_resolve_tile_budget_and_should_save_probs_gates(monkeypatch):
    cuda_dev = torch.device("cuda", 0)
    cpu_dev = torch.device("cpu")

    # CPU always stays on default TILE_SCORE_ELEMENTS and never saves probs.
    assert tiled_attn._resolve_tile_budget(cpu_dev, 32768) == tiled_attn.TILE_SCORE_ELEMENTS
    assert not tiled_attn._should_save_probs(cpu_dev, torch.bfloat16, 128_000_000, records_grad=True, has_docs=False)

    # >=200 GiB GPUs (e.g. B300) promote seq > 8192 to 256M tile tier when headroom holds; H200 / seq <= 8192 do not.
    monkeypatch.setattr(tiled_attn, "_device_total_memory", lambda _dev: 268 * 1024**3)
    monkeypatch.setattr(tiled_attn, "_has_cuda_headroom", lambda _dev, _need: True)
    assert tiled_attn._resolve_tile_budget(cuda_dev, 16384) == tiled_attn._LARGE_VRAM_TILE_SCORE_ELEMENTS
    assert tiled_attn._resolve_tile_budget(cuda_dev, 8192) == tiled_attn.TILE_SCORE_ELEMENTS

    # Explicit monkeypatch of TILE_SCORE_ELEMENTS must be respected even on >=200 GiB GPUs.
    monkeypatch.setattr(tiled_attn, "TILE_SCORE_ELEMENTS", 1 << 20)
    assert tiled_attn._resolve_tile_budget(cuda_dev, 16384) == (1 << 20)
    monkeypatch.setattr(tiled_attn, "TILE_SCORE_ELEMENTS", tiled_attn._DEFAULT_TILE_SCORE_ELEMENTS)

    monkeypatch.setattr(tiled_attn, "_device_total_memory", lambda _dev: 141 * 1024**3)
    assert tiled_attn._resolve_tile_budget(cuda_dev, 16384) == tiled_attn.TILE_SCORE_ELEMENTS

    # Saved-probs gating: threshold, max bytes, headroom, docs, grad, dtype (bf16 only; fp16 underflows at 16k-32k).
    assert tiled_attn._should_save_probs(cuda_dev, torch.bfloat16, 80_000_000, records_grad=True, has_docs=False)
    with torch.autograd.graph.saved_tensors_hooks(lambda x: x, lambda x: x):
        assert not tiled_attn._should_save_probs(
            cuda_dev, torch.bfloat16, 80_000_000, records_grad=True, has_docs=False
        )
    assert tiled_attn._should_save_probs(cuda_dev, torch.bfloat16, 80_000_000, records_grad=True, has_docs=False)
    assert not tiled_attn._should_save_probs(cuda_dev, torch.float16, 80_000_000, records_grad=True, has_docs=False)
    assert not tiled_attn._should_save_probs(
        cuda_dev, torch.bfloat16, tiled_attn._SAVE_PROBS_MIN_ELEMS - 1, records_grad=True, has_docs=False
    )
    assert tiled_attn._should_save_probs(
        cuda_dev, torch.bfloat16, tiled_attn._SAVE_PROBS_MIN_ELEMS, records_grad=True, has_docs=False
    )
    assert not tiled_attn._should_save_probs(cuda_dev, torch.bfloat16, 80_000_000, records_grad=False, has_docs=False)
    assert not tiled_attn._should_save_probs(cuda_dev, torch.bfloat16, 80_000_000, records_grad=True, has_docs=True)
    assert not tiled_attn._should_save_probs(cuda_dev, torch.float32, 80_000_000, records_grad=True, has_docs=False)
    too_many = (tiled_attn._SAVE_PROBS_MAX_BYTES // 2) + 1
    assert not tiled_attn._should_save_probs(cuda_dev, torch.bfloat16, too_many, records_grad=True, has_docs=False)
    monkeypatch.setattr(tiled_attn, "_has_cuda_headroom", lambda _dev, _need: False)
    assert not tiled_attn._should_save_probs(cuda_dev, torch.bfloat16, 80_000_000, records_grad=True, has_docs=False)


def test_tiled_gqa_multi_batch_reverse_tile_parity(monkeypatch):
    """Multi-batch reverse-tile backward overwrites d_k/d_v cleanly without zero-init across every batch chunk."""
    monkeypatch.setattr(tiled_attn, "TILE_SCORE_ELEMENTS", 256)
    torch.manual_seed(77)
    batch, h_q, h_kv, seq, d = 4, 4, 2, 24, 16
    q = torch.randn(batch, h_q, seq, d, dtype=torch.float32, requires_grad=True)
    k = torch.randn(batch, h_kv, seq, d, dtype=torch.float32, requires_grad=True)
    v = torch.randn(batch, h_kv, seq, d, dtype=torch.float32, requires_grad=True)
    q_ref = q.detach().clone().requires_grad_(True)
    k_ref = k.detach().clone().requires_grad_(True)
    v_ref = v.detach().clone().requires_grad_(True)

    out = tiled_attn.tiled_gqa_causal_attention(q, k, v, scaling=d**-0.5)
    k_rep = k_ref.repeat_interleave(h_q // h_kv, dim=1)
    v_rep = v_ref.repeat_interleave(h_q // h_kv, dim=1)
    out_ref = torch.nn.functional.scaled_dot_product_attention(
        q_ref, k_rep, v_rep, is_causal=True, scale=d**-0.5
    ).transpose(1, 2)

    go = torch.randn_like(out)
    out.backward(go)
    out_ref.backward(go)
    torch.testing.assert_close(out, out_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(q.grad, q_ref.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(k.grad, k_ref.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(v.grad, v_ref.grad, rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
