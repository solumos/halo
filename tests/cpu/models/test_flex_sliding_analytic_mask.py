"""Analytic O(S) sliding-window block masks, batched shared-mask FlexAttention and short-seq FlashAttention
dispatch in ``sdpa_flex_sliding``."""

import functools
import types
from unittest.mock import patch

import pytest
import torch
from torch.nn.attention.flex_attention import BlockMask, flex_attention

from halo.models.attention import sdpa_flex_sliding
from tests.common.attention_stubs import causal_attention
from tests.common.fake_cuda import CudaLike
from tests.common.numerics import fro_rel_err


def _sliding_fn(window: int):
    def mask_fn(b, h, q_idx, kv_idx):
        return (kv_idx <= q_idx) & ((q_idx - kv_idx) < window)

    return mask_fn


def _and_masks(*fns):
    def combined(b, h, q_idx, kv_idx):
        out = fns[0](b, h, q_idx, kv_idx)
        for fn in fns[1:]:
            out = out & fn(b, h, q_idx, kv_idx)
        return out

    return combined


def _fake_hf_padding_mask_fn(padding_mask: torch.Tensor):
    def inner_mask(b, h, q_idx, kv_idx):
        return padding_mask[b, kv_idx]

    inner_mask.__module__ = "transformers.masking_utils"
    inner_mask.__qualname__ = "padding_mask_function.<locals>.inner_mask"
    return inner_mask


def test_closure_inspection_distinguishes_pure_unpadded_and_constrained_masks():
    dev = torch.device("cpu")
    pure = _sliding_fn(128)
    assert sdpa_flex_sliding._is_pure_or_unpadded_mask_fn(pure, 2, 256, dev) == (True, False)

    wrapped = functools.wraps(pure)(lambda *a: pure(*a))
    assert sdpa_flex_sliding._is_pure_or_unpadded_mask_fn(wrapped, 2, 256, dev) == (True, False)

    all_true = torch.ones(2, 256, dtype=torch.bool)
    unpadded = _and_masks(pure, _fake_hf_padding_mask_fn(all_true))
    assert sdpa_flex_sliding._is_pure_or_unpadded_mask_fn(unpadded, 2, 256, dev) == (True, True)

    has_pad = all_true.clone()
    has_pad[1, -1] = False
    padded = _and_masks(pure, _fake_hf_padding_mask_fn(has_pad))
    assert sdpa_flex_sliding._is_pure_or_unpadded_mask_fn(padded, 2, 256, dev) == (False, True)

    doc_ids = torch.zeros(2, 256, dtype=torch.int64)

    def packed_fn(b, h, q_idx, kv_idx):
        return (kv_idx <= q_idx) & (doc_ids[b, q_idx] == doc_ids[b, kv_idx])

    assert sdpa_flex_sliding._is_pure_or_unpadded_mask_fn(packed_fn, 2, 256, dev) == (False, True)

    class _StatefulMask:
        def __init__(self, t):
            self.t = t

        def __call__(self, b, h, q_idx, kv_idx):
            return (kv_idx <= q_idx) & self.t[b, kv_idx]

    stateful = _StatefulMask(all_true)
    assert sdpa_flex_sliding._is_pure_or_unpadded_mask_fn(stateful, 2, 256, dev) == (False, True)
    assert sdpa_flex_sliding._is_pure_or_unpadded_mask_fn(stateful.__call__, 2, 256, dev) == (False, True)


def test_exact_sliding_causal_probe_accepts_only_matching_window():
    dev = torch.device("cpu")
    probe = sdpa_flex_sliding._is_exact_sliding_causal_fn
    assert probe(_sliding_fn(64), 64, 64, dev)
    assert probe(_sliding_fn(64), 32, 64, dev)
    assert probe(_sliding_fn(64), 200, 64, dev)
    assert probe(_sliding_fn(1), 16, 1, dev)

    assert not probe(lambda b, h, q, kv: kv <= q, 200, 64, dev)  # full causal misses window
    assert not probe(_sliding_fn(63), 200, 64, dev)  # window too narrow
    assert not probe(_sliding_fn(65), 200, 64, dev)  # window too wide
    # Chunked causal at seq == 2 * window must be rejected despite matching window boundaries at 0 and seq - 1.
    assert not probe(lambda b, h, q, kv: (kv <= q) & ((q // 64) == (kv // 64)), 128, 64, dev)
    assert not probe(lambda b, h, q, kv: torch.ones_like(q, dtype=torch.bool), 64, 64, dev)  # bidirectional
    assert not probe(lambda b, h, q, kv: torch.zeros_like(q, dtype=torch.bool), 64, 64, dev)  # all-false
    assert not probe(lambda b, h, q, kv: kv >= q, 64, 64, dev)  # anti-causal


@pytest.mark.parametrize(("seq", "window"), [(200, 32), (256, 128), (385, 64)])
def test_cached_sliding_block_mask_matches_dense_interval_mask_and_caches(seq, window):
    sdpa_flex_sliding._sliding_block_mask_cache.clear()
    pos = torch.arange(seq)
    dense = (pos[None] <= pos[:, None]) & (pos[:, None] - pos[None] < window)
    (expected,) = sdpa_flex_sliding.row_block_masks(dense[None, None])

    with torch.inference_mode():
        got = sdpa_flex_sliding._cached_sliding_block_mask(seq, window, torch.device("cpu"))
    assert sdpa_flex_sliding._cached_sliding_block_mask(seq, window, torch.device("cpu")) is got
    assert not got.kv_num_blocks.is_inference()
    assert torch.equal(got.kv_num_blocks, expected.kv_num_blocks)
    assert torch.equal(got.kv_indices, expected.kv_indices)
    assert torch.equal(got.full_kv_num_blocks, expected.full_kv_num_blocks)
    assert torch.equal(got.full_kv_indices, expected.full_kv_indices)
    materialized = sdpa_flex_sliding._materialize_block_mask(got, 2, seq, seq, torch.device("cpu"))
    assert torch.equal(materialized, dense[None, None].expand(2, 1, seq, seq))


def test_flex_sliding_mask_routes_pure_sliding_and_delegates_everything_else():
    sdpa_flex_sliding._sliding_block_mask_cache.clear()
    sentinel = object()
    cached_sentinel = BlockMask.from_kv_blocks(
        torch.ones(1, 1, 2, dtype=torch.int32),
        torch.zeros(1, 1, 2, 2, dtype=torch.int32),
        torch.zeros(1, 1, 2, dtype=torch.int32),
        torch.zeros(1, 1, 2, 2, dtype=torch.int32),
        BLOCK_SIZE=128,
        seq_lengths=(256, 256),
    )
    cfg = types.SimpleNamespace(sliding_window=64, output_attentions=False, attention_dropout=0.0)
    base_kw = {
        "mask_function": _sliding_fn(64),
        "local_size": 64,
        "allow_is_causal_skip": False,
        "allow_is_bidirectional_skip": False,
        "device": torch.device("cuda", 0),
        "config": cfg,
    }
    with (
        patch.object(sdpa_flex_sliding, "sdpa_mask", lambda **kw: sentinel),
        patch.object(sdpa_flex_sliding, "_cached_sliding_block_mask", lambda s, w, d: cached_sentinel),
    ):
        assert sdpa_flex_sliding.flex_sliding_mask(4, 64, 64, **base_kw) is None
        assert sdpa_flex_sliding.flex_sliding_mask(4, 32, 32, **base_kw) is None
        assert sdpa_flex_sliding.flex_sliding_mask(4, 200, 200, **base_kw) is cached_sentinel
        # Sliding calls with allow_is_causal_skip=True still take the analytic path.
        assert (
            sdpa_flex_sliding.flex_sliding_mask(4, 200, 200, **{**base_kw, "allow_is_causal_skip": True})
            is cached_sentinel
        )
        # Full-attention calls (local_size=None) always delegate to sdpa_mask, even if config.sliding_window is set.
        assert sdpa_flex_sliding.flex_sliding_mask(4, 64, 64, **{**base_kw, "local_size": None}) is sentinel

        # Every non-eligible case delegates to sdpa_mask.
        assert (
            sdpa_flex_sliding.flex_sliding_mask(4, 200, 200, **{**base_kw, "device": torch.device("cpu")}) is sentinel
        )
        assert (
            sdpa_flex_sliding.flex_sliding_mask(4, 200, 200, **{**base_kw, "allow_is_bidirectional_skip": True})
            is sentinel
        )
        assert sdpa_flex_sliding.flex_sliding_mask(4, 200, 256, **base_kw) is sentinel
        assert sdpa_flex_sliding.flex_sliding_mask(4, 200, 200, **{**base_kw, "kv_offset": 1}) is sentinel
        assert sdpa_flex_sliding.flex_sliding_mask(4, 200, 200, **{**base_kw, "q_offset": 1}) is sentinel
        assert sdpa_flex_sliding.flex_sliding_mask(4, 100, 100, **base_kw) is sentinel  # <= _TILE
        padded = torch.ones(4, 200, dtype=torch.long)
        padded[0, -1] = 0
        assert sdpa_flex_sliding.flex_sliding_mask(4, 200, 200, **{**base_kw, "attention_mask": padded}) is sentinel
        assert (
            sdpa_flex_sliding.flex_sliding_mask(4, 200, 200, **{**base_kw, "mask_function": _sliding_fn(32)})
            is sentinel
        )
        cfg_drop = types.SimpleNamespace(sliding_window=64, output_attentions=False, attention_dropout=0.1)
        assert sdpa_flex_sliding.flex_sliding_mask(4, 200, 200, **{**base_kw, "config": cfg_drop}) is sentinel


def test_shared_block_mask_batches_multi_row_calls_and_matches_sdpa():
    sdpa_flex_sliding._sliding_block_mask_cache.clear()
    batch, heads, kv_heads, seq, dim, window = 3, 4, 2, 200, 32, 64
    block_mask = sdpa_flex_sliding._cached_sliding_block_mask(seq, window, torch.device("cpu"))
    gen = torch.Generator().manual_seed(0)
    q = torch.randn(batch, heads, seq, dim, dtype=torch.float64, generator=gen)
    k = torch.randn(batch, kv_heads, seq, dim, dtype=torch.float64, generator=gen)
    v = torch.randn(batch, kv_heads, seq, dim, dtype=torch.float64, generator=gen)
    single_calls, batched_calls = [], []

    def spy_single(*a, **kw):
        single_calls.append(a[0].shape[0])
        return flex_attention(*a, **kw)

    def spy_batched(*a, **kw):
        batched_calls.append(a[0].shape[0])
        return flex_attention(*a, **kw)

    with (
        torch.no_grad(),
        patch.object(sdpa_flex_sliding, "_compiled_flex", spy_single),
        patch.object(sdpa_flex_sliding, "_compiled_flex_batched", spy_batched),
    ):
        out_b3 = sdpa_flex_sliding._block_sparse_attention(q, k, v, block_mask, scaling=0.25)
        out_b1 = sdpa_flex_sliding._block_sparse_attention(q[:1], k[:1], v[:1], block_mask, scaling=0.25)

    assert batched_calls == [3]
    assert single_calls == [1]
    dense = sdpa_flex_sliding._materialize_block_mask(block_mask, batch, seq, seq, torch.device("cpu"))
    ref = torch.nn.functional.scaled_dot_product_attention(
        q, k.repeat_interleave(2, 1), v.repeat_interleave(2, 1), attn_mask=dense, scale=0.25
    ).transpose(1, 2)
    assert fro_rel_err(out_b3, ref) < 1e-12
    assert fro_rel_err(out_b1, ref[:1]) < 1e-12


def test_short_sliding_window_dispatches_to_dense_flash_and_block_mask_fallback_materializes():
    batch, heads, kv_heads, seq, dim, window = 2, 4, 2, 64, 64, 64
    gen = torch.Generator().manual_seed(1)
    q = torch.randn(batch, heads, seq, dim, dtype=torch.bfloat16, generator=gen)
    k = torch.randn(batch, kv_heads, seq, dim, dtype=torch.bfloat16, generator=gen)
    v = torch.randn(batch, kv_heads, seq, dim, dtype=torch.bfloat16, generator=gen)
    module = causal_attention(heads, kv_heads, dim, scaling=1.0, sliding_window=window)

    flash_calls = []

    def fake_flash(qf, kf, vf, *, softmax_scale, causal, deterministic):
        flash_calls.append((tuple(qf.shape), softmax_scale, causal))
        return torch.nn.functional.scaled_dot_product_attention(
            qf.transpose(1, 2).as_subclass(torch.Tensor),
            kf.transpose(1, 2).as_subclass(torch.Tensor).repeat_interleave(2, 1),
            vf.transpose(1, 2).as_subclass(torch.Tensor).repeat_interleave(2, 1),
            is_causal=causal,
            scale=softmax_scale,
        ).transpose(1, 2)

    with patch.object(sdpa_flex_sliding, "_resolve_dense_flash_kernel", lambda allow_fa4=True: ("fa3", fake_flash)):
        out, _ = sdpa_flex_sliding.flex_sliding_attention(
            module,
            q.as_subclass(CudaLike),
            k.as_subclass(CudaLike),
            v.as_subclass(CudaLike),
            None,
            scaling=1.0,
            sliding_window=window,
        )
    assert flash_calls == [((batch, seq, heads, dim), 1.0, True)]
    ref = torch.nn.functional.scaled_dot_product_attention(
        q, k.repeat_interleave(2, 1), v.repeat_interleave(2, 1), is_causal=True, scale=1.0
    ).transpose(1, 2)
    assert torch.equal(out.as_subclass(torch.Tensor), ref)

    # An ineligible call receiving a BlockMask (e.g., dropout > 0) must materialize it before SDPA.
    bm = sdpa_flex_sliding._cached_sliding_block_mask(200, 64, torch.device("cpu"))
    seen_mask = []

    def spy_sdpa(mod, qs, ks, vs, mask, **kw):
        seen_mask.append(mask)
        return qs.transpose(1, 2), None

    q200 = torch.randn(2, heads, 200, dim)
    k200 = torch.randn(2, kv_heads, 200, dim)
    with patch.dict(sdpa_flex_sliding.ALL_ATTENTION_FUNCTIONS._global_mapping, {"sdpa": spy_sdpa}):
        sdpa_flex_sliding.flex_sliding_attention(module, q200, k200, k200, bm, dropout=0.1, sliding_window=64)
    assert len(seen_mask) == 1
    assert isinstance(seen_mask[0], torch.Tensor)
    assert seen_mask[0].dtype == torch.bool
    assert seen_mask[0].shape == (2, 1, 200, 200)


def test_windowed_sliding_flash_routes_hopper_and_skips_blackwell_hd256():
    """Analytic sliding BlockMasks past the window route to windowed FlashAttention on Hopper/Ampere and
    Blackwell head_dim<=128, while leaving Blackwell head_dim=256 to batched FlexAttention."""
    sdpa_flex_sliding._sliding_block_mask_cache.clear()
    batch, heads, kv_heads, seq, window = 2, 4, 2, 200, 64
    bm = sdpa_flex_sliding._cached_sliding_block_mask(seq, window, torch.device("cpu"))
    q256 = torch.randn(batch, heads, seq, 256, dtype=torch.bfloat16).as_subclass(CudaLike)
    k256 = torch.randn(batch, kv_heads, seq, 256, dtype=torch.bfloat16).as_subclass(CudaLike)
    q128 = torch.randn(batch, heads, seq, 128, dtype=torch.bfloat16).as_subclass(CudaLike)
    k128 = torch.randn(batch, kv_heads, seq, 128, dtype=torch.bfloat16).as_subclass(CudaLike)
    module256 = causal_attention(heads, kv_heads, 256, scaling=1.0, sliding_window=window)

    flash_calls = []

    def fake_flash(qf, kf, vf, *, softmax_scale, causal, deterministic, window_size=None):
        flash_calls.append((qf.shape[-1], window_size))
        return qf

    with patch.object(sdpa_flex_sliding, "_resolve_dense_flash_kernel", lambda allow_fa4=True: ("fa3", fake_flash)):
        with patch.object(sdpa_flex_sliding, "is_blackwell_gpu", lambda: False):
            sdpa_flex_sliding.flex_sliding_attention(
                module256, q256, k256, k256, bm, scaling=1.0, sliding_window=window
            )
            assert flash_calls == [(256, (window - 1, 0))]

        # Blackwell head_dim=256 skips windowed flash (FA4 asserts on window_size at head_dim=256);
        # head_dim=128 still qualifies.
        with patch.object(sdpa_flex_sliding, "is_blackwell_gpu", lambda: True):
            assert sdpa_flex_sliding._sliding_flash_kernel(q256, k256, k256, window, True, windowed=True) is None
            assert sdpa_flex_sliding._sliding_flash_kernel(q128, k128, k128, window, True, windowed=True) is fake_flash

    # A non-analytic BlockMask (e.g., packed/custom) is never sent to windowed flash.
    custom_bm = sdpa_flex_sliding.interval_block_mask(
        torch.zeros(seq, dtype=torch.int32), torch.arange(seq, dtype=torch.int32), seq
    )
    assert custom_bm not in sdpa_flex_sliding._analytic_sliding_windows


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
