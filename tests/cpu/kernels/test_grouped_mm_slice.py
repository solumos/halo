"""CPU unit tests for S6-A ``_SliceGroupedMMFunction`` and ``HALO_EP_SLICE_MM`` gating."""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

import pytest
import torch

from halo.env import env_pinned
from halo.kernels.expert_gemm import expert_gemm
from halo.kernels.grouped_mm import (
    _ASYNC_DW_MIN_ROWS,
    _HYBRID_SLICE_MM_MAX_ROWS,
    _HYBRID_SLICE_MM_MIN_EXPERTS,
    _SLICE_MM_MAX_EXPERTS,
    _SLICE_MM_MIN_ROWS,
    _SLICE_MM_MIN_ROWS_PER_EXPERT,
    _SLICE_MM_WIDE_EXPERT_MIN_DIM,
    _can_use_slice_mm,
    _ReplaySliceGroupedMMFunction,
    _resolve_async_grouped_mm_dw_target,
    _slice_grouped_mm_forward,
    _SliceGroupedMMFunction,
    _uses_hybrid_slice_mm,
    grouped_mm,
    grouped_mm_output_replay,
)
from halo.kernels.lowp.spec import LowpSpec


def _eager_slice_ref(mat_a: torch.Tensor, mat_b: torch.Tensor, counts: tuple[int, ...]) -> torch.Tensor:
    parts = []
    start = 0
    for idx, count in enumerate(counts):
        if count > 0:
            parts.append(mat_a[start : start + count] @ mat_b[idx])
            start += count
    if not parts:
        return torch.empty((0, mat_b.shape[-1]), dtype=mat_a.dtype, device=mat_a.device)
    return torch.cat(parts, dim=0)


class TestSliceGroupedMM(unittest.TestCase):
    def test_empty_experts_and_full_backward_parity(self) -> None:
        torch.manual_seed(0)
        counts = (0, 7, 0, 11, 0, 5)
        total, k, n = sum(counts), 32, 24
        a = torch.randn((total, k), dtype=torch.float32, requires_grad=True)
        b = torch.randn((len(counts), k, n), dtype=torch.float32, requires_grad=True)
        a_ref = a.detach().clone().requires_grad_(True)
        b_ref = b.detach().clone().requires_grad_(True)

        out = _SliceGroupedMMFunction.apply(a, b, counts)
        ref = _eager_slice_ref(a_ref, b_ref, counts)
        torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)

        grad_out = torch.randn_like(out)
        out.backward(grad_out)
        ref.backward(grad_out)
        torch.testing.assert_close(a.grad, a_ref.grad, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(b.grad, b_ref.grad, rtol=1e-5, atol=1e-5)
        # Empty experts must receive exact zeros (no uninitialized memory).
        for empty_idx in (0, 2, 4):
            self.assertTrue(torch.equal(b.grad[empty_idx], torch.zeros((k, n))))

    def test_all_empty_receive_m_zero(self) -> None:
        counts = (0, 0, 0, 0)
        a = torch.empty((0, 16), dtype=torch.float32, requires_grad=True)
        b = torch.randn((4, 16, 12), dtype=torch.float32, requires_grad=True)
        out = _SliceGroupedMMFunction.apply(a, b, counts)
        self.assertEqual(tuple(out.shape), (0, 12))
        out.backward(torch.empty((0, 12), dtype=torch.float32))
        self.assertEqual(tuple(a.grad.shape), (0, 16))
        self.assertTrue(torch.equal(b.grad, torch.zeros_like(b)))

    def test_broadcast_zero_stride_grad_output(self) -> None:
        torch.manual_seed(1)
        counts = (4, 0, 6)
        a = torch.randn((10, 16), dtype=torch.float32, requires_grad=True)
        b = torch.randn((3, 16, 8), dtype=torch.float32, requires_grad=True)
        a_ref = a.detach().clone().requires_grad_(True)
        b_ref = b.detach().clone().requires_grad_(True)

        out = _SliceGroupedMMFunction.apply(a, b, counts)
        ref = _eager_slice_ref(a_ref, b_ref, counts)
        grad_bcast = torch.tensor([[2.5]], dtype=torch.float32).expand_as(out)
        self.assertIn(0, grad_bcast.stride())
        out.backward(grad_bcast)
        ref.backward(grad_bcast.contiguous())
        torch.testing.assert_close(a.grad, a_ref.grad, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(b.grad, b_ref.grad, rtol=1e-5, atol=1e-5)

    def test_mixed_requires_grad_and_nograd_r2_parity(self) -> None:
        torch.manual_seed(2)
        counts = (5, 3)
        a = torch.randn((8, 16), dtype=torch.float32)
        b = torch.randn((2, 16, 12), dtype=torch.float32)

        with torch.no_grad():
            out_nograd = _slice_grouped_mm_forward(a, b, counts)
        out_grad = _SliceGroupedMMFunction.apply(a.clone().requires_grad_(True), b, counts)
        self.assertTrue(torch.equal(out_nograd, out_grad.detach()))

        # Only mat_a requires grad
        a_only = a.clone().requires_grad_(True)
        b_frozen = b.clone().requires_grad_(False)
        out_a = _SliceGroupedMMFunction.apply(a_only, b_frozen, counts)
        out_a.sum().backward()
        self.assertIsNotNone(a_only.grad)
        self.assertIsNone(b_frozen.grad)

        # Only mat_b requires grad
        a_frozen = a.clone().requires_grad_(False)
        b_only = b.clone().requires_grad_(True)
        out_b = _SliceGroupedMMFunction.apply(a_frozen, b_only, counts)
        out_b.sum().backward()
        self.assertIsNone(a_frozen.grad)
        self.assertIsNotNone(b_only.grad)

    def test_slice_mm_gating_and_lowp_bypass(self) -> None:
        # Mock CUDA tensor shape check without requiring a GPU.
        class _FakeCudaTensor:
            def __init__(self, shape: tuple[int, ...], dtype: torch.dtype = torch.bfloat16):
                self.shape = shape
                self.ndim = len(shape)
                self.dtype = dtype
                self.is_cuda = True

        rows_e8 = max(_SLICE_MM_MIN_ROWS, _SLICE_MM_MIN_ROWS_PER_EXPERT * _SLICE_MM_MAX_EXPERTS)
        wide = _SLICE_MM_WIDE_EXPERT_MIN_DIM
        mat_a = _FakeCudaTensor((rows_e8, wide))
        mat_b = _FakeCudaTensor((_SLICE_MM_MAX_EXPERTS, wide, wide))
        counts = (rows_e8 // _SLICE_MM_MAX_EXPERTS,) * _SLICE_MM_MAX_EXPERTS

        # Default-ON unless HALO_EP_SLICE_MM=0.
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("HALO_EP_SLICE_MM", None)
            self.assertTrue(_can_use_slice_mm(mat_a, mat_b, counts))
        with env_pinned("HALO_EP_SLICE_MM", "0"):
            self.assertFalse(_can_use_slice_mm(mat_a, mat_b, counts))
        with env_pinned("HALO_EP_SLICE_MM", "1"):
            self.assertTrue(_can_use_slice_mm(mat_a, mat_b, counts))
            # E=4 wide experts (EP8 on gpt-oss-20b, N>=1024) engage at 4,096 sorted rows; narrow E=4 needs 16,384;
            # E=8 (EP4) needs 24,576; E=16/32 wide experts (min(K,N)>=1536) engage hybrid slice-MM at 2,048 rows/expert.
            self.assertTrue(
                _can_use_slice_mm(_FakeCudaTensor((4096, 2880)), _FakeCudaTensor((4, 2880, 2880)), (1024,) * 4)
            )
            self.assertFalse(
                _can_use_slice_mm(_FakeCudaTensor((2048, 2880)), _FakeCudaTensor((4, 2880, 2880)), (512,) * 4)
            )
            self.assertFalse(_can_use_slice_mm(_FakeCudaTensor((4096, 16)), _FakeCudaTensor((4, 16, 16)), (1024,) * 4))
            self.assertFalse(
                _can_use_slice_mm(_FakeCudaTensor((16384, 16)), _FakeCudaTensor((4, 16, 16)), (4096,) * 4)
            )
            self.assertTrue(_can_use_slice_mm(_FakeCudaTensor((24576, 16)), _FakeCudaTensor((4, 16, 16)), (6144,) * 4))
            self.assertFalse(
                _can_use_slice_mm(_FakeCudaTensor((16384, 2880)), _FakeCudaTensor((8, 2880, 2880)), (2048,) * 8)
            )
            self.assertFalse(
                _can_use_slice_mm(_FakeCudaTensor((49152, 2688)), _FakeCudaTensor((32, 2688, 1856)), (1536,) * 32)
            )
            self.assertFalse(
                _can_use_slice_mm(_FakeCudaTensor((98304, 2688)), _FakeCudaTensor((32, 2688, 1856)), (3072,) * 32)
            )
            self.assertTrue(
                _can_use_slice_mm(_FakeCudaTensor((196608, 2688)), _FakeCudaTensor((32, 2688, 1856)), (6144,) * 32)
            )
            # Narrow E=16 experts (e.g. Gemma 4 H=2816, M=704 gate_up=(2816, 1408) / down=(704, 2816)) stay on
            # F.grouped_mm, while wide E=16 and E=32 experts (e.g. Nemotron-H H=4096, M=1856) use slice_mm.
            rows_e16 = max(_SLICE_MM_MIN_ROWS, _SLICE_MM_MIN_ROWS_PER_EXPERT * 16)
            counts_e16 = (rows_e16 // 16,) * 16
            self.assertFalse(
                _can_use_slice_mm(_FakeCudaTensor((rows_e16, 2816)), _FakeCudaTensor((16, 2816, 1408)), counts_e16)
            )
            self.assertFalse(
                _can_use_slice_mm(_FakeCudaTensor((rows_e16, 704)), _FakeCudaTensor((16, 704, 2816)), counts_e16)
            )
            self.assertTrue(
                _can_use_slice_mm(_FakeCudaTensor((rows_e16, 4096)), _FakeCudaTensor((16, 4096, 3712)), counts_e16)
            )
            self.assertTrue(
                _can_use_slice_mm(_FakeCudaTensor((rows_e16, 1856)), _FakeCudaTensor((16, 1856, 4096)), counts_e16)
            )
            self.assertTrue(
                _can_use_slice_mm(_FakeCudaTensor((rows_e8, 2688)), _FakeCudaTensor((32, 2688, 1856)), counts)
            )
            self.assertFalse(
                _can_use_slice_mm(_FakeCudaTensor((rows_e8, 704)), _FakeCudaTensor((32, 704, 2816)), counts)
            )
            # Exact boundary checks: E=8 allows narrow dims; E=9 enforces min(K, N) >= _SLICE_MM_WIDE_EXPERT_MIN_DIM.
            e_below = _HYBRID_SLICE_MM_MIN_EXPERTS - 1
            rows_below = max(_SLICE_MM_MIN_ROWS, _SLICE_MM_MIN_ROWS_PER_EXPERT * e_below)
            self.assertTrue(
                _can_use_slice_mm(
                    _FakeCudaTensor((rows_below, wide - 1)),
                    _FakeCudaTensor((e_below, wide - 1, wide - 1)),
                    (rows_below // e_below,) * e_below,
                )
            )
            e_at = _HYBRID_SLICE_MM_MIN_EXPERTS
            rows_at = max(_SLICE_MM_MIN_ROWS, _SLICE_MM_MIN_ROWS_PER_EXPERT * e_at)
            counts_at = (rows_at // e_at,) * e_at
            self.assertFalse(
                _can_use_slice_mm(
                    _FakeCudaTensor((rows_at, wide - 1)),
                    _FakeCudaTensor((e_at, wide - 1, wide)),
                    counts_at,
                )
            )
            self.assertFalse(
                _can_use_slice_mm(
                    _FakeCudaTensor((rows_at, wide)),
                    _FakeCudaTensor((e_at, wide, wide - 1)),
                    counts_at,
                )
            )
            self.assertTrue(
                _can_use_slice_mm(
                    _FakeCudaTensor((rows_at, wide)),
                    _FakeCudaTensor((e_at, wide, wide)),
                    counts_at,
                )
            )
            # Too few rows
            self.assertFalse(_can_use_slice_mm(_FakeCudaTensor((1024, wide)), mat_b, (64,) * _SLICE_MM_MAX_EXPERTS))
            # Too many local experts
            self.assertFalse(
                _can_use_slice_mm(
                    _FakeCudaTensor((rows_e8, wide)),
                    _FakeCudaTensor((_SLICE_MM_MAX_EXPERTS + 1, wide, wide)),
                    counts + (0,),
                )
            )
            # Sum mismatch
            self.assertFalse(_can_use_slice_mm(mat_a, mat_b, (1,) * _SLICE_MM_MAX_EXPERTS))
            # EP1 has no host receive counts
            self.assertFalse(_can_use_slice_mm(mat_a, mat_b, None))

        # expert_gemm must NOT forward recv_counts to fake-quant / lowp paths.
        a = torch.randn((4, 16), dtype=torch.bfloat16)
        b = torch.randn((2, 16, 16), dtype=torch.bfloat16)
        offs = torch.tensor([2, 4], dtype=torch.int32)
        with patch("halo.kernels.expert_gemm.grouped_mm", return_value=torch.zeros((4, 16))) as mock_gmm:
            expert_gemm(a, b, offs=offs, lowp=None, recv_counts=(2, 2))
            self.assertEqual(mock_gmm.call_args.kwargs.get("recv_counts"), (2, 2))
            mock_gmm.reset_mock()
            lowp = LowpSpec(precision="fp8", backend="simulated")
            with (
                patch("halo.kernels.expert_gemm.fake_quant", side_effect=lambda t, *args, **kw: t),
                patch("halo.kernels.expert_gemm.cached_fake_quant", side_effect=lambda t, *args, **kw: t),
            ):
                expert_gemm(a, b, offs=offs, lowp=lowp, recv_counts=(2, 2))
            self.assertNotIn("recv_counts", mock_gmm.call_args.kwargs)

    def test_hybrid_slice_mm_gating(self) -> None:
        class _FakeCudaTensor:
            def __init__(self, shape: tuple[int, ...]):
                self.shape = shape

        offs = torch.tensor([1], dtype=torch.int32)
        # E=16 below 131072 rows uses hybrid (grouped_mm fwd + slice bwd); >= 131072 uses full slice.
        self.assertTrue(_uses_hybrid_slice_mm(_FakeCudaTensor((49152, 16)), (3072,) * 16, offs))
        self.assertTrue(_uses_hybrid_slice_mm(_FakeCudaTensor((98304, 16)), (6144,) * 16, offs))
        self.assertFalse(_uses_hybrid_slice_mm(_FakeCudaTensor((_HYBRID_SLICE_MM_MAX_ROWS, 16)), (8192,) * 16, offs))
        # E <= 8 always uses full slice, and offs=None falls back to full slice.
        self.assertFalse(_uses_hybrid_slice_mm(_FakeCudaTensor((49152, 16)), (6144,) * 8, offs))
        self.assertFalse(_uses_hybrid_slice_mm(_FakeCudaTensor((49152, 16)), (3072,) * 16, None))

    def test_grouped_mm_output_replay_parity_and_lease_cleanup(self) -> None:
        torch.manual_seed(7)
        counts = (0, 5, 0, 7)
        a = torch.randn((sum(counts), 16), dtype=torch.float32)
        b = torch.randn((len(counts), 16, 12), dtype=torch.float32)
        with torch.no_grad():
            saved = _slice_grouped_mm_forward(a, b, counts)

        a_ref = a.clone().requires_grad_(True)
        b_ref = b.clone().requires_grad_(True)
        ref = _SliceGroupedMMFunction.apply(a_ref, b_ref, counts)
        grad_out = torch.randn_like(ref)
        ref.backward(grad_out)

        a_rep = a.clone().requires_grad_(True)
        b_rep = b.clone().requires_grad_(True)
        rep = _ReplaySliceGroupedMMFunction.apply(a_rep, b_rep, saved, counts)
        self.assertTrue(torch.equal(rep.detach(), ref.detach()))
        rep.backward(grad_out)
        torch.testing.assert_close(a_rep.grad, a_ref.grad, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(b_rep.grad, b_ref.grad, rtol=1e-5, atol=1e-5)

        class _FakeLease:
            def __init__(self, nbytes: int) -> None:
                self.nbytes = nbytes
                self.released = 0

            def release(self) -> None:
                self.released += 1

        leases: list[_FakeLease] = []

        def _reserve(_dev: torch.device, nbytes: int) -> _FakeLease:
            lease = _FakeLease(nbytes)
            leases.append(lease)
            return lease

        slot: dict[str, object] = {}
        with (
            patch("halo.kernels.grouped_mm._can_use_slice_mm", return_value=True),
            patch("halo.kernels.grouped_mm._uses_hybrid_slice_mm", return_value=False),
            patch.object(torch.Tensor, "is_cuda", property(lambda _self: True)),
        ):
            with torch.no_grad(), grouped_mm_output_replay(slot, is_recompute=False, reserve_fn=_reserve):
                p1 = grouped_mm(a, b, recv_counts=counts)
            self.assertEqual(len(leases), 1)
            self.assertEqual(leases[0].released, 0)
            self.assertTrue(torch.equal(p1, saved))

            # Pass 2 replays saved output without invoking eager forward and releases its lease.
            a2 = a.clone().requires_grad_(True)
            b2 = b.clone().requires_grad_(True)
            with (
                patch("halo.kernels.grouped_mm._run_grouped_mm_eager", side_effect=AssertionError("should replay")),
                grouped_mm_output_replay(slot, is_recompute=True),
            ):
                p2 = grouped_mm(a2, b2, recv_counts=counts)
            self.assertEqual(leases[0].released, 1)
            self.assertNotIn("gmm_outputs", slot)
            self.assertTrue(torch.equal(p2.detach(), saved))
            p2.backward(grad_out)
            torch.testing.assert_close(a2.grad, a_ref.grad, rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(b2.grad, b_ref.grad, rtol=1e-5, atol=1e-5)

            # Pass-1 exception must release any already-acquired leases immediately.
            leases.clear()
            with self.assertRaises(RuntimeError):
                with torch.no_grad(), grouped_mm_output_replay(slot, is_recompute=False, reserve_fn=_reserve):
                    grouped_mm(a, b, recv_counts=counts)
                    raise RuntimeError("boom")
            self.assertEqual(len(leases), 1)
            self.assertEqual(leases[0].released, 1)
            self.assertNotIn("gmm_outputs", slot)

    def test_async_dw_gating_guards_ep1_and_autograd_grad(self) -> None:
        mat_a = torch.empty((_ASYNC_DW_MIN_ROWS, 16), dtype=torch.bfloat16)
        grad_out = torch.empty((_ASYNC_DW_MIN_ROWS, 16), dtype=torch.bfloat16)
        mat_b = torch.nn.Parameter(torch.empty((4, 16, 16), dtype=torch.bfloat16))
        mat_b_fp32 = torch.nn.Parameter(torch.empty((4, 16, 16), dtype=torch.float32))
        mat_b_cast = mat_b_fp32.to(torch.bfloat16)
        offs = torch.tensor([256, 512, 768, 1024], dtype=torch.int32)
        with (
            patch.object(torch.Tensor, "is_cuda", property(lambda _self: True)),
            patch("torch._C._current_graph_task_id", return_value=42),
            patch("halo.kernels.grouped_mm.is_cuda_stream_capturing", return_value=False),
            env_pinned("HALO_EP_ASYNC_DW", "1"),
        ):
            # Explicit EP>1 opt-in required: ep1 (fsdp_shard_ep1_experts) & _warm_expert_gemm pass allow_async_dw=False.
            self.assertIsNone(_resolve_async_grouped_mm_dw_target(mat_b, mat_a, grad_out, offs, allow_async_dw=False))
            self.assertIs(
                _resolve_async_grouped_mm_dw_target(mat_b, mat_a, grad_out, offs, allow_async_dw=True), mat_b
            )
            # fp32_experts (ToCopyBackward0 -> AccumulateGrad) resolves directly to the leaf fp32 nn.Parameter.
            self.assertIs(
                _resolve_async_grouped_mm_dw_target(mat_b_cast, mat_a, grad_out, offs, allow_async_dw=True),
                mat_b_fp32,
            )
            # retain_grad() on the non-leaf bf16 cast view must be rejected.
            mat_b_cast_retain = mat_b_fp32.to(torch.bfloat16)
            mat_b_cast_retain.retain_grad()
            self.assertIsNone(
                _resolve_async_grouped_mm_dw_target(mat_b_cast_retain, mat_a, grad_out, offs, allow_async_dw=True)
            )
            # Plain Tensor (non-Parameter) or non-leaf or single-expert or short-M must be rejected.
            self.assertIsNone(
                _resolve_async_grouped_mm_dw_target(mat_b.detach(), mat_a, grad_out, offs, allow_async_dw=True)
            )
            self.assertIsNone(
                _resolve_async_grouped_mm_dw_target(mat_b * 1.0, mat_a, grad_out, offs, allow_async_dw=True)
            )
            self.assertIsNone(
                _resolve_async_grouped_mm_dw_target(mat_b, mat_a[:512], grad_out[:512], offs, allow_async_dw=True)
            )
            self.assertIsNone(_resolve_async_grouped_mm_dw_target(mat_b, mat_a, grad_out, None, allow_async_dw=True))
            # Parameter with hook (direct or fp32 target) must be rejected.
            h = mat_b.register_hook(lambda g: g)
            try:
                self.assertIsNone(
                    _resolve_async_grouped_mm_dw_target(mat_b, mat_a, grad_out, offs, allow_async_dw=True)
                )
            finally:
                h.remove()
            h_fp32 = mat_b_fp32.register_hook(lambda g: g)
            try:
                self.assertIsNone(
                    _resolve_async_grouped_mm_dw_target(mat_b_cast, mat_a, grad_out, offs, allow_async_dw=True)
                )
            finally:
                h_fp32.remove()
            with env_pinned("HALO_EP_ASYNC_DW", "0"):
                self.assertIsNone(
                    _resolve_async_grouped_mm_dw_target(mat_b, mat_a, grad_out, offs, allow_async_dw=True)
                )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
