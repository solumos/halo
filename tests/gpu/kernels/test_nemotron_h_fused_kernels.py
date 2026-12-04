#!/usr/bin/env python
"""CUDA parity, memory and zero-mid-run-compile verification for Nemotron-H's fused Triton kernels: Mamba-2 SSD chunk
scan (including native ``seq_idx`` isolation and fp32/bf16 backward), grouped gated RMSNorm and ``relu2``."""

import statistics
import time

import torch
import torch.nn.functional as F
import triton.compiler
from transformers.models.nemotron_h import modeling_nemotron_h as nemotron_modeling

from halo.kernels.grouped_gated_rmsnorm import grouped_gated_rmsnorm, warm_grouped_gated_rmsnorm_kernels
from halo.kernels.mamba2_ssd import mamba2_chunk_scan_ssd, mamba2_chunk_scan_ssd_packed, warm_mamba2_ssd_kernels
from halo.kernels.relu2 import fused_relu2, warm_relu2_kernels
from halo.model_loading.dtype import configure_float32_matmul_precision
from halo.models.families import nemotron_h
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err, max_abs_rel_err
from tests.common.rank_log import log

_SEED = 1234
_FP32_TOL = 1e-5
_BF16_FWD_TOL = 2e-2
_BF16_GRAD_TOL = 3e-2


def _seq_idx(rows: tuple[tuple[int, ...], ...], device: torch.device) -> torch.Tensor:
    return torch.stack(
        [
            torch.cat(
                [torch.full((length,), index, device=device, dtype=torch.int32) for index, length in enumerate(r)]
            )
            for r in rows
        ]
    )


def _ssd_inputs(
    batch: int,
    length: int,
    nheads: int,
    headdim: int,
    ngroups: int,
    dstate: int,
    device: torch.device,
    dtype: torch.dtype,
    *,
    with_init: bool = False,
    with_D: bool = True,
    with_bias: bool = True,
    requires_grad: bool = True,
) -> dict[str, torch.Tensor | None]:
    gen = torch.Generator(device=device).manual_seed(_SEED + length + batch * 17)
    scale = 0.25
    tensors: dict[str, torch.Tensor | None] = {
        "hidden_states": (torch.randn(batch, length, nheads, headdim, generator=gen, device=device) * scale).to(dtype),
        "dt": (torch.randn(batch, length, nheads, generator=gen, device=device) - 2.0).to(dtype),
        "A": -0.1 * torch.arange(1, nheads + 1, device=device, dtype=torch.float32),
        "B": (torch.randn(batch, length, ngroups, dstate, generator=gen, device=device) * scale).to(dtype),
        "C": (torch.randn(batch, length, ngroups, dstate, generator=gen, device=device) * scale).to(dtype),
        "D": torch.linspace(0.5, 1.5, nheads, device=device).to(dtype) if with_D else None,
        "dt_bias": torch.linspace(-1.0, 1.0, nheads, device=device).to(dtype) if with_bias else None,
        "initial_states": (
            (torch.randn(batch, nheads, headdim, dstate, generator=gen, device=device) * scale).to(dtype)
            if with_init
            else None
        ),
    }
    if requires_grad:
        for key, value in tensors.items():
            if value is not None:
                tensors[key] = value.detach().requires_grad_(True)
    return tensors


def _eager_scan_ref(
    hidden_states,
    dt,
    A,
    B,
    C,
    *,
    chunk_size,
    D,
    dt_bias,
    initial_states,
    dt_softplus,
    dt_limit,
    return_final_states,
    seq_idx=None,
):
    """Calls Halo's eager reference implementation directly, bypassing the Triton SSD dispatch."""
    scan_args = {
        "chunk_size": chunk_size,
        "D": D if D is not None else torch.zeros_like(A),
        "dt_bias": dt_bias if dt_bias is not None else torch.zeros_like(A),
        "dt_softplus": dt_softplus,
        "dt_limit": dt_limit,
    }
    if seq_idx is not None:
        layout = nemotron_h._resolve_row_layout(seq_idx)
        if sum(map(len, layout.lengths_per_row)) > hidden_states.shape[0]:
            return nemotron_h._scan_documents(layout, hidden_states, dt, A, B, C, initial_states=None, **scan_args)
    out, final = nemotron_h._grouped_chunk_scan(hidden_states, dt, A, B, C, initial_states=initial_states, **scan_args)
    return (out, final) if return_final_states else out


def _compare_ssd_case(
    device: torch.device,
    *,
    batch: int,
    length: int,
    nheads: int,
    headdim: int,
    ngroups: int,
    dstate: int,
    chunk_size: int,
    dtype: torch.dtype,
    fwd_tol: float,
    grad_tol: float,
    dt_softplus: bool = True,
    dt_limit: tuple[float, float] = (0.0, float("inf")),
    with_init: bool = False,
    return_final_states: bool = False,
    with_D: bool = True,
    with_bias: bool = True,
    doc_rows: tuple[tuple[int, ...], ...] | None = None,
) -> None:
    seq_idx = _seq_idx(doc_rows, device) if doc_rows is not None else None
    base = _ssd_inputs(
        batch,
        length,
        nheads,
        headdim,
        ngroups,
        dstate,
        device,
        dtype,
        with_init=with_init,
        with_D=with_D,
        with_bias=with_bias,
        requires_grad=False,
    )
    gen = torch.Generator(device=device).manual_seed(_SEED + 99)
    dout = torch.randn(batch, length, nheads, headdim, generator=gen, device=device, dtype=dtype)
    dfinal = (
        torch.randn(batch, nheads, headdim, dstate, generator=gen, device=device, dtype=torch.float32)
        if return_final_states
        else None
    )

    def run_fn(fn):
        inps = {k: (v.detach().clone().requires_grad_(True) if v is not None else None) for k, v in base.items()}
        res = fn(
            **inps,
            chunk_size=chunk_size,
            dt_softplus=dt_softplus,
            dt_limit=dt_limit,
            return_final_states=return_final_states,
            seq_idx=seq_idx,
        )
        if return_final_states:
            out, final = res
            loss = (out.float() * dout.float()).sum() + (final.float() * dfinal).sum()
        else:
            out, final = res, None
            loss = (out.float() * dout.float()).sum()
        active = [(k, v) for k, v in inps.items() if v is not None]
        grads = torch.autograd.grad(loss, [v for _, v in active])
        return (
            out.detach().float(),
            (final.detach().float() if final is not None else None),
            dict(zip((k for k, _ in active), (g.detach().float() for g in grads), strict=True)),
        )

    ref_out, ref_final, ref_grads = run_fn(_eager_scan_ref)
    tri_out, tri_final, tri_grads = run_fn(mamba2_chunk_scan_ssd)

    out_err = max_abs_rel_err(tri_out, ref_out)
    assert out_err <= fwd_tol, f"out rel err {out_err:.3e} > {fwd_tol}"
    if return_final_states:
        assert ref_final is not None and tri_final is not None
        fin_err = max_abs_rel_err(tri_final, ref_final)
        assert fin_err <= fwd_tol, f"final_state rel err {fin_err:.3e} > {fwd_tol}"
    for name, ref_g in ref_grads.items():
        if ref_g.abs().max().item() == 0.0:
            err = tri_grads[name].abs().max().item()
            assert err <= grad_tol, f"grad[{name}] abs err {err:.3e} > {grad_tol} against zero ref"
        else:
            err = fro_rel_err(tri_grads[name], ref_g)
            assert err <= grad_tol, f"grad[{name}] fro rel err {err:.3e} > {grad_tol}"


def test_ssd_fp32_shapes_and_options(device: torch.device) -> None:
    """Exact fp32 fwd+bwd parity across partial/full chunks, caching, clamping, and optional D/dt_bias."""
    for batch, length in ((1, 1), (1, 7), (1, 8), (1, 19), (2, 37)):
        _compare_ssd_case(
            device,
            batch=batch,
            length=length,
            nheads=8,
            headdim=8,
            ngroups=2,
            dstate=8,
            chunk_size=8,
            dtype=torch.float32,
            fwd_tol=_FP32_TOL,
            grad_tol=_FP32_TOL,
        )
    # Initial + final states, clamp bounds, dt_softplus=False, D=None, dt_bias=None
    _compare_ssd_case(
        device,
        batch=2,
        length=21,
        nheads=8,
        headdim=8,
        ngroups=2,
        dstate=8,
        chunk_size=8,
        dtype=torch.float32,
        fwd_tol=_FP32_TOL,
        grad_tol=_FP32_TOL,
        with_init=True,
        return_final_states=True,
        dt_limit=(0.05, 0.5),
    )
    _compare_ssd_case(
        device,
        batch=1,
        length=16,
        nheads=8,
        headdim=8,
        ngroups=2,
        dstate=8,
        chunk_size=8,
        dtype=torch.float32,
        fwd_tol=_FP32_TOL,
        grad_tol=_FP32_TOL,
        dt_softplus=False,
        with_D=False,
        with_bias=False,
    )
    # Release-scale tile geometry (P=64, N=128, Q=128) in true fp32 (catches TF32/cancellation drift).
    _compare_ssd_case(
        device,
        batch=1,
        length=256,
        nheads=16,
        headdim=64,
        ngroups=2,
        dstate=128,
        chunk_size=128,
        dtype=torch.float32,
        fwd_tol=_FP32_TOL,
        grad_tol=_FP32_TOL,
    )


def test_ssd_fp32_packed_documents(device: torch.device) -> None:
    """Native seq_idx isolation across chunk edges, mid-chunk boundaries, and multi-row batches."""
    _compare_ssd_case(
        device,
        batch=1,
        length=69,
        nheads=8,
        headdim=8,
        ngroups=2,
        dstate=8,
        chunk_size=8,
        dtype=torch.float32,
        fwd_tol=_FP32_TOL,
        grad_tol=_FP32_TOL,
        doc_rows=((20, 7, 33, 8, 1),),
    )
    _compare_ssd_case(
        device,
        batch=3,
        length=24,
        nheads=8,
        headdim=8,
        ngroups=2,
        dstate=8,
        chunk_size=8,
        dtype=torch.float32,
        fwd_tol=_FP32_TOL,
        grad_tol=_FP32_TOL,
        doc_rows=((9, 15), (24,), (3, 3, 18)),
    )


def test_ssd_lightning_bf16_parity_and_speedup(device: torch.device) -> dict[str, float]:
    """Release Lightning shape (H=64, P=64, G=8, N=128, Q=128) in bf16: parity, packed docs, memory and speed."""
    _compare_ssd_case(
        device,
        batch=1,
        length=1024,
        nheads=64,
        headdim=64,
        ngroups=8,
        dstate=128,
        chunk_size=128,
        dtype=torch.bfloat16,
        fwd_tol=_BF16_FWD_TOL,
        grad_tol=_BF16_GRAD_TOL,
    )
    _compare_ssd_case(
        device,
        batch=1,
        length=1024,
        nheads=64,
        headdim=64,
        ngroups=8,
        dstate=128,
        chunk_size=128,
        dtype=torch.bfloat16,
        fwd_tol=_BF16_FWD_TOL,
        grad_tol=_BF16_GRAD_TOL,
        doc_rows=((190, 66, 130, 126, 256, 256),),
    )

    def bench_len(seqlen: int):
        inps = _ssd_inputs(1, seqlen, 64, 64, 8, 128, device, torch.bfloat16, requires_grad=True)
        active_inps = [v for v in inps.values() if v is not None]
        dout = torch.randn(1, seqlen, 64, 64, device=device, dtype=torch.bfloat16)

        def bench(fn):
            fwd_times, bwd_times, tot_times = [], [], []
            peak_mib = 0.0
            for i in range(6):
                torch.cuda.synchronize()
                if i == 1:
                    torch.cuda.reset_peak_memory_stats(device)
                    base_mem = torch.cuda.memory_allocated(device)
                t0 = time.perf_counter()
                out = fn(
                    **inps,
                    chunk_size=128,
                    dt_softplus=True,
                    dt_limit=(0.0, float("inf")),
                    return_final_states=False,
                )
                torch.cuda.synchronize()
                t1 = time.perf_counter()
                torch.autograd.grad(out, active_inps, dout.to(out.dtype))
                torch.cuda.synchronize()
                t2 = time.perf_counter()
                fwd_times.append((t1 - t0) * 1e3)
                bwd_times.append((t2 - t1) * 1e3)
                tot_times.append((t2 - t0) * 1e3)
                if i == 1:
                    peak_mib = (torch.cuda.max_memory_allocated(device) - base_mem) / 2**20
            return (
                statistics.median(fwd_times[1:]),
                statistics.median(bwd_times[1:]),
                statistics.median(tot_times[1:]),
                peak_mib,
            )

        ef, eb, et, em = bench(_eager_scan_ref)
        tf, tb, tt, tm = bench(mamba2_chunk_scan_ssd)
        log(
            f"  Lightning {seqlen} scan: eager={et:.2f} ms (fwd {ef:.2f}, bwd {eb:.2f}, {em:.0f} MiB) vs "
            f"triton={tt:.2f} ms (fwd {tf:.2f}, bwd {tb:.2f}, {tm:.0f} MiB) -> {et / tt:.2f}x"
        )
        if seqlen == 8192:
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
                out_p = mamba2_chunk_scan_ssd(
                    **inps,
                    chunk_size=128,
                    dt_softplus=True,
                    dt_limit=(0.0, float("inf")),
                    return_final_states=False,
                )
                torch.autograd.grad(out_p, active_inps, dout.to(out_p.dtype))
                torch.cuda.synchronize()
            rows = sorted(prof.key_averages(), key=lambda e: e.self_device_time_total, reverse=True)[:14]
            for row in rows:
                if row.self_device_time_total > 0:
                    log(f"    kernel {row.key[:48]:48s} {row.self_device_time_total / 1e3:6.3f} ms ({row.count}x)")
        return ef, eb, et, em, tf, tb, tt, tm

    _, _, eager_1k_ms, _, _, _, triton_1k_ms, _ = bench_len(1024)
    _, _, eager_ms, eager_mib, triton_fwd_ms, triton_bwd_ms, triton_ms, triton_mib = bench_len(8192)
    speedup = eager_ms / triton_ms
    assert triton_ms < eager_ms, f"Triton SSD ({triton_ms:.2f} ms) was not faster than eager ({eager_ms:.2f} ms)"
    assert triton_mib < eager_mib, (
        f"Triton SSD ({triton_mib:.0f} MiB) did not reduce peak memory ({eager_mib:.0f} MiB)"
    )
    return {
        "ssd_eager_1k_ms": eager_1k_ms,
        "ssd_triton_1k_ms": triton_1k_ms,
        "ssd_speedup_1k": eager_1k_ms / triton_1k_ms,
        "ssd_eager_8k_ms": eager_ms,
        "ssd_triton_8k_fwd_ms": triton_fwd_ms,
        "ssd_triton_8k_bwd_ms": triton_bwd_ms,
        "ssd_triton_8k_ms": triton_ms,
        "ssd_speedup": speedup,
        "ssd_eager_8k_mib": eager_mib,
        "ssd_triton_8k_mib": triton_mib,
    }


def test_grouped_gated_rmsnorm_parity(device: torch.device) -> None:
    """Fused grouped gated RMSNorm matches NemotronHRMSNormGated fwd+bwd for Lightning, Super VL, mixed, wide, no-gate."""
    for hidden, group_size, x_dtype, w_dtype, tol in (
        (4096, 512, torch.float32, torch.float32, _FP32_TOL),
        (4096, 512, torch.bfloat16, torch.bfloat16, _BF16_FWD_TOL),
        (4096, 512, torch.bfloat16, torch.float32, _BF16_FWD_TOL),
        (8192, 1024, torch.bfloat16, torch.bfloat16, _BF16_FWD_TOL),
        (4096, 2048, torch.float32, torch.float32, _FP32_TOL),
    ):
        out_dtype = torch.promote_types(x_dtype, w_dtype)
        for has_gate in (True, False):
            for weight_grad in (True, False):
                gen = torch.Generator(device=device).manual_seed(_SEED + hidden + group_size)
                x0 = torch.randn(2, 64, hidden, generator=gen, device=device, dtype=x_dtype)
                g0 = torch.randn(2, 64, hidden, generator=gen, device=device, dtype=x_dtype) if has_gate else None
                dy = torch.randn(2, 64, hidden, generator=gen, device=device, dtype=out_dtype)

                ref_mod = nemotron_modeling.NemotronHRMSNormGated(hidden, group_size, eps=1e-5).to(
                    device=device, dtype=w_dtype
                )
                with torch.no_grad():
                    ref_mod.weight.copy_(torch.randn(hidden, generator=gen, device=device, dtype=w_dtype))
                ref_mod.weight.requires_grad_(weight_grad)
                x_ref = x0.clone().requires_grad_(True)
                g_ref = g0.clone().requires_grad_(True) if g0 is not None else None
                out_ref = ref_mod(x_ref, g_ref)
                ref_targets = [t for t in (x_ref, g_ref, ref_mod.weight if weight_grad else None) if t is not None]
                ref_grads = torch.autograd.grad((out_ref * dy).sum(), ref_targets)

                w_tri = ref_mod.weight.detach().clone().requires_grad_(weight_grad)
                x_tri = x0.clone().requires_grad_(True)
                if g0 is not None:
                    # Exercise non-contiguous split(..., dim=-1) gate views like NemotronHMamba2Mixer.in_proj.
                    pad_tail = torch.randn(2, 64, 128, generator=gen, device=device, dtype=x_dtype)
                    g_buf = torch.cat([g0, pad_tail], dim=-1).requires_grad_(True)
                    g_tri = g_buf[..., :hidden]
                else:
                    g_buf = None
                    g_tri = None
                out_tri = grouped_gated_rmsnorm(x_tri, g_tri, w_tri, group_size, 1e-5)
                tri_targets = [t for t in (x_tri, g_buf, w_tri if weight_grad else None) if t is not None]
                raw_grads = torch.autograd.grad((out_tri * dy).sum(), tri_targets)
                tri_grads = list(raw_grads)
                if g_buf is not None:
                    tri_grads[1] = tri_grads[1][..., :hidden]

                assert out_tri.dtype == out_ref.dtype
                assert max_abs_rel_err(out_tri.float(), out_ref.float()) <= tol
                for tg, rg in zip(tri_grads, ref_grads, strict=True):
                    assert fro_rel_err(tg.float(), rg.float()) <= tol


def test_fused_relu2_parity(device: torch.device) -> None:
    """Fused relu2 matches F.relu(x).pow(2) fwd+bwd and preserves bf16 under CUDA autocast."""
    for dtype, tol in ((torch.float32, _FP32_TOL), (torch.bfloat16, 1e-2)):
        gen = torch.Generator(device=device).manual_seed(_SEED)
        x0 = torch.randn(256, 3712, generator=gen, device=device, dtype=dtype)
        dy = torch.randn(256, 3712, generator=gen, device=device, dtype=dtype)
        x_ref = x0.clone().requires_grad_(True)
        with torch.amp.autocast("cuda", enabled=False):
            out_ref = F.relu(x_ref).pow(2)
        (g_ref,) = torch.autograd.grad((out_ref * dy).sum(), x_ref)

        x_tri = x0.clone().requires_grad_(True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out_tri = fused_relu2(x_tri)
        assert out_tri.dtype == dtype
        (g_tri,) = torch.autograd.grad((out_tri * dy).sum(), x_tri)
        assert max_abs_rel_err(out_tri.float(), out_ref.float()) <= tol
        assert fro_rel_err(g_tri.float(), g_ref.float()) <= tol


def test_warmups_run_cleanly(device: torch.device) -> None:
    """Load-time warmups cover novel shapes, packed int64 seq_idx, mixed fp32/bf16 params and LoRA with zero
    subsequent Triton compilations."""
    warm_mamba2_ssd_kernels(device, torch.bfloat16, 64, 64, 8, 128, 128)
    warm_grouped_gated_rmsnorm_kernels(device, torch.bfloat16, torch.bfloat16, 4096, 512, 1e-5)
    warm_grouped_gated_rmsnorm_kernels(device, torch.bfloat16, torch.float32, 4096, 512, 1e-5)
    warm_relu2_kernels(device, torch.bfloat16)

    compiles: list[str] = []
    real_compile = triton.compiler.compile

    def _counting_compile(src, *args, **kwargs):
        compiles.append(getattr(src, "name", str(src)))
        return real_compile(src, *args, **kwargs)

    triton.compiler.compile = _counting_compile
    try:
        # Novel batch=2, non-multiple seqlen=311, int64 packed seq_idx, fp32 D/dt_bias, and strided split(..., dim=-1)
        # x/B/C/dt views (matching NemotronHMamba2Mixer.in_proj + conv1d split) with zero mid-run compiles.
        for with_seq in (False, True):
            xBC = torch.randn(2, 311, 6144, device=device, dtype=torch.bfloat16, requires_grad=True)
            x_v, B_v, C_v = xBC.split([4096, 1024, 1024], dim=-1)
            proj = torch.randn(2, 311, 10304, device=device, dtype=torch.bfloat16, requires_grad=True)
            dt_v = proj[..., -64:]
            A_v = torch.full((64,), -1.0, device=device, dtype=torch.float32, requires_grad=True)
            D_v = torch.ones((64,), device=device, dtype=torch.float32, requires_grad=True)
            bias_v = torch.zeros((64,), device=device, dtype=torch.float32, requires_grad=True)
            seq = _seq_idx(((100, 211), (150, 161)), device).to(torch.int64) if with_seq else None
            out = mamba2_chunk_scan_ssd(
                x_v.view(2, 311, 64, 64),
                dt_v,
                A_v,
                B_v.view(2, 311, 8, 128),
                C_v.view(2, 311, 8, 128),
                chunk_size=128,
                D=D_v,
                dt_bias=bias_v,
                initial_states=None,
                dt_softplus=True,
                dt_limit=(0.0, float("inf")),
                return_final_states=False,
                seq_idx=seq,
            )
            torch.autograd.grad(out, (xBC, proj, A_v, D_v, bias_v), torch.ones_like(out))
            out_packed = mamba2_chunk_scan_ssd_packed(
                xBC,
                dt_v,
                A_v,
                nheads=64,
                headdim=64,
                ngroups=8,
                dstate=128,
                chunk_size=128,
                D=D_v,
                dt_bias=bias_v,
                initial_states=None,
                dt_softplus=True,
                dt_limit=(0.0, float("inf")),
                return_final_states=False,
                seq_idx=seq,
            )
            torch.autograd.grad(out_packed, (xBC, proj, A_v, D_v, bias_v), torch.ones_like(out_packed))

        # Gated norm at novel n_rows=622 with non-contiguous split gate, both bf16 and fp32 weights, full and LoRA.
        for w_dtype in (torch.bfloat16, torch.float32):
            for weight_grad in (True, False):
                x = torch.randn(2, 311, 4096, device=device, dtype=torch.bfloat16, requires_grad=True)
                proj = torch.randn(2, 311, 10304, device=device, dtype=torch.bfloat16, requires_grad=True)
                g = proj[..., :4096]
                w = torch.ones(4096, device=device, dtype=w_dtype, requires_grad=weight_grad)
                out = grouped_gated_rmsnorm(x, g, w, 512, 1e-5)
                targets = (x, proj, w) if weight_grad else (x, proj)
                torch.autograd.grad(out, targets, torch.ones_like(out))

        # Fused relu2 at novel shape.
        xr = torch.randn(622, 3712, device=device, dtype=torch.bfloat16, requires_grad=True)
        yr = fused_relu2(xr)
        torch.autograd.grad(yr, (xr,), torch.ones_like(yr))
    finally:
        triton.compiler.compile = real_compile

    assert not compiles, f"Unexpected mid-run Triton compilations after warmup: {compiles}"


def test_ssd_packed_xbc_bit_identical(device: torch.device) -> None:
    """Packed ``mamba2_chunk_scan_ssd_packed`` matches ``torch.split + mamba2_chunk_scan_ssd`` bit-for-bit on forward
    and every gradient (``dxBC``, ``ddt``, ``dA``, ``dD``, ``ddt_bias``), with and without ``seq_idx``."""
    gen = torch.Generator(device=device).manual_seed(_SEED + 313)
    batch, length, nheads, headdim, ngroups, dstate, chunk_size = 2, 311, 16, 32, 4, 32, 64
    hp, gn = nheads * headdim, ngroups * dstate
    for dtype in (torch.bfloat16, torch.float32):
        for with_seq in (False, True):
            seq = _seq_idx(((100, 211), (150, 161)), device) if with_seq else None
            xbc_base = (torch.randn(batch, length, hp + 2 * gn, generator=gen, device=device) * 0.25).to(dtype)
            dt_base = (torch.randn(batch, length, nheads, generator=gen, device=device) - 2.0).to(dtype)
            A_base = -0.1 * torch.arange(1, nheads + 1, device=device, dtype=torch.float32)
            D_base = torch.linspace(0.5, 1.5, nheads, device=device, dtype=torch.float32)
            bias_base = torch.linspace(-1.0, 1.0, nheads, device=device, dtype=torch.float32)
            dout = torch.randn(batch, length, nheads, headdim, generator=gen, device=device, dtype=dtype)

            xbc_a = xbc_base.clone().requires_grad_(True)
            dt_a = dt_base.clone().requires_grad_(True)
            A_a = A_base.clone().requires_grad_(True)
            D_a = D_base.clone().requires_grad_(True)
            b_a = bias_base.clone().requires_grad_(True)
            x_s, B_s, C_s = torch.split(xbc_a, [hp, gn, gn], dim=-1)
            out_a = mamba2_chunk_scan_ssd(
                x_s.view(batch, length, nheads, headdim),
                dt_a,
                A_a,
                B_s.view(batch, length, ngroups, dstate),
                C_s.view(batch, length, ngroups, dstate),
                chunk_size=chunk_size,
                D=D_a,
                dt_bias=b_a,
                dt_softplus=True,
                seq_idx=seq,
            )
            grads_a = torch.autograd.grad(out_a, (xbc_a, dt_a, A_a, D_a, b_a), dout)

            xbc_b = xbc_base.clone().requires_grad_(True)
            dt_b = dt_base.clone().requires_grad_(True)
            A_b = A_base.clone().requires_grad_(True)
            D_b = D_base.clone().requires_grad_(True)
            b_b = bias_base.clone().requires_grad_(True)
            out_b = mamba2_chunk_scan_ssd_packed(
                xbc_b,
                dt_b,
                A_b,
                nheads=nheads,
                headdim=headdim,
                ngroups=ngroups,
                dstate=dstate,
                chunk_size=chunk_size,
                D=D_b,
                dt_bias=b_b,
                dt_softplus=True,
                seq_idx=seq,
            )
            grads_b = torch.autograd.grad(out_b, (xbc_b, dt_b, A_b, D_b, b_b), dout)

            assert torch.equal(out_a, out_b), f"packed forward mismatch ({dtype}, seq={with_seq})"
            for name, ga, gb in zip(("dxBC", "ddt", "dA", "dD", "ddt_bias"), grads_a, grads_b, strict=True):
                assert torch.equal(ga, gb), f"packed grad {name} mismatch ({dtype}, seq={with_seq})"

    # Exercise initial_states + return_final_states, D=None/dt_bias=None, non-contiguous xbc, save_on_cpu (re-derived
    # strides after CPU round-trip), and seqlen=0.
    init_base = (torch.randn(batch, nheads, headdim, dstate, generator=gen, device=device) * 0.2).to(torch.bfloat16)
    dfinal = torch.randn(batch, nheads, headdim, dstate, generator=gen, device=device, dtype=torch.float32)
    xbc_nc = torch.randn(batch, hp + 2 * gn, length, generator=gen, device=device, dtype=torch.bfloat16).transpose(
        1, 2
    )
    assert xbc_nc.stride(-1) != 1
    dt_b16 = (torch.randn(batch, length, nheads, generator=gen, device=device) - 2.0).to(torch.bfloat16)
    A_fp32 = -0.1 * torch.arange(1, nheads + 1, device=device, dtype=torch.float32)
    dout_b16 = torch.randn(batch, length, nheads, headdim, generator=gen, device=device, dtype=torch.bfloat16)

    xbc_ref = xbc_nc.clone().requires_grad_(True)
    dt_ref = dt_b16.clone().requires_grad_(True)
    A_ref = A_fp32.clone().requires_grad_(True)
    init_ref = init_base.clone().requires_grad_(True)
    xr, br, cr = torch.split(xbc_ref, [hp, gn, gn], dim=-1)
    out_r, fin_r = mamba2_chunk_scan_ssd(
        xr.reshape(batch, length, nheads, headdim),
        dt_ref,
        A_ref,
        br.reshape(batch, length, ngroups, dstate),
        cr.reshape(batch, length, ngroups, dstate),
        chunk_size=chunk_size,
        D=None,
        dt_bias=None,
        initial_states=init_ref,
        dt_softplus=True,
        return_final_states=True,
    )
    grads_r = torch.autograd.grad((out_r, fin_r), (xbc_ref, dt_ref, A_ref, init_ref), (dout_b16, dfinal))

    xbc_p = xbc_nc.clone().requires_grad_(True)
    dt_p = dt_b16.clone().requires_grad_(True)
    A_p = A_fp32.clone().requires_grad_(True)
    init_p = init_base.clone().requires_grad_(True)
    with torch.autograd.graph.save_on_cpu():
        out_p, fin_p = mamba2_chunk_scan_ssd_packed(
            xbc_p,
            dt_p,
            A_p,
            nheads=nheads,
            headdim=headdim,
            ngroups=ngroups,
            dstate=dstate,
            chunk_size=chunk_size,
            D=None,
            dt_bias=None,
            initial_states=init_p,
            dt_softplus=True,
            return_final_states=True,
        )
    grads_p = torch.autograd.grad((out_p, fin_p), (xbc_p, dt_p, A_p, init_p), (dout_b16, dfinal))
    assert torch.equal(out_r, out_p), "packed save_on_cpu+init forward mismatch"
    assert torch.equal(fin_r, fin_p), "packed save_on_cpu+init final_states mismatch"
    for name, ga, gb in zip(("dxBC", "ddt", "dA", "dinit"), grads_r, grads_p, strict=True):
        assert torch.equal(ga, gb), f"packed save_on_cpu+init grad {name} mismatch"

    # Also verify grouped_gated_rmsnorm under save_on_cpu with non-contiguous split gate.
    proj_g = torch.randn(batch, length, hp + 128, generator=gen, device=device, dtype=torch.bfloat16)
    x_g = torch.randn(batch, length, hp, generator=gen, device=device, dtype=torch.bfloat16)
    w_g = torch.ones(hp, device=device, dtype=torch.bfloat16)
    dy_g = torch.randn_like(x_g)
    xg_a, pg_a, wg_a = (
        x_g.clone().requires_grad_(True),
        proj_g.clone().requires_grad_(True),
        w_g.clone().requires_grad_(True),
    )
    yg_a = grouped_gated_rmsnorm(xg_a, pg_a[..., :hp], wg_a, hp // ngroups, 1e-5)
    gg_a = torch.autograd.grad(yg_a, (xg_a, pg_a, wg_a), dy_g)
    xg_b, pg_b, wg_b = (
        x_g.clone().requires_grad_(True),
        proj_g.clone().requires_grad_(True),
        w_g.clone().requires_grad_(True),
    )
    with torch.autograd.graph.save_on_cpu():
        yg_b = grouped_gated_rmsnorm(xg_b, pg_b[..., :hp], wg_b, hp // ngroups, 1e-5)
    gg_b = torch.autograd.grad(yg_b, (xg_b, pg_b, wg_b), dy_g)
    assert torch.equal(yg_a, yg_b)
    for ga, gb in zip(gg_a, gg_b, strict=True):
        assert torch.equal(ga, gb), "grouped_gated_rmsnorm save_on_cpu grad mismatch"

    # Empty sequence (seqlen=0) edge case.
    empty_xbc = torch.zeros((batch, 0, hp + 2 * gn), device=device, dtype=torch.bfloat16, requires_grad=True)
    empty_dt = torch.zeros((batch, 0, nheads), device=device, dtype=torch.bfloat16, requires_grad=True)
    out0, fin0 = mamba2_chunk_scan_ssd_packed(
        empty_xbc,
        empty_dt,
        A_fp32,
        nheads=nheads,
        headdim=headdim,
        ngroups=ngroups,
        dstate=dstate,
        chunk_size=chunk_size,
        return_final_states=True,
    )
    assert out0.shape == (batch, 0, nheads, headdim) and fin0.shape == (batch, nheads, headdim, dstate)


@gpu_test_main(exact_world_size=1, prefix="nemotron_h_fused_kernels")
def run(ctx):
    configure_float32_matmul_precision()
    device = ctx.device
    checks: dict[str, bool] = {}
    metrics: dict[str, float] = {}
    record_check(checks, "warmups_run_cleanly", lambda: test_warmups_run_cleanly(device))
    record_check(checks, "ssd_packed_xbc_bit_identical", lambda: test_ssd_packed_xbc_bit_identical(device))
    record_check(checks, "ssd_fp32_shapes_and_options", lambda: test_ssd_fp32_shapes_and_options(device))
    record_check(checks, "ssd_fp32_packed_documents", lambda: test_ssd_fp32_packed_documents(device))
    record_check(
        checks,
        "ssd_lightning_bf16_parity_and_speedup",
        lambda: metrics.update(test_ssd_lightning_bf16_parity_and_speedup(device)),
    )
    record_check(checks, "grouped_gated_rmsnorm_parity", lambda: test_grouped_gated_rmsnorm_parity(device))
    record_check(checks, "fused_relu2_parity", lambda: test_fused_relu2_parity(device))
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
