"""Muse Spark's fused Triton kernels and fp32-gate residual mix behind ``HALO_MUSE_SPARK_KERNELS``. Every patched module
preserves upstream's precision (including fp32 residual mixing when weights are stored in bf16) and falls back cleanly
to eager PyTorch off CUDA or where a kernel cannot run."""

from __future__ import annotations

import functools
import logging
import threading
import weakref
from collections.abc import Callable
from types import MethodType

import torch
import torch.nn.functional as F
import torch.utils.checkpoint as torch_checkpoint
from torch import nn
from torch.autograd.function import once_differentiable
from transformers import modeling_flash_attention_utils as flash_utils
from transformers.integrations import flash_attention
from transformers.modeling_outputs import MoeModelOutputWithPast
from transformers.models.muse_spark import modeling_muse_spark

from halo.env import env_flag, uses_direct_flash_replay
from halo.hardware import (
    begin_cuda_capture_scope,
    end_cuda_capture_scope,
    is_cuda_stream_capturing,
    supports_flash_attention,
)
from halo.kernels.grouped_mm import grouped_mm_output_replay
from halo.kernels.lowp.frozen_bank import (
    clear_prefetched_frozen_bank,
    evict_persistent_for_headroom,
    frozen_bank_output_replay,
    has_replayed_frozen_bank,
    register_backward_prefetch_cleanup,
    reserve_post_budget_replay_bytes,
    resolve_post_budget_replay_spare_bytes,
    try_prefetch_frozen_banks,
    uses_frozen_bank_output_replay,
)
from halo.kernels.muse_spark import (
    MAX_FUSED_POST_EXPERT_HIDDEN,
    MAX_SINGLE_PASS_NORM,
    build_muse_spark_warmup_units,
    centered_rms_norm,
    centered_rms_norm_lora_da_bwd,
    centered_rms_norm_scale_with_rstd,
    centered_rms_norm_with_res,
    input_scaled_rms_norm,
    input_scaled_rms_norm_residual_gate,
    qk_rms_norm_rope_bthd,
    replay_centered_rms_norm_from_rstd_with_res,
    replay_centered_rms_norm_with_res,
    replay_input_scaled_rms_norm_residual_gate,
    replay_qk_rms_norm_rope_bthd,
    replay_rms_norm_residual_gate_centered_norm,
    replay_rms_norm_residual_gate_centered_norm_from_rstd,
    replay_rms_norm_sigmoid_gate,
    replay_weighted_rms_norm,
    residual_gate_mix,
    rms_norm_residual_gate,
    rms_norm_residual_gate_centered_norm,
    rms_norm_sigmoid_gate,
    rms_norm_sigmoid_gate_bwd_lora_da,
    rms_norm_sigmoid_gate_lora_a,
    weighted_rms_norm_with_rstd,
)
from halo.kernels.selective_log_softmax import build_true_indices_sync_free
from halo.log import warn_once
from halo.models.adaptive_checkpointing import is_adaptive_probe_active, is_subblock_checkpointed
from halo.models.attention.backend_setup import (
    USES_UNPAD_STATS_ATTR,
    WHOLE_BACKBONE_UNPAD_MAX_KEEP_RATIO,
    WHOLE_BACKBONE_UNPAD_MIN_TOKENS,
    gather_unpad_rotary,
    get_unpad_logits_to_keep,
    has_only_unpad_safe_subtree_hooks,
    has_pending_async_unpad_stats,
    is_memoized_all_ones_mask,
    is_packed_unpad_tail_allowed,
    is_unpad_subtree_hooks_verified,
    mark_unpacked_position_ids,
    record_unpad_result,
    reserve_recompute_replay_bytes,
    resolve_direct_flash_call,
    resolve_unpad_stats,
    run_replayed_direct_flash,
    scatter_unpad_hidden,
)
from halo.models.gradient_checkpointing import active_recompute_scope, patch_layer_forward
from halo.models.kernel_warmups import (
    current_warmup_hints,
    register_kernel_warmup_units,
    rotate_units_for_local_rank,
)
from halo.models.recompute_terminal import ReplayLinear, has_only_chaining_safe_hooks, is_plain_replay_linear
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# The forwards transformers ships, before apply_muse_spark_patches replaces them.
_UPSTREAM_RMS_NORM_CLS = modeling_muse_spark.MuseSparkRMSNorm
UPSTREAM_RMS_NORM_FORWARD = _UPSTREAM_RMS_NORM_CLS.forward
UPSTREAM_RESIDUAL_GATE_FORWARD = modeling_muse_spark.MuseSparkResidualGate.forward
UPSTREAM_CENTERED_RMS_NORM_FORWARD = modeling_muse_spark.MuseSparkTextCenteredRMSNorm.forward
UPSTREAM_INPUT_SCALED_RMS_NORM_FORWARD = modeling_muse_spark.MuseSparkTextInputScaledRMSNorm.forward
UPSTREAM_DECODER_LAYER_FORWARD = modeling_muse_spark.MuseSparkTextDecoderLayer.forward
UPSTREAM_ATTENTION_FORWARD = modeling_muse_spark.MuseSparkTextAttention.forward
UPSTREAM_MODEL_FORWARD = modeling_muse_spark.MuseSparkTextModel.forward

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_MAX_QK_HALF_DIM = 1024
_MIN_PLAIN_ATTN_REPLAY_TOKENS = 2048
_FLASH_EXPLICIT_KEYS = frozenset(("is_causal", "sliding_window", "dropout", "softmax_scale", "layer_idx", "head_mask"))
_DIRECT_FLASH_IMPLS = frozenset({"flash_attention_4", "flash_attention_3", "flash_attention_2"})
_PATCHED_ATTR = "_halo_muse_spark_patched"
_MODEL_FORWARD_ATTR = "_halo_muse_spark_model_forward"
_NO_RNG_CKPT_ATTR = "_halo_muse_spark_no_rng_ckpt"
_ROTARY_CACHE_ATTR = "_halo_muse_spark_rotary_cache"
_LATENT_REPLAY_FWD_ATTR = "_halo_muse_spark_latent_replay_fwd"
_EXPECTED_FALLBACK = "off CUDA, empty or misshapen input"
_warned_fallbacks: set[str] = set()
_zero_1_cache: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}
_latent_replay_tls = threading.local()
_in_norm_tls = threading.local()


def _pop_in_norm_src(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Consume input centered-RMSNorm ``(res_2d, norm_w, rstd)`` from TLS if ``x`` matches."""
    nctx = getattr(_in_norm_tls, "ctx", None)
    if (
        nctx is None
        or x.data_ptr() != nctx["norm_ptr"]
        or x._version != nctx["norm_ver"]
        or x.shape != nctx["norm_shape"]
        or x.dtype != nctx["norm_dtype"]
        or x.device != nctx["res_2d"].device
        or not x.is_contiguous()
    ):
        return None
    _in_norm_tls.ctx = None
    return nctx["res_2d"], nctx["w"], nctx["rstd"]


def _cached_zero_1(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (device, dtype)
    z = _zero_1_cache.get(key)
    if z is None:
        z = torch.zeros((1, 1), device=device, dtype=dtype)
        _zero_1_cache[key] = z
    return z


def _resolve_lora_dtype(x: torch.Tensor, adapter_dtype: torch.dtype) -> torch.dtype:
    """Under CUDA autocast, cast the tiny low-rank adapter weights to the autocast dtype so ``addmm_`` stays on Tensor
    Cores without allocating a full ``[T, H]`` fp32 activation buffer."""
    if x.is_cuda and torch.is_autocast_enabled("cuda"):
        ac = torch.get_autocast_dtype("cuda")
        if ac in (torch.bfloat16, torch.float16):
            return ac
    return adapter_dtype


def _supports_fp32_out_mm(device: torch.device, compute_dtype: torch.dtype, target_dtype: torch.dtype) -> bool:
    """Direct FP32 GEMM epilogue on SM80+ CUDA avoids a bf16/fp16 -> fp32 gradient cast per LoRA matrix."""
    return (
        device.type == "cuda"
        and getattr(torch.version, "hip", None) is None
        and target_dtype == torch.float32
        and compute_dtype in (torch.bfloat16, torch.float16)
        and supports_flash_attention()
    )


def _can_alias_cat_dim0(*tensors: torch.Tensor) -> bool:
    if len(tensors) < 2 or torch.compiler.is_compiling():
        return False
    first = tensors[0]
    if not (
        _is_plain_tensor(first)
        and type(first.data) is torch.Tensor
        and first.is_contiguous()
        and first.ndim == 2
        and first.numel() > 0
    ):
        return False
    storage_ptr = first.untyped_storage().data_ptr()
    if storage_ptr == 0:
        return False
    expected_off = first.storage_offset() + first.numel()
    cols = first.shape[1]
    for tensor in tensors[1:]:
        if (
            not (
                _is_plain_tensor(tensor)
                and type(tensor.data) is torch.Tensor
                and tensor.is_contiguous()
                and tensor.ndim == 2
                and tensor.numel() > 0
            )
            or tensor.device != first.device
            or tensor.dtype != first.dtype
            or tensor.shape[1] != cols
            or tensor.untyped_storage().data_ptr() != storage_ptr
            or tensor.storage_offset() != expected_off
        ):
            return False
        expected_off += tensor.numel()
    return True


def _try_alias_cat_dim0_no_grad(*tensors: torch.Tensor) -> torch.Tensor | None:
    if not _can_alias_cat_dim0(*tensors):
        return None
    first = tensors[0]
    total_rows = sum(t.shape[0] for t in tensors)
    with torch.no_grad():
        return torch.empty(0, dtype=first.dtype, device=first.device).set_(
            first.untyped_storage(), first.storage_offset(), (total_rows, first.shape[1]), (first.shape[1], 1)
        )


def _project_qkv_gate_plain_fwd(
    x: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    wv: torch.Tensor,
    wg: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dq, dk, dv = wq.shape[0], wk.shape[0], wv.shape[0]
    w_qkv = _try_alias_cat_dim0_no_grad(wq, wk, wv)
    if w_qkv is not None:
        qkv = F.linear(x, w_qkv)
        del w_qkv
        q_out = qkv[..., :dq]
        k_out = qkv[..., dq : dq + dk]
        # Copy v_out (~8 MiB at T=4096) so FA4/replay never pin dead q/k storage across layers.
        v_out = qkv[..., dq + dk : dq + dk + dv].contiguous()
        g_out = F.linear(x, wg)
        return q_out, k_out, v_out, g_out
    w_qk = _try_alias_cat_dim0_no_grad(wq, wk)
    if w_qk is not None:
        qk = F.linear(x, w_qk)
        del w_qk
        return qk[..., :dq], qk[..., dq : dq + dk], F.linear(x, wv), F.linear(x, wg)
    return F.linear(x, wq), F.linear(x, wk), F.linear(x, wv), F.linear(x, wg)


def _fused_attn_proj_lora_fwd_impl(
    x: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    wv: torch.Tensor,
    wg: torch.Tensor,
    bq: torch.Tensor | None,
    bk: torch.Tensor | None,
    bv: torch.Tensor | None,
    bg: torch.Tensor | None,
    qa: torch.Tensor,
    ka: torch.Tensor,
    va: torch.Tensor,
    ga: torch.Tensor,
    qb: torch.Tensor,
    kb: torch.Tensor,
    vb: torch.Tensor,
    gb: torch.Tensor,
    scales: tuple[float, float, float, float],
):
    x_shape = x.shape
    x_2d = x.reshape(-1, x_shape[-1])
    a_param_dtype = qa.dtype
    compute_dtype = _resolve_lora_dtype(x, a_param_dtype)
    x_lora = x_2d if x_2d.dtype == compute_dtype else x_2d.to(compute_dtype)
    ranks = (qa.shape[0], ka.shape[0], va.shape[0], ga.shape[0])
    if a_param_dtype != compute_dtype:
        a_cat = torch.empty((sum(ranks), qa.shape[1]), device=qa.device, dtype=compute_dtype)
        torch.cat((qa, ka, va, ga), dim=0, out=a_cat)
    else:
        a_cat = torch.cat((qa, ka, va, ga), dim=0)
    h_all = F.linear(x_lora, a_cat)
    h_parts = h_all.split(ranks, dim=-1)

    w_bases = (wq, wk, wv, wg)
    b_bases = (bq, bk, bv, bg)
    b_cast = [b_w if b_w.dtype == compute_dtype else b_w.to(compute_dtype) for b_w in (qb, kb, vb, gb)]
    outs: list[torch.Tensor | None] = [None, None, None, None]
    out_prefix = x_shape[:-1]
    n_rows = x_2d.shape[0]
    use_lora_first = n_rows >= 4096
    zero_1 = _cached_zero_1(x_2d.device, x_2d.dtype) if use_lora_first else None

    if use_lora_first:
        can_qkv = (
            x_2d.is_cuda
            and bq is None
            and bk is None
            and bv is None
            and b_cast[0].dtype == b_cast[1].dtype == b_cast[2].dtype == x_2d.dtype == wq.dtype
        )
        w_qkv = _try_alias_cat_dim0_no_grad(wq, wk, wv) if can_qkv else None
        if w_qkv is not None:
            dq, dk, dv = wq.shape[0], wk.shape[0], wv.shape[0]
            out_qkv = torch.empty((n_rows, dq + dk + dv), device=x_2d.device, dtype=x_2d.dtype)
            col_slices = (out_qkv[:, :dq], out_qkv[:, dq : dq + dk], out_qkv[:, dq + dk :])
            for sl, h_i, b_c, scale_i in zip(col_slices, h_parts[:3], b_cast[:3], scales[:3], strict=True):
                if scale_i == 1.0:
                    torch.mm(h_i, b_c.t(), out=sl)
                else:
                    torch.addmm(zero_1, h_i, b_c.t(), beta=0.0, alpha=scale_i, out=sl)
            out_qkv.addmm_(x_2d, w_qkv.t())
            del w_qkv
            outs[0] = out_qkv[:, :dq].view(*out_prefix, dq)
            outs[1] = out_qkv[:, dq : dq + dk].view(*out_prefix, dk)
            outs[2] = out_qkv[:, dq + dk :].contiguous().view(*out_prefix, dv)
        else:
            can_qk = (
                x_2d.is_cuda
                and bq is None
                and bk is None
                and b_cast[0].dtype == b_cast[1].dtype == x_2d.dtype == wq.dtype
            )
            w_qk = _try_alias_cat_dim0_no_grad(wq, wk) if can_qk else None
            if w_qk is not None:
                dq, dk = wq.shape[0], wk.shape[0]
                out_qk = torch.empty((n_rows, dq + dk), device=x_2d.device, dtype=x_2d.dtype)
                for sl, h_i, b_c, scale_i in zip(
                    (out_qk[:, :dq], out_qk[:, dq:]), h_parts[:2], b_cast[:2], scales[:2], strict=True
                ):
                    if scale_i == 1.0:
                        torch.mm(h_i, b_c.t(), out=sl)
                    else:
                        torch.addmm(zero_1, h_i, b_c.t(), beta=0.0, alpha=scale_i, out=sl)
                out_qk.addmm_(x_2d, w_qk.t())
                del w_qk
                outs[0] = out_qk[:, :dq].view(*out_prefix, dq)
                outs[1] = out_qk[:, dq:].view(*out_prefix, dk)
    else:
        idx = 0
        while idx < 4:
            if b_bases[idx] is None and b_cast[idx].dtype == x_2d.dtype == w_bases[idx].dtype:
                end_idx = idx + 1
                while (
                    end_idx < 4
                    and b_bases[end_idx] is None
                    and b_cast[end_idx].dtype == x_2d.dtype == w_bases[end_idx].dtype
                    and _can_alias_cat_dim0(*w_bases[idx : end_idx + 1])
                ):
                    end_idx += 1
                if end_idx - idx >= 2:
                    w_run = _try_alias_cat_dim0_no_grad(*w_bases[idx:end_idx])
                    if w_run is not None:
                        base_cat = F.linear(x_2d, w_run)
                        del w_run
                        col = 0
                        for j in range(idx, end_idx):
                            d_j = w_bases[j].shape[0]
                            out_j = torch.addmm(
                                base_cat[:, col : col + d_j], h_parts[j], b_cast[j].t(), beta=1.0, alpha=scales[j]
                            )
                            outs[j] = out_j.view(*out_prefix, d_j)
                            col += d_j
                        del base_cat
                        idx = end_idx
                        continue
            idx += 1

    for idx in range(4):
        if outs[idx] is not None:
            continue
        w_base, b_base, h_i, b_c, scale_i = w_bases[idx], b_bases[idx], h_parts[idx], b_cast[idx], scales[idx]
        if use_lora_first and b_base is None and b_c.dtype == x_2d.dtype == w_base.dtype:
            # Start out from write-only low-rank GEMM so the compute-bound base addmm_ epilogue hides the read.
            out_i = (
                torch.mm(h_i, b_c.t())
                if scale_i == 1.0
                else torch.addmm(zero_1, h_i, b_c.t(), beta=0.0, alpha=scale_i)
            )
            out_i.addmm_(x_2d, w_base.t())
        else:
            out_i = F.linear(x_2d, w_base, b_base)
            if b_c.dtype == out_i.dtype:
                out_i.addmm_(h_i, b_c.t(), beta=1.0, alpha=scale_i)
            else:
                out_i = out_i + (F.linear(h_i, b_c) * scale_i).to(out_i.dtype)
        outs[idx] = out_i.view(*out_prefix, w_base.shape[0])
    return (
        (outs[0], outs[1], outs[2], outs[3]),
        x_lora,
        h_all,
        a_cat,
        b_cast,
        x_shape,
        a_param_dtype,
        compute_dtype,
        ranks,
    )


class _FusedAttnProjLoRA(torch.autograd.Function):
    """Fused Q/K/V/gate linear + single-adapter LoRA sharing one ``[4*r, H]`` ``lora_A`` GEMM and in-place ``addmm_``."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        wq: torch.Tensor,
        wk: torch.Tensor,
        wv: torch.Tensor,
        wg: torch.Tensor,
        bq: torch.Tensor | None,
        bk: torch.Tensor | None,
        bv: torch.Tensor | None,
        bg: torch.Tensor | None,
        qa: torch.Tensor,
        ka: torch.Tensor,
        va: torch.Tensor,
        ga: torch.Tensor,
        qb: torch.Tensor,
        kb: torch.Tensor,
        vb: torch.Tensor,
        gb: torch.Tensor,
        scales: tuple[float, float, float, float],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        outs, x_lora, h_all, a_cat, b_cast, x_shape, a_param_dtype, compute_dtype, ranks = (
            _fused_attn_proj_lora_fwd_impl(x, wq, wk, wv, wg, bq, bk, bv, bg, qa, ka, va, ga, qb, kb, vb, gb, scales)
        )
        norm_src = _pop_in_norm_src(x) if (torch.is_grad_enabled() and compute_dtype == x.dtype) else None
        ctx.has_norm_src = norm_src is not None
        ctx.x_nbytes = x_lora.nbytes
        if norm_src is not None:
            res_2d, norm_w, rstd = norm_src
            del x_lora
            ctx.save_for_backward(res_2d, norm_w, rstd, h_all, a_cat, wq, wk, wv, wg, *b_cast)
        else:
            ctx.save_for_backward(x_lora, h_all, a_cat, wq, wk, wv, wg, *b_cast)
        ctx.x_shape = x_shape
        ctx.x_dtype = x.dtype
        ctx.a_param_dtype = a_param_dtype
        ctx.compute_dtype = compute_dtype
        ctx.ranks = ranks
        ctx.scales = scales
        return outs

    @staticmethod
    def backward(ctx, grad_q, grad_k, grad_v, grad_g):
        if ctx.has_norm_src:
            res_2d, norm_w, rstd, h_all, a_cat, wq, wk, wv, wg, qb_c, kb_c, vb_c, gb_c = ctx.saved_tensors
            x_lora = None
        else:
            x_lora, h_all, a_cat, wq, wk, wv, wg, qb_c, kb_c, vb_c, gb_c = ctx.saved_tensors
            res_2d = norm_w = rstd = None
        ranks = ctx.ranks
        scales = ctx.scales
        compute_dtype = ctx.compute_dtype
        a_param_dtype = ctx.a_param_dtype
        base_weights = (wq, wk, wv, wg)
        b_weights = (qb_c, kb_c, vb_c, gb_c)
        raw_grads = (grad_q, grad_k, grad_v, grad_g)
        grads_2d = tuple(
            None if g is None else (g_2d.contiguous() if 0 in (g_2d := g.reshape(-1, w.shape[0])).stride() else g_2d)
            for g, w in zip(raw_grads, base_weights, strict=True)
        )
        grads_lora = tuple(
            None if g is None else (g if g.dtype == compute_dtype else g.to(compute_dtype)) for g in grads_2d
        )

        need_x = ctx.needs_input_grad[0]
        need_a = ctx.needs_input_grad[9:13]
        need_b = ctx.needs_input_grad[13:17]
        need_dh = need_x or any(need_a)
        h_parts = h_all.split(ranks, dim=-1)

        dh_cat = torch.empty_like(h_all) if need_dh else None
        d_bs: list[torch.Tensor | None] = [None, None, None, None]
        any_scaled = any(s != 1.0 for s in scales)
        fp32_out = _supports_fp32_out_mm(h_all.device, compute_dtype, a_param_dtype)
        zero_1 = _cached_zero_1(h_all.device, compute_dtype) if any_scaled else None
        zero_fp32 = _cached_zero_1(h_all.device, torch.float32) if (any_scaled and fp32_out) else None
        offset = 0
        for idx, (g_lora, b_c, h_i, r_i, scale_i) in enumerate(
            zip(grads_lora, b_weights, h_parts, ranks, scales, strict=True)
        ):
            if dh_cat is not None:
                dh_slice = dh_cat[:, offset : offset + r_i]
                if g_lora is None:
                    dh_slice.zero_()
                elif scale_i == 1.0:
                    torch.mm(g_lora, b_c, out=dh_slice)
                else:
                    torch.addmm(zero_1, g_lora, b_c, beta=0.0, alpha=scale_i, out=dh_slice)
            offset += r_i
            if need_b[idx] and g_lora is not None:
                if fp32_out:
                    if scale_i == 1.0:
                        d_b = torch.mm(g_lora.t(), h_i, out_dtype=torch.float32)
                    else:
                        d_b = torch.addmm(zero_fp32, g_lora.t(), h_i, beta=0.0, alpha=scale_i, out_dtype=torch.float32)
                    d_bs[idx] = d_b
                else:
                    if scale_i == 1.0:
                        d_b = torch.mm(g_lora.t(), h_i)
                    else:
                        d_b = torch.addmm(zero_1, g_lora.t(), h_i, beta=0.0, alpha=scale_i)
                    d_bs[idx] = d_b if d_b.dtype == a_param_dtype else d_b.to(a_param_dtype)

        d_as: list[torch.Tensor | None] = [None, None, None, None]
        if any(need_a) and dh_cat is not None:
            if ctx.has_norm_src:
                d_a_all = centered_rms_norm_lora_da_bwd(
                    res_2d, norm_w, rstd, dh_cat, a_param_dtype=a_param_dtype, add_in_weight_dtype=True
                )
            else:
                d_a_all = (
                    torch.mm(dh_cat.t(), x_lora, out_dtype=torch.float32) if fp32_out else torch.mm(dh_cat.t(), x_lora)
                )
            d_a_parts = d_a_all.split(ranks, dim=0)
            for idx, req in enumerate(need_a):
                if req:
                    part = d_a_parts[idx]
                    d_as[idx] = part if part.dtype == a_param_dtype else part.to(a_param_dtype)

        d_x = None
        if need_x:
            # At T >= 4k, starting d_x from the bandwidth-bound LoRA GEMM (write-only) hides the d_x read inside the
            # compute-bound base-weight addmm_ epilogues.
            lora_first = dh_cat is not None and h_all.shape[0] >= 4096 and compute_dtype == ctx.x_dtype
            if lora_first:
                d_x = torch.mm(dh_cat, a_cat)
            fused_kv = False
            if (
                len(grads_2d) >= 3
                and grads_2d[1] is not None
                and grads_2d[2] is not None
                and grads_2d[1].dtype == grads_2d[2].dtype
                and base_weights[1].dtype == base_weights[2].dtype == grads_2d[1].dtype
                and base_weights[1].shape[1] == base_weights[2].shape[1]
                and 2 * (base_weights[1].shape[0] + base_weights[2].shape[0]) <= base_weights[1].shape[1]
            ):
                w_kv = _try_alias_cat_dim0_no_grad(base_weights[1], base_weights[2])
                # LoRA backward has no dW_kv reuse; only pay torch.cat(wk, wv) + torch.cat(gk, gv) when x dominates.
                if w_kv is None and ctx.x_nbytes >= 3 * (base_weights[1].nbytes + base_weights[2].nbytes):
                    w_kv = torch.cat((base_weights[1], base_weights[2]), dim=0)
                if w_kv is not None:
                    g_kv = torch.cat((grads_2d[1], grads_2d[2]), dim=1)
                    if d_x is None:
                        d_x = torch.mm(g_kv, w_kv)
                    elif d_x.dtype == g_kv.dtype:
                        d_x.addmm_(g_kv, w_kv)
                    else:
                        d_x.add_(torch.mm(g_kv, w_kv).to(d_x.dtype))
                    fused_kv = True
            for idx, (g_i, w_i) in enumerate(zip(grads_2d, base_weights, strict=True)):
                if g_i is None or (fused_kv and idx in (1, 2)):
                    continue
                w_m = w_i if w_i.dtype == g_i.dtype else w_i.to(g_i.dtype)
                if d_x is None:
                    d_x = torch.mm(g_i, w_m)
                elif d_x.dtype == g_i.dtype:
                    d_x.addmm_(g_i, w_m)
                else:
                    d_x.add_(torch.mm(g_i, w_m).to(d_x.dtype))
            if dh_cat is not None and not lora_first:
                if d_x is None:
                    d_x = torch.mm(dh_cat, a_cat).to(ctx.x_dtype)
                elif compute_dtype == d_x.dtype:
                    d_x.addmm_(dh_cat, a_cat)
                else:
                    d_x.add_(torch.mm(dh_cat, a_cat).to(d_x.dtype))
            if d_x is not None:
                if d_x.dtype != ctx.x_dtype:
                    d_x = d_x.to(ctx.x_dtype)
                d_x = d_x.view(ctx.x_shape)

        return (
            d_x,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            d_as[0],
            d_as[1],
            d_as[2],
            d_as[3],
            d_bs[0],
            d_bs[1],
            d_bs[2],
            d_bs[3],
            None,
        )


class _ReplayAttnProjLoRA(torch.autograd.Function):
    """Pass-2 zero-GEMM replay for :class:`_FusedAttnProjLoRA` paired with :func:`replay_qk_rms_norm_rope_bthd`
    (2-byte expanded Q/K stubs + Pass-1 ``(h_all, v_raw, gate_logits)``; exact backward on live weights)."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        wq: torch.Tensor,
        wk: torch.Tensor,
        wv: torch.Tensor,
        wg: torch.Tensor,
        bq: torch.Tensor | None,
        bk: torch.Tensor | None,
        bv: torch.Tensor | None,
        bg: torch.Tensor | None,
        qa: torch.Tensor,
        ka: torch.Tensor,
        va: torch.Tensor,
        ga: torch.Tensor,
        qb: torch.Tensor,
        kb: torch.Tensor,
        vb: torch.Tensor,
        gb: torch.Tensor,
        scales: tuple[float, float, float, float],
        saved_h_all: torch.Tensor,
        saved_v: torch.Tensor,
        saved_g: torch.Tensor,
        q_stub_shape: tuple[int, ...],
        k_stub_shape: tuple[int, ...],
        saved_a_cat: torch.Tensor | None = None,
        saved_b_cast: tuple[torch.Tensor | None, ...] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x_shape = x.shape
        x_2d = x.reshape(-1, x_shape[-1])
        a_param_dtype = qa.dtype
        compute_dtype = _resolve_lora_dtype(x, a_param_dtype)
        norm_src = _pop_in_norm_src(x) if (torch.is_grad_enabled() and compute_dtype == x.dtype) else None
        x_lora = None if norm_src is not None else (x_2d if x_2d.dtype == compute_dtype else x_2d.to(compute_dtype))
        ranks = (qa.shape[0], ka.shape[0], va.shape[0], ga.shape[0])
        if saved_a_cat is not None:
            a_cat = saved_a_cat
            if x.is_cuda:
                a_cat.record_stream(torch.cuda.current_stream(x.device))
        elif a_param_dtype != compute_dtype:
            a_cat = torch.empty((sum(ranks), qa.shape[1]), device=qa.device, dtype=compute_dtype)
            torch.cat((qa, ka, va, ga), dim=0, out=a_cat)
        else:
            a_cat = torch.cat((qa, ka, va, ga), dim=0)
        raw_bs = (qb, kb, vb, gb)
        if saved_b_cast is not None:
            cur_stream = torch.cuda.current_stream(x.device) if x.is_cuda else None
            b_cast_list: list[torch.Tensor] = []
            for b_w, b_s in zip(raw_bs, saved_b_cast, strict=True):
                if b_s is not None:
                    if cur_stream is not None:
                        b_s.record_stream(cur_stream)
                    b_cast_list.append(b_s)
                else:
                    b_cast_list.append(b_w if b_w.dtype == compute_dtype else b_w.to(compute_dtype))
            b_cast = tuple(b_cast_list)
        else:
            b_cast = tuple(b_w if b_w.dtype == compute_dtype else b_w.to(compute_dtype) for b_w in raw_bs)
        ctx.has_norm_src = norm_src is not None
        ctx.x_nbytes = x_2d.nbytes
        if norm_src is not None:
            res_2d, norm_w, rstd = norm_src
            ctx.save_for_backward(res_2d, norm_w, rstd, saved_h_all.detach(), a_cat, wq, wk, wv, wg, *b_cast)
        else:
            ctx.save_for_backward(x_lora, saved_h_all.detach(), a_cat, wq, wk, wv, wg, *b_cast)
        ctx.x_shape = x_shape
        ctx.x_dtype = x.dtype
        ctx.a_param_dtype = a_param_dtype
        ctx.compute_dtype = compute_dtype
        ctx.ranks = ranks
        ctx.scales = scales
        zero = _cached_zero_1(x.device, x.dtype).view(1)
        q_stub = zero.expand(q_stub_shape)
        k_stub = zero.expand(k_stub_shape)
        v_out = saved_v.detach()
        g_out = saved_g.detach()
        return q_stub, k_stub, v_out.view_as(v_out), g_out.view_as(g_out)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_q, grad_k, grad_v, grad_g):
        return (
            *_FusedAttnProjLoRA.backward(ctx, grad_q, grad_k, grad_v, grad_g),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


class _FusedAttnProjPlain(torch.autograd.Function):
    """Fused Full-SFT Q/K/V/gate linear sharing one in-place ``dx_2d.addmm_`` chain and back-to-back L2-hot ``dW``."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        wq: torch.Tensor,
        wk: torch.Tensor,
        wv: torch.Tensor,
        wg: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        norm_src = _pop_in_norm_src(x) if torch.is_grad_enabled() else None
        ctx.set_materialize_grads(False)
        ctx.has_norm_src = norm_src is not None
        ctx.x_shape = x.shape
        ctx.x_dtype = x.dtype
        ctx.x_nbytes = x.nbytes
        ctx.x_numel = x.numel()
        if norm_src is not None:
            res_2d, norm_w, rstd = norm_src
            ctx.save_for_backward(res_2d, norm_w, rstd, wq, wk, wv, wg)
        else:
            ctx.save_for_backward(x, wq, wk, wv, wg)
        with torch.amp.autocast(x.device.type, enabled=False):
            return _project_qkv_gate_plain_fwd(x, wq, wk, wv, wg)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_q, grad_k, grad_v, grad_g):
        if ctx.has_norm_src:
            res_2d, norm_w, rstd, wq, wk, wv, wg = ctx.saved_tensors
            x = None
        else:
            x, wq, wk, wv, wg = ctx.saved_tensors
            res_2d = norm_w = rstd = None
        need_x = ctx.needs_input_grad[0]
        need_ws = ctx.needs_input_grad[1:5]
        weights = (wq, wk, wv, wg)
        if ctx.x_numel == 0:
            return (
                torch.empty(ctx.x_shape, device=wq.device, dtype=ctx.x_dtype) if need_x else None,
                *(torch.zeros_like(w) if req else None for w, req in zip(weights, need_ws, strict=True)),
            )
        raw_grads = (grad_q, grad_k, grad_v, grad_g)
        grads_2d: list[torch.Tensor | None] = [None, None, None, None]
        dx_2d: torch.Tensor | None = None
        with torch.amp.autocast(wq.device.type, enabled=False):
            for idx, (grad, w) in enumerate(zip(raw_grads, weights, strict=True)):
                if grad is None or not (need_x or need_ws[idx]):
                    continue
                g = grad if grad.dtype == ctx.x_dtype else grad.to(ctx.x_dtype)
                g_2d = g.reshape(-1, w.shape[0])
                if 0 in g_2d.stride():
                    g_2d = g_2d.contiguous()
                grads_2d[idx] = g_2d
            d_ws: list[torch.Tensor | None] = [None, None, None, None]
            x_2d: torch.Tensor | None = None
            if any(req and g is not None for req, g in zip(need_ws, grads_2d, strict=True)):
                if ctx.has_norm_src:
                    x_2d = centered_rms_norm_scale_with_rstd(res_2d, norm_w, rstd, add_in_weight_dtype=True)
                else:
                    assert x is not None
                    x_2d = x.reshape(-1, x.shape[-1])
                    if 0 in x_2d.stride():
                        x_2d = x_2d.contiguous()
            kv_pair_small = (
                grads_2d[1] is not None
                and grads_2d[2] is not None
                and wk.dtype == wv.dtype == ctx.x_dtype
                and wk.shape[1] == wv.shape[1]
                and 2 * (wk.shape[0] + wv.shape[0]) <= wk.shape[1]
            )
            w_kv: torch.Tensor | None = None
            if kv_pair_small and need_x:
                w_kv = _try_alias_cat_dim0_no_grad(wk, wv)
                if w_kv is None and ctx.x_nbytes >= 2 * (wk.nbytes + wv.nbytes):
                    w_kv = torch.cat((wk, wv), dim=0)
            fuse_dw_kv = kv_pair_small and need_ws[1] and need_ws[2] and x_2d is not None
            g_kv: torch.Tensor | None = None
            if w_kv is not None or (
                fuse_dw_kv
                and grads_2d[1] is not None
                and grads_2d[2] is not None
                and ctx.x_nbytes >= 2 * (grads_2d[1].nbytes + grads_2d[2].nbytes)
            ):
                assert grads_2d[1] is not None and grads_2d[2] is not None
                g_kv = torch.cat((grads_2d[1], grads_2d[2]), dim=1)
            if need_x:
                if g_kv is not None and w_kv is not None:
                    dx_2d = torch.mm(g_kv, w_kv)
                for idx, (g_2d, w) in enumerate(zip(grads_2d, weights, strict=True)):
                    if g_2d is None or (g_kv is not None and w_kv is not None and idx in (1, 2)):
                        continue
                    if dx_2d is None:
                        dx_2d = torch.mm(g_2d, w)
                    else:
                        dx_2d.addmm_(g_2d, w)
            if x_2d is not None:
                if fuse_dw_kv and g_kv is not None:
                    dw_kv = torch.mm(g_kv.t(), x_2d)
                    d_ws[1], d_ws[2] = dw_kv.split((wk.shape[0], wv.shape[0]), dim=0)
                for idx, (g_2d, req) in enumerate(zip(grads_2d, need_ws, strict=True)):
                    if req and g_2d is not None and not (fuse_dw_kv and g_kv is not None and idx in (1, 2)):
                        d_ws[idx] = torch.mm(g_2d.t(), x_2d)
                if ctx.has_norm_src:
                    del x_2d
        return (None if dx_2d is None else dx_2d.view(ctx.x_shape), d_ws[0], d_ws[1], d_ws[2], d_ws[3])


class _ReplayAttnProjPlain(torch.autograd.Function):
    """Pass-2 zero-GEMM replay for :class:`_FusedAttnProjPlain` paired with :func:`replay_qk_rms_norm_rope_bthd`."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        wq: torch.Tensor,
        wk: torch.Tensor,
        wv: torch.Tensor,
        wg: torch.Tensor,
        saved_v: torch.Tensor,
        saved_g: torch.Tensor,
        q_stub_shape: tuple[int, ...],
        k_stub_shape: tuple[int, ...],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        norm_src = _pop_in_norm_src(x) if torch.is_grad_enabled() else None
        ctx.set_materialize_grads(False)
        ctx.has_norm_src = norm_src is not None
        ctx.x_shape = x.shape
        ctx.x_dtype = x.dtype
        ctx.x_nbytes = x.nbytes
        ctx.x_numel = x.numel()
        if norm_src is not None:
            res_2d, norm_w, rstd = norm_src
            ctx.save_for_backward(res_2d, norm_w, rstd, wq, wk, wv, wg)
        else:
            ctx.save_for_backward(x, wq, wk, wv, wg)
        zero = _cached_zero_1(x.device, x.dtype).view(1)
        q_stub = zero.expand(q_stub_shape)
        k_stub = zero.expand(k_stub_shape)
        v_out = saved_v.detach()
        g_out = saved_g.detach()
        if x.is_cuda:
            stream = torch.cuda.current_stream(x.device)
            v_out.record_stream(stream)
            g_out.record_stream(stream)
        return q_stub, k_stub, v_out.view_as(v_out), g_out.view_as(g_out)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_q, grad_k, grad_v, grad_g):
        return (*_FusedAttnProjPlain.backward(ctx, grad_q, grad_k, grad_v, grad_g), None, None, None, None)


def _fused_single_proj_lora_fwd_impl(
    x: torch.Tensor,
    w_base: torch.Tensor,
    b_base: torch.Tensor | None,
    a_w: torch.Tensor,
    b_w: torch.Tensor,
    scale: float,
    precomputed_h: torch.Tensor | None = None,
    precomputed_a_c: torch.Tensor | None = None,
):
    x_shape = x.shape
    x_2d = x.reshape(-1, x_shape[-1])
    a_param_dtype = a_w.dtype
    compute_dtype = _resolve_lora_dtype(x, a_param_dtype)
    x_lora = x_2d if x_2d.dtype == compute_dtype else x_2d.to(compute_dtype)
    if precomputed_a_c is not None:
        a_c = precomputed_a_c
    elif precomputed_h is not None and not torch.is_grad_enabled():
        a_c = a_w
    else:
        a_c = a_w if a_w.dtype == compute_dtype else a_w.to(compute_dtype)
    b_c = b_w if b_w.dtype == compute_dtype else b_w.to(compute_dtype)
    h = precomputed_h if precomputed_h is not None else F.linear(x_lora, a_c)
    if b_base is None and x_2d.shape[0] >= 4096 and b_c.dtype == x_2d.dtype == w_base.dtype:
        if scale == 1.0:
            out = torch.mm(h, b_c.t())
        else:
            out = torch.addmm(_cached_zero_1(x_2d.device, x_2d.dtype), h, b_c.t(), beta=0.0, alpha=scale)
        out.addmm_(x_2d, w_base.t())
    else:
        out = F.linear(x_2d, w_base, b_base)
        if b_c.dtype == out.dtype:
            out.addmm_(h, b_c.t(), beta=1.0, alpha=scale)
        else:
            out = out + (F.linear(h, b_c) * scale).to(out.dtype)
    return out.view(*x_shape[:-1], w_base.shape[0]), x_lora, h, a_c, b_c, x_shape, a_param_dtype, compute_dtype


class _FusedSingleProjLoRA(torch.autograd.Function):
    """Fused single linear + LoRA (``o_proj``) using in-place ``addmm_`` in forward and backward with zero extra
    ``[T, H]`` buffers."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_base: torch.Tensor,
        b_base: torch.Tensor | None,
        a_w: torch.Tensor,
        b_w: torch.Tensor,
        scale: float,
        precomputed_h: torch.Tensor | None = None,
        precomputed_a_c: torch.Tensor | None = None,
    ) -> torch.Tensor:
        out, x_lora, h, a_c, b_c, x_shape, a_param_dtype, compute_dtype = _fused_single_proj_lora_fwd_impl(
            x, w_base, b_base, a_w, b_w, scale, precomputed_h, precomputed_a_c
        )
        ctx.save_for_backward(x_lora, h, w_base, a_c, b_c)
        ctx.x_shape = x_shape
        ctx.x_dtype = x.dtype
        ctx.a_param_dtype = a_param_dtype
        ctx.compute_dtype = compute_dtype
        ctx.scale = scale
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_lora, h, w_base, a_c, b_c = ctx.saved_tensors
        compute_dtype = ctx.compute_dtype
        a_param_dtype = ctx.a_param_dtype
        scale = ctx.scale
        g_2d = grad_out.reshape(-1, w_base.shape[0])
        if 0 in g_2d.stride():
            g_2d = g_2d.contiguous()
        g_lora = g_2d if g_2d.dtype == compute_dtype else g_2d.to(compute_dtype)
        need_x = ctx.needs_input_grad[0]
        need_a = ctx.needs_input_grad[3]
        need_b = ctx.needs_input_grad[4]

        fp32_out = _supports_fp32_out_mm(g_lora.device, compute_dtype, a_param_dtype)
        zero_1 = _cached_zero_1(g_lora.device, g_lora.dtype) if scale != 1.0 else None
        zero_fp32 = _cached_zero_1(g_lora.device, torch.float32) if (scale != 1.0 and fp32_out) else None
        dh = None
        if need_x or need_a:
            dh = torch.mm(g_lora, b_c) if scale == 1.0 else torch.addmm(zero_1, g_lora, b_c, beta=0.0, alpha=scale)

        d_b = None
        if need_b:
            if fp32_out:
                if scale == 1.0:
                    d_b = torch.mm(g_lora.t(), h, out_dtype=torch.float32)
                else:
                    d_b = torch.addmm(zero_fp32, g_lora.t(), h, beta=0.0, alpha=scale, out_dtype=torch.float32)
            else:
                if scale == 1.0:
                    d_b = torch.mm(g_lora.t(), h)
                else:
                    d_b = torch.addmm(zero_1, g_lora.t(), h, beta=0.0, alpha=scale)
                if d_b.dtype != a_param_dtype:
                    d_b = d_b.to(a_param_dtype)

        d_a = None
        if need_a and dh is not None:
            if fp32_out:
                d_a = torch.mm(dh.t(), x_lora, out_dtype=torch.float32)
            else:
                d_a = torch.mm(dh.t(), x_lora)
                if d_a.dtype != a_param_dtype:
                    d_a = d_a.to(a_param_dtype)

        d_x = None
        if need_x:
            w_m = w_base if w_base.dtype == g_2d.dtype else w_base.to(g_2d.dtype)
            if dh is not None and g_2d.shape[0] >= 4096 and compute_dtype == g_2d.dtype == ctx.x_dtype:
                d_x = torch.mm(dh, a_c)
                d_x.addmm_(g_2d, w_m)
            else:
                d_x = torch.mm(g_2d, w_m)
                if dh is not None:
                    if compute_dtype == d_x.dtype:
                        d_x.addmm_(dh, a_c)
                    else:
                        d_x.add_(torch.mm(dh, a_c).to(d_x.dtype))
            if d_x.dtype != ctx.x_dtype:
                d_x = d_x.to(ctx.x_dtype)
            d_x = d_x.view(ctx.x_shape)

        return d_x, None, None, d_a, d_b, None, None, None


class _ReplaySingleProjLoRA(torch.autograd.Function):
    """Pass-2 zero-GEMM replay for :class:`_FusedSingleProjLoRA` reusing Pass-1 ``(h, out)`` against live weights."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_base: torch.Tensor,
        b_base: torch.Tensor | None,
        a_w: torch.Tensor,
        b_w: torch.Tensor,
        scale: float,
        precomputed_h: torch.Tensor,
        precomputed_a_c: torch.Tensor | None,
        saved_out: torch.Tensor,
        precomputed_b_c: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x_shape = x.shape
        x_2d = x.reshape(-1, x_shape[-1])
        a_param_dtype = a_w.dtype
        compute_dtype = _resolve_lora_dtype(x, a_param_dtype)
        x_lora = x_2d if x_2d.dtype == compute_dtype else x_2d.to(compute_dtype)
        a_c = (
            precomputed_a_c
            if precomputed_a_c is not None
            else (a_w if a_w.dtype == compute_dtype else a_w.to(compute_dtype))
        )
        b_c = (
            precomputed_b_c
            if precomputed_b_c is not None
            else (b_w if b_w.dtype == compute_dtype else b_w.to(compute_dtype))
        )
        if x.is_cuda:
            cur_stream = torch.cuda.current_stream(x.device)
            if precomputed_a_c is not None:
                a_c.record_stream(cur_stream)
            if precomputed_b_c is not None:
                b_c.record_stream(cur_stream)
        ctx.save_for_backward(x_lora, precomputed_h.detach(), w_base, a_c, b_c)
        ctx.x_shape = x_shape
        ctx.x_dtype = x.dtype
        ctx.a_param_dtype = a_param_dtype
        ctx.compute_dtype = compute_dtype
        ctx.scale = scale
        out = saved_out.detach()
        return out.view_as(out)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        return (*_FusedSingleProjLoRA.backward(ctx, grad_out), None, None)


def _fused_o_norm_gate_proj_lora_bwd(ctx, grad_out: torch.Tensor):
    x_2d, g_2d, rstd, h_o, w_base, a_c, b_c = ctx.saved_tensors
    compute_dtype = ctx.compute_dtype
    a_param_dtype = ctx.a_param_dtype
    scale = ctx.scale
    g_2d_out = grad_out.reshape(-1, w_base.shape[0])
    if 0 in g_2d_out.stride():
        g_2d_out = g_2d_out.contiguous()
    g_lora = g_2d_out if g_2d_out.dtype == compute_dtype else g_2d_out.to(compute_dtype)
    need_x, need_gate, _, _, need_a, need_b = ctx.needs_input_grad[:6]

    fp32_out = _supports_fp32_out_mm(g_lora.device, compute_dtype, a_param_dtype)
    zero_1 = _cached_zero_1(g_lora.device, g_lora.dtype) if scale != 1.0 else None
    zero_fp32 = _cached_zero_1(g_lora.device, torch.float32) if (scale != 1.0 and fp32_out) else None

    dh = None
    if need_x or need_gate or need_a:
        dh = torch.mm(g_lora, b_c) if scale == 1.0 else torch.addmm(zero_1, g_lora, b_c, beta=0.0, alpha=scale)

    d_b = None
    if need_b:
        if fp32_out:
            if scale == 1.0:
                d_b = torch.mm(g_lora.t(), h_o, out_dtype=torch.float32)
            else:
                d_b = torch.addmm(zero_fp32, g_lora.t(), h_o, beta=0.0, alpha=scale, out_dtype=torch.float32)
        else:
            if scale == 1.0:
                d_b = torch.mm(g_lora.t(), h_o)
            else:
                d_b = torch.addmm(zero_1, g_lora.t(), h_o, beta=0.0, alpha=scale)
            if d_b.dtype != a_param_dtype:
                d_b = d_b.to(a_param_dtype)

    d_gated = None
    if need_x or need_gate:
        w_m = w_base if w_base.dtype == g_2d_out.dtype else w_base.to(g_2d_out.dtype)
        if dh is not None and g_2d_out.shape[0] >= 4096 and compute_dtype == g_2d_out.dtype == ctx.x_dtype:
            d_gated = torch.mm(dh, a_c)
            d_gated.addmm_(g_2d_out, w_m)
        else:
            d_gated = torch.mm(g_2d_out, w_m)
            if dh is not None:
                if compute_dtype == d_gated.dtype:
                    d_gated.addmm_(dh, a_c)
                else:
                    d_gated.add_(torch.mm(dh, a_c).to(d_gated.dtype))
        if d_gated.dtype != ctx.x_dtype:
            d_gated = d_gated.to(ctx.x_dtype)

    d_x, d_gate, d_a = rms_norm_sigmoid_gate_bwd_lora_da(
        d_gated,
        x_2d,
        g_2d,
        rstd,
        dh,
        n_heads=ctx.n_heads,
        head_dim=ctx.head_dim,
        write_x=need_x,
        write_gate=need_gate,
        write_da=need_a,
        a_param_dtype=a_param_dtype,
        rank=a_c.shape[0],
        rstd_head_major=True,
    )
    return (
        d_x.view(ctx.orig_shape) if d_x is not None else None,
        d_gate.view(ctx.gate_shape) if d_gate is not None else None,
        None,
        None,
        d_a,
        d_b,
    )


class _FusedONormGateProjLoRA(torch.autograd.Function):
    """Fused ``o_norm + sigmoid(gate) + o_proj`` LoRA dropping ``saved_gated`` by recomputing it in backward."""

    @staticmethod
    def forward(
        ctx,
        attn_output: torch.Tensor,
        gate_logits: torch.Tensor,
        w_base: torch.Tensor,
        b_base: torch.Tensor | None,
        a_w: torch.Tensor,
        b_w: torch.Tensor,
        scale: float,
        eps: float,
        input_shape: tuple[int, ...],
    ) -> torch.Tensor:
        a_param_dtype = a_w.dtype
        compute_dtype = _resolve_lora_dtype(attn_output, a_param_dtype)
        a_c = a_w if a_w.dtype == compute_dtype else a_w.to(compute_dtype)
        rstd_box: dict[str, torch.Tensor] = {}
        gated, h_o = rms_norm_sigmoid_gate_lora_a(
            attn_output, gate_logits, a_c, eps, rstd_slot=rstd_box, rstd_head_major=True
        )
        out, _, _, a_c_used, b_c_used, *_ = _fused_single_proj_lora_fwd_impl(
            gated.reshape(*input_shape, -1), w_base, b_base, a_w, b_w, scale, h_o, a_c
        )
        del gated
        n_heads = attn_output.shape[-2]
        head_dim = attn_output.shape[-1]
        hidden = n_heads * head_dim
        x_2d = attn_output.reshape(-1, hidden).contiguous()
        g_2d = gate_logits.reshape(-1, hidden).contiguous()
        ctx.save_for_backward(x_2d, g_2d, rstd_box["rstd"], h_o, w_base, a_c_used, b_c_used)
        ctx.orig_shape = attn_output.shape
        ctx.gate_shape = gate_logits.shape
        ctx.x_dtype = attn_output.dtype
        ctx.a_param_dtype = a_param_dtype
        ctx.compute_dtype = compute_dtype
        ctx.scale = scale
        ctx.n_heads = n_heads
        ctx.head_dim = head_dim
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        return (*_fused_o_norm_gate_proj_lora_bwd(ctx, grad_out), None, None, None)


class _ReplayONormGateProjLoRA(torch.autograd.Function):
    """Pass-2 zero-GEMM replay for :class:`_FusedONormGateProjLoRA` without stashing ``gated``."""

    @staticmethod
    def forward(
        ctx,
        attn_output: torch.Tensor,
        gate_logits: torch.Tensor,
        w_base: torch.Tensor,
        b_base: torch.Tensor | None,
        a_w: torch.Tensor,
        b_w: torch.Tensor,
        scale: float,
        saved_h_o: torch.Tensor,
        saved_rstd: torch.Tensor,
        saved_out: torch.Tensor,
        reused_a_c: torch.Tensor | None,
        reused_b_c: torch.Tensor | None,
    ) -> torch.Tensor:
        a_param_dtype = a_w.dtype
        compute_dtype = _resolve_lora_dtype(attn_output, a_param_dtype)
        a_c = reused_a_c if reused_a_c is not None else (a_w if a_w.dtype == compute_dtype else a_w.to(compute_dtype))
        b_c = reused_b_c if reused_b_c is not None else (b_w if b_w.dtype == compute_dtype else b_w.to(compute_dtype))
        if attn_output.is_cuda:
            cur_stream = torch.cuda.current_stream(attn_output.device)
            saved_h_o.record_stream(cur_stream)
            saved_rstd.record_stream(cur_stream)
            saved_out.record_stream(cur_stream)
            if reused_a_c is not None:
                a_c.record_stream(cur_stream)
            if reused_b_c is not None:
                b_c.record_stream(cur_stream)
        n_heads = attn_output.shape[-2]
        head_dim = attn_output.shape[-1]
        hidden = n_heads * head_dim
        x_2d = attn_output.reshape(-1, hidden).contiguous()
        g_2d = gate_logits.reshape(-1, hidden).contiguous()
        ctx.save_for_backward(x_2d, g_2d, saved_rstd.detach(), saved_h_o.detach(), w_base, a_c, b_c)
        ctx.orig_shape = attn_output.shape
        ctx.gate_shape = gate_logits.shape
        ctx.x_dtype = attn_output.dtype
        ctx.a_param_dtype = a_param_dtype
        ctx.compute_dtype = compute_dtype
        ctx.scale = scale
        ctx.n_heads = n_heads
        ctx.head_dim = head_dim
        out = saved_out.detach()
        return out.view_as(out)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        return (*_fused_o_norm_gate_proj_lora_bwd(ctx, grad_out), None, None, None, None, None, None)


def uses_muse_spark_kernels() -> bool:
    """Read per call so tests and A/B runs toggle without reinstalling."""
    return env_flag("HALO_MUSE_SPARK_KERNELS", True)


def _log_fallback(reason: str) -> None:
    if reason != _EXPECTED_FALLBACK and is_global_main_process():
        warn_once(
            logger,
            _warned_fallbacks,
            reason,
            "Muse Spark fused kernels fall back to eager where a module has %s.",
            reason,
        )


def _has_hooks(module: nn.Module) -> bool:
    return bool(
        module._forward_hooks or module._forward_pre_hooks or module._backward_hooks or module._backward_pre_hooks
    )


def _has_non_fsdp_hooks(module: nn.Module) -> bool:
    """Allow FSDP2's inert post-forward hook on lockstep-unsharded frozen ``base_layer`` modules while rejecting any
    user, profiler or pre-forward/backward hook."""
    if module._forward_pre_hooks or module._backward_hooks or module._backward_pre_hooks:
        return True
    fwd_hooks = module._forward_hooks
    if not fwd_hooks:
        return False
    return any(not getattr(hook, "__module__", "").startswith("torch.distributed.fsdp") for hook in fwd_hooks.values())


def _is_plain_tensor(tensor: torch.Tensor) -> bool:
    """Exact Parameter or Tensor check without importing ``torch.distributed``, rejecting sharded DTensors."""
    return type(tensor) in (nn.Parameter, torch.Tensor) and not hasattr(tensor, "_local_tensor")


def _norm_unfusable_reason(module: nn.Module, x: torch.Tensor) -> str | None:
    if _has_hooks(module):
        return "forward or backward hooks on a norm module"
    weight = module.weight
    if not _is_plain_tensor(weight):
        return "non-plain norm weight tensor (such as a sharded DTensor)"
    if not x.is_cuda or x.numel() == 0 or x.shape[-1] != weight.numel():
        return _EXPECTED_FALLBACK
    if x.dtype not in _SUPPORTED_DTYPES or weight.dtype not in _SUPPORTED_DTYPES:
        return f"unsupported norm dtypes ({x.dtype}, {weight.dtype})"
    return None


def _residual_gate_unfusable_reason(
    module: nn.Module, residual: torch.Tensor, hidden_states: torch.Tensor
) -> str | None:
    if _has_hooks(module):
        return "forward or backward hooks on a residual gate"
    gate = module.gate
    if not _is_plain_tensor(gate):
        return "non-plain residual gate tensor (such as a sharded DTensor)"
    if (
        not residual.is_cuda
        or not hidden_states.is_cuda
        or residual.numel() == 0
        or residual.shape != hidden_states.shape
        or residual.shape[-1] != gate.numel()
    ):
        return _EXPECTED_FALLBACK
    if (
        residual.dtype not in _SUPPORTED_DTYPES
        or hidden_states.dtype not in _SUPPORTED_DTYPES
        or gate.dtype not in _SUPPORTED_DTYPES
    ):
        return f"unsupported residual-gate dtypes ({residual.dtype}, {hidden_states.dtype}, {gate.dtype})"
    return None


def _is_norm_fusable(module: nn.Module, x: torch.Tensor, *, check_env: bool = True) -> bool:
    if check_env and not uses_muse_spark_kernels():
        return False
    reason = _norm_unfusable_reason(module, x)
    if reason is None:
        return True
    _log_fallback(reason)
    return False


def _is_residual_gate_fusable(
    module: nn.Module, residual: torch.Tensor, hidden_states: torch.Tensor, *, check_env: bool = True
) -> bool:
    if check_env and not uses_muse_spark_kernels():
        return False
    reason = _residual_gate_unfusable_reason(module, residual, hidden_states)
    if reason is None:
        return True
    _log_fallback(reason)
    return False


def _is_weightless_norm_fusable(module: nn.Module, x: torch.Tensor) -> bool:
    return (
        not getattr(module, "with_scale", True)
        and not _has_hooks(module)
        and x.is_cuda
        and x.numel() > 0
        and x.dtype in _SUPPORTED_DTYPES
    )


def _can_fuse_attn_residual(
    layer: nn.Module, residual: torch.Tensor, hidden_states: torch.Tensor, *, check_env: bool = True
) -> bool:
    return (
        type(layer.post_attention_residual_gate).forward is _residual_gate_forward
        and _is_weightless_norm_fusable(layer.post_attention_layernorm, hidden_states)
        and _is_residual_gate_fusable(layer.post_attention_residual_gate, residual, hidden_states, check_env=check_env)
    )


def _can_fuse_attn_residual_pre_ffn(
    layer: nn.Module, residual: torch.Tensor, hidden_states: torch.Tensor, *, check_env: bool = True
) -> bool:
    return (
        _can_fuse_attn_residual(layer, residual, hidden_states, check_env=check_env)
        and layer.post_attention_residual_gate.gate.numel() <= MAX_SINGLE_PASS_NORM
        and type(layer.pre_feedforward_layernorm).forward is _centered_rms_norm_forward
        and _is_norm_fusable(layer.pre_feedforward_layernorm, residual, check_env=check_env)
    )


def _can_fuse_ffn_residual(
    layer: nn.Module, residual: torch.Tensor, hidden_states: torch.Tensor, *, check_env: bool = True
) -> bool:
    return (
        type(layer.post_feedforward_residual_gate).forward is _residual_gate_forward
        and type(layer.post_feedforward_layernorm).forward is _input_scaled_rms_norm_forward
        and _is_norm_fusable(layer.post_feedforward_layernorm, hidden_states, check_env=check_env)
        and _is_residual_gate_fusable(
            layer.post_feedforward_residual_gate, residual, hidden_states, check_env=check_env
        )
    )


def _extract_fusable_lora_proj(
    proj: nn.Module,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor, float] | None:
    """Return ``(base_w, base_b, lora_a_w, lora_b_w, scaling)`` when ``proj`` is a plain single-adapter frozen-base
    LoRA linear with Identity dropout, else ``None``."""
    if type(proj) is nn.Linear or getattr(proj, "disable_adapters", False) or getattr(proj, "merged", False):
        return None
    active = getattr(proj, "active_adapters", None)
    if not isinstance(active, (list, tuple)) or len(active) != 1:
        return None
    adapter = active[0]
    base_layer = getattr(proj, "base_layer", None)
    lora_a_map = getattr(proj, "lora_A", None)
    lora_b_map = getattr(proj, "lora_B", None)
    dropout_map = getattr(proj, "lora_dropout", None)
    scaling_map = getattr(proj, "scaling", None)
    if (
        not isinstance(base_layer, nn.Linear)
        or type(base_layer).forward is not nn.Linear.forward
        or not isinstance(lora_a_map, nn.ModuleDict)
        or not isinstance(lora_b_map, nn.ModuleDict)
        or adapter not in lora_a_map
        or adapter not in lora_b_map
        or dropout_map is None
        or scaling_map is None
        or adapter not in dropout_map
        or adapter not in scaling_map
    ):
        return None
    if (
        getattr(proj, "fan_in_fan_out", False)
        or getattr(proj, "use_alora", False)
        or (getattr(proj, "use_dora", None) or {}).get(adapter, False)
        or (getattr(proj, "lora_variant", None) or {}).get(adapter) is not None
        or adapter in (getattr(proj, "lora_magnitude_vector", None) or {})
        or type(dropout_map[adapter]) is not nn.Identity
    ):
        return None
    lora_a = lora_a_map[adapter]
    lora_b = lora_b_map[adapter]
    if (
        type(lora_a) is not nn.Linear
        or type(lora_b) is not nn.Linear
        or lora_a.bias is not None
        or lora_b.bias is not None
        or _has_hooks(proj)
        or _has_non_fsdp_hooks(base_layer)
        or _has_hooks(lora_a)
        or _has_hooks(lora_b)
    ):
        return None
    base_w, base_b = base_layer.weight, base_layer.bias
    a_w, b_w = lora_a.weight, lora_b.weight
    if (
        base_w.requires_grad
        or (base_b is not None and base_b.requires_grad)
        or not (_is_plain_tensor(base_w) and _is_plain_tensor(a_w) and _is_plain_tensor(b_w))
        or (base_b is not None and not _is_plain_tensor(base_b))
        or a_w.dtype != b_w.dtype
        or a_w.dtype not in _SUPPORTED_DTYPES
        or base_w.dtype not in _SUPPORTED_DTYPES
    ):
        return None
    return base_w, base_b, a_w, b_w, float(scaling_map[adapter])


def _extract_attn_qkv_gate_lora_args(module: nn.Module, hidden_states: torch.Tensor) -> tuple | None:
    parts = tuple(
        _extract_fusable_lora_proj(p) for p in (module.q_proj, module.k_proj, module.v_proj, module.gate_proj)
    )
    if all(p is not None for p in parts):
        q_p, k_p, v_p, g_p = parts
        if (
            q_p[2].dtype == k_p[2].dtype == v_p[2].dtype == g_p[2].dtype
            and hidden_states.dtype == q_p[0].dtype == k_p[0].dtype == v_p[0].dtype == g_p[0].dtype
        ):
            return (
                hidden_states,
                q_p[0],
                k_p[0],
                v_p[0],
                g_p[0],
                q_p[1],
                k_p[1],
                v_p[1],
                g_p[1],
                q_p[2],
                k_p[2],
                v_p[2],
                g_p[2],
                q_p[3],
                k_p[3],
                v_p[3],
                g_p[3],
                (q_p[4], k_p[4], v_p[4], g_p[4]),
            )
    return None


def _extract_attn_qkv_gate_plain_weights(
    module: nn.Module, hidden_states: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    if torch.compiler.is_compiling():
        return None
    projs = (module.q_proj, module.k_proj, module.v_proj, module.gate_proj)
    if all(is_plain_replay_linear(p, hidden_states) and p.weight.dtype in _SUPPORTED_DTYPES for p in projs):
        return projs[0].weight, projs[1].weight, projs[2].weight, projs[3].weight
    return None


def _project_qkv_gate(
    module: nn.Module, hidden_states: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    args = _extract_attn_qkv_gate_lora_args(module, hidden_states)
    if args is not None:
        if not torch.is_grad_enabled():
            return _fused_attn_proj_lora_fwd_impl(*args)[0]
        return _FusedAttnProjLoRA.apply(*args)
    plain_ws = _extract_attn_qkv_gate_plain_weights(module, hidden_states)
    if plain_ws is not None:
        if not torch.is_grad_enabled():
            with torch.amp.autocast(hidden_states.device.type, enabled=False):
                return tuple(F.linear(hidden_states, w) for w in plain_ws)
        return _FusedAttnProjPlain.apply(hidden_states, *plain_ws)
    return (
        module.q_proj(hidden_states),
        module.k_proj(hidden_states),
        module.v_proj(hidden_states),
        module.gate_proj(hidden_states),
    )


def _project_single_lora(proj: nn.Module, x: torch.Tensor) -> torch.Tensor:
    parts = _extract_fusable_lora_proj(proj)
    if parts is not None and x.dtype == parts[0].dtype:
        return _FusedSingleProjLoRA.apply(x, *parts)
    return proj(x)


def _proj_out_features(proj: nn.Module | None) -> int:
    if proj is None:
        return 0
    return int(getattr(getattr(proj, "base_layer", proj), "out_features", 0) or 0)


def _proj_in_features(proj: nn.Module | None) -> int:
    if proj is None:
        return 0
    return int(getattr(getattr(proj, "base_layer", proj), "in_features", 0) or 0)


def _resolve_spark_replay_margins(
    layer: nn.Module, n_tokens: int, hidden: int, itemsize: int, *, has_frozen: bool = False
) -> tuple[int, int, int, int]:
    """Return ``(tier2_margin, tier3_base_margin, fa_margin, norm_margin)`` protecting remaining layers' higher-ROI
    Pass-2 replays (demoting low-ROI norms and sliding-window FA4 below routed BF16 expert GEMMs)."""
    attn = getattr(layer, "self_attn", None)
    cfg = getattr(attn, "config", None)
    n_layers = getattr(cfg, "num_hidden_layers", 0) or 0
    layer_idx = getattr(attn, "layer_idx", None)
    if n_layers <= 0 or not isinstance(layer_idx, int) or layer_idx >= n_layers - 1 or n_tokens <= 0:
        return 0, 0, 0, 0
    rem_ckpt = getattr(_latent_replay_tls, "rem_ckpt", None)
    rem = (n_layers - 1 - layer_idx) if rem_ckpt is None else int(rem_ckpt)
    if rem <= 0:
        return 0, 0, 0, 0
    q_out = _proj_out_features(getattr(attn, "q_proj", None))
    k_out = _proj_out_features(getattr(attn, "k_proj", None))
    v_out = _proj_out_features(getattr(attn, "v_proj", None))
    g_out = _proj_out_features(getattr(attn, "gate_proj", None))
    o_in = _proj_in_features(getattr(attn, "o_proj", None))
    o_out = _proj_out_features(getattr(attn, "o_proj", None)) or hidden
    head_dim = int(getattr(attn, "head_dim", 128) or 128)
    n_q = q_out // head_dim
    n_k = k_out // head_dim
    mlp = getattr(layer, "mlp", None)
    moe_hidden = _proj_out_features(getattr(mlp, "pre_expert_proj", None))
    o_is_lora = getattr(getattr(attn, "o_proj", None), "base_layer", None) is not None
    tier1_per_layer = n_tokens * ((q_out + k_out + v_out + g_out + moe_hidden) * itemsize + (n_q + n_k) * 4)
    tier2_per_layer = n_tokens * (
        ((0 if o_is_lora else o_in) + o_out + (hidden if moe_hidden > 0 else 0)) * itemsize + n_q * 4
    )
    tier2_margin = rem * tier1_per_layer
    tier3_base_margin = rem * (tier1_per_layer + tier2_per_layer)
    rem_gmm_down = 0
    rem_gmm_gu = 0
    if not has_frozen and getattr(mlp, "ep_size", 1) > 1 and getattr(mlp, "_use_grouped_mm", False):
        top_k = int(getattr(mlp, "top_k", 0) or getattr(cfg, "num_experts_per_tok", 0) or 0)
        moe_inter = int(getattr(cfg, "moe_intermediate_size", 0) or getattr(cfg, "intermediate_size", 0) or 0)
        etp = max(1, int(getattr(mlp, "expert_tp_size", 1) or 1))
        eff_moe_h = moe_hidden if moe_hidden > 0 else hidden
        if top_k > 0 and moe_inter > 0:
            rem_gmm_down = rem * n_tokens * top_k * eff_moe_h * itemsize
            rem_gmm_gu = rem * n_tokens * top_k * ((2 * moe_inter) // etp) * itemsize
    is_sliding = getattr(attn, "sliding_window", None) is not None
    fa_margin = (tier3_base_margin + rem_gmm_down) if is_sliding else tier2_margin
    norm_margin = tier3_base_margin + rem_gmm_down + rem_gmm_gu
    return tier2_margin, tier3_base_margin, fa_margin, norm_margin


def _latent_replay_linear_forward(self: nn.Linear, x: torch.Tensor) -> torch.Tensor:
    state = getattr(_latent_replay_tls, "state", None)
    if state is None:
        return nn.Linear.forward(self, x)
    mod_id = id(self)
    is_pre = mod_id == state["pre_proj_id"]
    if not is_pre and mod_id != state["post_proj_id"]:
        return nn.Linear.forward(self, x)
    if (
        self.bias is not None
        or _has_hooks(self)
        or not _is_plain_tensor(self.weight)
        or not x.is_cuda
        or not self.weight.is_cuda
        or self.weight.device != x.device
        or self.weight.dtype != x.dtype
        or x.dtype not in _SUPPORTED_DTYPES
        or torch.is_autocast_enabled("cuda")
        or torch.compiler.is_compiling()
        or is_cuda_stream_capturing()
    ):
        return nn.Linear.forward(self, x)
    slot = state["slot"]
    key = "pre_proj" if is_pre else "post_proj"
    if state["is_recompute"] and torch.is_grad_enabled():
        entry = slot.pop(key, None)
        if entry is not None:
            saved_out, lease = entry
            lease.release()
            if (
                saved_out.shape == (*x.shape[:-1], self.weight.shape[0])
                and saved_out.dtype == x.dtype
                and saved_out.device == x.device
                and (x.requires_grad or self.weight.requires_grad)
            ):
                return ReplayLinear.apply(x, self.weight, saved_out)
        return nn.Linear.forward(self, x)
    if not state["is_recompute"] and not torch.is_grad_enabled():
        with torch.amp.autocast(x.device.type, enabled=False):
            out = F.linear(x, self.weight)
        margin = 0 if is_pre else state["tier2_margin"]
        lease = _reserve_spark_attn_replay_bytes(x.device, out.nbytes, reserve_margin_bytes=margin)
        if lease is not None:
            slot[key] = (out.detach(), lease)
        return out
    return nn.Linear.forward(self, x)


setattr(_latent_replay_linear_forward, _LATENT_REPLAY_FWD_ATTR, True)


def _ensure_latent_replay_linear(linear: nn.Module | None, ref_tensor: torch.Tensor) -> bool:
    """Idempotently install the deepcopy-safe bound Pass-2 replay forward on a plain MoE latent projection."""
    if linear is None:
        return False
    if getattr(linear.forward, _LATENT_REPLAY_FWD_ATTR, False):
        return True
    if not is_plain_replay_linear(linear, ref_tensor) or linear.weight.dtype not in _SUPPORTED_DTYPES:
        return False
    linear.forward = MethodType(_latent_replay_linear_forward, linear)
    return True


def _reserve_spark_attn_replay_bytes(device: torch.device, extra_bytes: int, *, reserve_margin_bytes: int = 0):
    """Protect NVFP4 persistent-bank calibration/pinning on Steps 1-5; fall back to normal replay budget on BF16."""
    if extra_bytes <= 0:
        return None
    spare = resolve_post_budget_replay_spare_bytes(device)
    if spare is None:
        min_free = getattr(_latent_replay_tls, "min_free_bytes", None)
        return reserve_recompute_replay_bytes(
            device, extra_bytes, reserve_margin_bytes=reserve_margin_bytes, min_free_bytes=min_free
        )
    if spare < extra_bytes + reserve_margin_bytes:
        return None
    return reserve_post_budget_replay_bytes(
        device, extra_bytes, reserve_margin_bytes=reserve_margin_bytes, spare_bytes=spare
    )


def _project_o_norm_gate_lora(
    o_proj: nn.Module,
    attn_output: torch.Tensor,
    gate_logits: torch.Tensor,
    eps: float,
    input_shape: tuple[int, ...],
    *,
    replay_slot: dict | None = None,
    is_recompute: bool = False,
    reserve_margin_bytes: int = 0,
) -> torch.Tensor:
    parts = _extract_fusable_lora_proj(o_proj)
    if parts is not None and attn_output.dtype == parts[0].dtype:
        base_w, base_b, a_w, b_w, scale = parts
        head_dim = attn_output.shape[-1]
        n_heads = attn_output.shape[-2]
        rank = a_w.shape[0]
        compute_dtype = _resolve_lora_dtype(attn_output, a_w.dtype)
        if (
            attn_output.is_cuda
            and attn_output.dtype in (torch.bfloat16, torch.float16)
            and compute_dtype == attn_output.dtype
            and 16 <= head_dim <= 128
            and (head_dim & (head_dim - 1)) == 0
            and 1 <= rank <= 128
            and n_heads * head_dim == a_w.shape[1]
        ):
            o_param_sig = (
                compute_dtype,
                (a_w.shape, a_w.dtype, a_w.device, a_w._version),
                (b_w.shape, b_w.dtype, b_w.device, b_w._version),
            )
            if replay_slot is not None and is_recompute and torch.is_grad_enabled():
                o_entry = replay_slot.pop("o_proj", None)
                if o_entry is not None:
                    saved_h_o, saved_rstd, saved_o_out, saved_a_c, saved_b_c, saved_sig, o_lease = o_entry
                    o_lease.release()
                    n_tokens = attn_output.numel() // (n_heads * head_dim)
                    if (
                        saved_sig == o_param_sig
                        and saved_o_out.shape == (*input_shape, base_w.shape[0])
                        and saved_o_out.dtype == attn_output.dtype
                        and saved_o_out.device == attn_output.device
                        and saved_h_o.shape == (n_tokens, rank)
                        and saved_h_o.dtype == attn_output.dtype
                        and saved_h_o.device == attn_output.device
                        and saved_rstd.ndim == 1
                        and saved_rstd.numel() == n_tokens * n_heads
                        and saved_rstd.dtype == torch.float32
                        and saved_rstd.device == attn_output.device
                        and (
                            attn_output.requires_grad
                            or gate_logits.requires_grad
                            or a_w.requires_grad
                            or b_w.requires_grad
                        )
                    ):
                        return _ReplayONormGateProjLoRA.apply(
                            attn_output,
                            gate_logits,
                            base_w,
                            base_b,
                            a_w,
                            b_w,
                            scale,
                            saved_h_o,
                            saved_rstd,
                            saved_o_out,
                            saved_a_c,
                            saved_b_c,
                        )
            if not torch.is_grad_enabled():
                a_c = a_w if a_w.dtype == compute_dtype else a_w.to(compute_dtype)
                o_lease = None
                o_rstd_box: dict[str, torch.Tensor] | None = None
                if replay_slot is not None and not is_recompute:
                    prev_o = replay_slot.pop("o_proj", None)
                    if prev_o is not None and prev_o[-1] is not None:
                        prev_o[-1].release()
                    n_tokens = attn_output.numel() // (n_heads * head_dim)
                    cast_bytes = (a_c.nbytes if a_w.dtype != compute_dtype else 0) + (
                        b_w.numel() * a_c.element_size() if b_w.dtype != compute_dtype else 0
                    )
                    o_bytes = (
                        n_tokens * base_w.shape[0] * attn_output.element_size()
                        + n_tokens * rank * attn_output.element_size()
                        + n_tokens * n_heads * 4
                        + cast_bytes
                    )
                    o_lease = _reserve_spark_attn_replay_bytes(
                        attn_output.device, o_bytes, reserve_margin_bytes=reserve_margin_bytes
                    )
                    if o_lease is not None:
                        o_rstd_box = {}
                try:
                    gated, h_o = rms_norm_sigmoid_gate_lora_a(
                        attn_output, gate_logits, a_c, eps, rstd_slot=o_rstd_box, rstd_head_major=True
                    )
                    gated_view = gated.reshape(*input_shape, -1)
                    o_out, _, _, a_c_used, b_c_used, *_ = _fused_single_proj_lora_fwd_impl(
                        gated_view, base_w, base_b, a_w, b_w, scale, h_o, a_c
                    )
                    del gated, gated_view
                    if o_lease is not None:
                        if o_rstd_box is not None and "rstd" in o_rstd_box:
                            # Never stash views aliasing live FSDP2 weights when dtype == compute_dtype.
                            stashed_a_c = a_c_used.detach() if a_w.dtype != compute_dtype else None
                            stashed_b_c = b_c_used.detach() if b_w.dtype != compute_dtype else None
                            replay_slot["o_proj"] = (
                                h_o.detach(),
                                o_rstd_box["rstd"].detach(),
                                o_out.detach(),
                                stashed_a_c,
                                stashed_b_c,
                                o_param_sig,
                                o_lease,
                            )
                        else:
                            o_lease.release()
                except BaseException:
                    if o_lease is not None:
                        o_lease.release()
                    raise
                return o_out
            return _FusedONormGateProjLoRA.apply(
                attn_output, gate_logits, base_w, base_b, a_w, b_w, scale, eps, input_shape
            )
        gated = rms_norm_sigmoid_gate(attn_output, gate_logits, eps).reshape(*input_shape, -1)
        if not torch.is_grad_enabled():
            return _fused_single_proj_lora_fwd_impl(gated, base_w, base_b, a_w, b_w, scale)[0]
        return _FusedSingleProjLoRA.apply(gated, base_w, base_b, a_w, b_w, scale)
    if (
        replay_slot is not None
        and attn_output.shape[0] * attn_output.shape[1] >= _MIN_PLAIN_ATTN_REPLAY_TOKENS
        and not torch.compiler.is_compiling()
        and is_plain_replay_linear(o_proj, attn_output)
        and o_proj.weight.dtype in _SUPPORTED_DTYPES
    ):
        o_w = o_proj.weight
        if is_recompute and torch.is_grad_enabled():
            o_entry = replay_slot.pop("o_proj_plain", None)
            if o_entry is not None:
                saved_gated, saved_rstd, saved_o_out, o_lease = o_entry
                o_lease.release()
                n_rows = attn_output.numel() // attn_output.shape[-1]
                if (
                    saved_gated.shape == attn_output.shape
                    and saved_gated.dtype == attn_output.dtype
                    and saved_gated.device == attn_output.device
                    and saved_o_out.shape == (*input_shape, o_w.shape[0])
                    and saved_o_out.dtype == attn_output.dtype
                    and saved_o_out.device == attn_output.device
                    and saved_rstd.ndim == 1
                    and saved_rstd.numel() == n_rows
                    and saved_rstd.dtype == torch.float32
                    and saved_rstd.device == attn_output.device
                    and (attn_output.requires_grad or gate_logits.requires_grad or o_w.requires_grad)
                ):
                    gated = replay_rms_norm_sigmoid_gate(attn_output, gate_logits, saved_gated, saved_rstd)
                    return ReplayLinear.apply(gated.reshape(*input_shape, -1), o_w, saved_o_out)
        elif not is_recompute and not torch.is_grad_enabled():
            o_rstd_box: dict[str, torch.Tensor] = {}
            gated = rms_norm_sigmoid_gate(attn_output, gate_logits, eps, rstd_slot=o_rstd_box)
            with torch.amp.autocast(attn_output.device.type, enabled=False):
                o_out = F.linear(gated.reshape(*input_shape, -1), o_w)
            rstd = o_rstd_box.get("rstd")
            if rstd is not None:
                o_lease = _reserve_spark_attn_replay_bytes(
                    attn_output.device,
                    gated.nbytes + o_out.nbytes + rstd.nbytes,
                    reserve_margin_bytes=reserve_margin_bytes,
                )
                if o_lease is not None:
                    replay_slot["o_proj_plain"] = (gated.detach(), rstd.detach(), o_out.detach(), o_lease)
            return o_out
    gated = rms_norm_sigmoid_gate(attn_output, gate_logits, eps).reshape(*input_shape, -1)
    return o_proj(gated)


def _can_fuse_attention(
    module: nn.Module,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None,
) -> bool:
    if (
        not uses_muse_spark_kernels()
        or not hidden_states.is_cuda
        or hidden_states.numel() == 0
        or hidden_states.dtype not in _SUPPORTED_DTYPES
        or module.head_dim % 2 != 0
        or module.head_dim // 2 > _MAX_QK_HALF_DIM
        or getattr(module.qk_norm, "with_scale", True)
        or getattr(module.o_norm, "with_scale", True)
        or _has_hooks(module.qk_norm)
        or _has_hooks(module.o_norm)
    ):
        return False
    if position_embeddings is not None:
        cos, sin = position_embeddings
        if (
            not cos.is_cuda
            or not sin.is_cuda
            or cos.dtype not in _SUPPORTED_DTYPES
            or sin.dtype not in _SUPPORTED_DTYPES
            or cos.ndim not in (2, 3)
            or (cos.ndim == 3 and cos.shape[0] not in (1, hidden_states.shape[0]))
            or cos.requires_grad
            or sin.requires_grad
            or cos.shape != sin.shape
            or cos.shape[-1] != module.head_dim
            or cos.shape[-2] != hidden_states.shape[-2]
        ):
            return False
    return True


def _residual_gate_eager_fp32(self, residual: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
    """The upstream forward with the gate upcast at use, so alpha, beta and the mix run in fp32 as on its fp32 gate."""
    w = self.gate.float() / self.temperature
    beta = torch.sigmoid(w)
    alpha = torch.sqrt(torch.clamp(torch.sigmoid(-w) * (1.0 + beta), min=self.eps))
    return (alpha * residual + beta * hidden_states).to(residual.dtype)


def _rms_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    """``MuseSparkRMSNorm`` (weightless ``embed_norm``/``qk_norm``/``post_attn_norm`` and weighted
    ``pre_expert_norm``/``model.norm``) via PyTorch's native ``F.rms_norm`` on CUDA."""
    if (
        uses_muse_spark_kernels()
        and hidden_states.is_cuda
        and hidden_states.numel() > 0
        and hidden_states.dtype in _SUPPORTED_DTYPES
        and not _has_non_fsdp_hooks(self)
    ):
        weight = getattr(self, "weight", None) if getattr(self, "with_scale", True) else None
        if weight is None:
            return F.rms_norm(hidden_states, (hidden_states.shape[-1],), None, self.eps)
        if (
            _is_plain_tensor(weight)
            and weight.is_cuda
            and weight.device == hidden_states.device
            and weight.dtype == hidden_states.dtype
        ):
            state = getattr(_latent_replay_tls, "state", None)
            if (
                state is not None
                and id(self) == state["pre_norm_id"]
                and weight.ndim == 1
                and hidden_states.shape[-1] == weight.shape[0]
                and weight.shape[0] <= MAX_SINGLE_PASS_NORM
                and not torch.compiler.is_compiling()
                and not torch.is_anomaly_enabled()
                and not is_cuda_stream_capturing()
            ):
                if not state["is_recompute"] and not torch.is_grad_enabled():
                    rstd_box: dict[str, torch.Tensor] = {}
                    out = weighted_rms_norm_with_rstd(hidden_states, weight, self.eps, rstd_slot=rstd_box)
                    rstd = rstd_box.get("rstd")
                    if rstd is not None:
                        state["slot"]["pre_norm_rstd"] = rstd.detach()
                    return out
                if (
                    state["is_recompute"]
                    and torch.is_grad_enabled()
                    and state["can_skip_pre_norm_out"]
                    and (hidden_states.requires_grad or weight.requires_grad)
                ):
                    saved_rstd = state["slot"].pop("pre_norm_rstd", None)
                    if (
                        saved_rstd is not None
                        and saved_rstd.ndim == 1
                        and saved_rstd.numel() == hidden_states.numel() // weight.shape[0]
                        and saved_rstd.dtype == torch.float32
                        and saved_rstd.device == hidden_states.device
                    ):
                        return replay_weighted_rms_norm(hidden_states, weight, saved_rstd)
            return F.rms_norm(hidden_states, (hidden_states.shape[-1],), weight, self.eps)
    return UPSTREAM_RMS_NORM_FORWARD(self, hidden_states)


def _residual_gate_forward(self, residual: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
    if not _is_residual_gate_fusable(self, residual, hidden_states):
        return _residual_gate_eager_fp32(self, residual, hidden_states)
    width = self.gate.numel()
    mixed = residual_gate_mix(
        residual.reshape(-1, width),
        hidden_states.reshape(-1, width),
        self.gate,
        self.temperature,
        self.eps,
    )
    return mixed.view(residual.shape)


def _centered_rms_norm_forward(self, x: torch.Tensor) -> torch.Tensor:
    if not _is_norm_fusable(self, x):
        return UPSTREAM_CENTERED_RMS_NORM_FORWARD(self, x)
    width = self.weight.numel()
    return centered_rms_norm(x.reshape(-1, width), self.weight, self.eps).view(x.shape)


def _input_scaled_rms_norm_forward(self, x: torch.Tensor) -> torch.Tensor:
    if not _is_norm_fusable(self, x):
        return UPSTREAM_INPUT_SCALED_RMS_NORM_FORWARD(self, x)
    width = self.weight.numel()
    return input_scaled_rms_norm(x.reshape(-1, width), self.weight, self.eps).view(x.shape)


def _cached_mlp_frozen_banks(mlp: nn.Module) -> tuple[object, ...]:
    """Cached ``(gate_up_proj, down_proj)`` frozen bank descriptors for ``mlp``, invalidated if buffers change."""
    if not (
        getattr(mlp, "has_frozen_banks", False)
        and getattr(mlp, "_use_grouped_mm", False)
        and hasattr(mlp, "build_frozen_bank")
    ):
        return ()
    cached = getattr(mlp, "_muse_spark_prefetch_banks_cache", None)
    if cached is not None:
        buf_keys, banks = cached
        buffers = mlp._buffers
        if all(
            buffers.get(dk) is b.data and buffers.get(sk) is b.scales and buffers.get(gk) is b.global_scale
            for (dk, sk, gk), b in zip(buf_keys, banks, strict=True)
        ):
            return banks
    formats = getattr(mlp, "_frozen_formats", None)
    names = ("gate_up_proj", "down_proj") if (formats is None or "down_proj" in formats) else ("gate_up_proj",)
    buf_keys = tuple((f"{name}_frozen_data", f"{name}_frozen_scales", f"{name}_frozen_global") for name in names)
    banks = tuple(mlp.build_frozen_bank(name) for name in names)
    mlp._muse_spark_prefetch_banks_cache = (buf_keys, banks)
    return banks


def _can_replay_mlp_frozen_banks(mlp: nn.Module) -> bool:
    """True when ``mlp`` uses EP>1 grouped frozen banks with zero dropout so Pass-2 inputs match Pass-1 exactly."""
    if not (
        uses_frozen_bank_output_replay()
        and getattr(mlp, "has_frozen_banks", False)
        and getattr(mlp, "_use_grouped_mm", False)
        and getattr(mlp, "ep_size", 1) > 1
    ):
        return False
    dropout = getattr(mlp, "expert_lora_dropout", None)
    return (
        dropout is None
        or isinstance(dropout, nn.Identity)
        or (isinstance(dropout, nn.modules.dropout._DropoutNd) and dropout.p == 0.0)
    )


def _decoder_layer_forward_impl(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    cache=None,
    **kwargs,
) -> torch.Tensor:
    if not uses_muse_spark_kernels() or not hidden_states.is_cuda or hidden_states.numel() == 0:
        return UPSTREAM_DECODER_LAYER_FORWARD(
            self,
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            **kwargs,
        )
    has_frozen = bool(getattr(self.mlp, "has_frozen_banks", False))
    scope = active_recompute_scope()
    replay_slot: dict | None = None
    if (
        has_frozen
        and cache is None
        and scope is not None
        and scope.is_reentrant
        and scope.grad_enabled
        and not torch.compiler.is_compiling()
        and not torch.is_inference_mode_enabled()
        and _can_replay_mlp_frozen_banks(self.mlp)
    ):
        replay_slot = scope.slot(self.mlp, "frozen_bank_output_replay")
    dtype = hidden_states.dtype
    prefetch_device = hidden_states.device
    prefetched = False
    retry_banks: tuple[object, ...] = ()
    keep_prefetch_for_bwd = False
    bwd_replay_active = False
    n_tokens = 0
    dispatch_headroom = 0
    early_attn_headroom = 0
    mlp_banks: tuple[object, ...] = ()
    if has_frozen and cache is None:
        n_tokens = hidden_states.shape[0] * hidden_states.shape[1]
        hidden_bytes = n_tokens * hidden_states.shape[-1] * dtype.itemsize
        dispatch_headroom = 12 * hidden_bytes
        early_attn_headroom = (512 << 20) + 11 * hidden_bytes
        mlp_banks = _cached_mlp_frozen_banks(self.mlp) if replay_slot is not None else ()
        bwd_replay_active = (
            bool(mlp_banks)
            and scope is not None
            and scope.is_recompute
            and has_replayed_frozen_bank(replay_slot, mlp_banks[0], dtype)
        )
    layer_tokens = hidden_states.shape[0] * hidden_states.shape[1]
    tier2_margin, tier3_base_margin, fa_margin, norm_margin = (
        _resolve_spark_replay_margins(
            self, layer_tokens, hidden_states.shape[-1], dtype.itemsize, has_frozen=has_frozen
        )
        if (
            scope is not None
            and scope.is_reentrant
            and scope.grad_enabled
            and not scope.is_recompute
            and cache is None
        )
        else (0, 0, 0, 0)
    )
    bf16_frozen_lora = (not has_frozen) and not any(p.requires_grad for p in self.mlp.parameters())
    prev_min_free = getattr(_latent_replay_tls, "min_free_bytes", None)
    _latent_replay_tls.min_free_bytes = (8 * 1024**3) if bf16_frozen_lora else None
    try:
        if has_frozen and cache is None:
            evict_persistent_for_headroom(prefetch_device, early_attn_headroom)
            if bwd_replay_active:
                launched, retry_banks = try_prefetch_frozen_banks(
                    tuple(reversed(mlp_banks)),
                    dtype,
                    n_tokens=n_tokens,
                    extra_headroom_bytes=dispatch_headroom + early_attn_headroom,
                    dual_extra_headroom_bytes=dispatch_headroom,
                    fallback_smaller=False,
                )
                prefetched = launched > 0
                keep_prefetch_for_bwd = True
                register_backward_prefetch_cleanup(prefetch_device)
            else:
                fwd_banks = _cached_mlp_frozen_banks(self.mlp)
                if fwd_banks:
                    launched, retry_banks = try_prefetch_frozen_banks(
                        fwd_banks,
                        dtype,
                        n_tokens=n_tokens,
                        extra_headroom_bytes=dispatch_headroom + early_attn_headroom,
                        dual_extra_headroom_bytes=dispatch_headroom,
                    )
                    prefetched = launched > 0
        residual = hidden_states
        in_norm = self.input_layernorm
        orig_shape = hidden_states.shape
        in_rstd_live: torch.Tensor | None = None
        in_res_2d: torch.Tensor | None = None
        in_w_live: torch.Tensor | None = None
        if isinstance(in_norm, modeling_muse_spark.MuseSparkTextCenteredRMSNorm) and _is_norm_fusable(
            in_norm, hidden_states
        ):
            in_width = in_norm.weight.numel()
            in_2d = hidden_states.contiguous().view(-1, in_width)
            in_w = in_norm.weight
            in_eps = float(in_norm.eps)
            can_in_replay = (
                scope is not None
                and scope.is_reentrant
                and scope.grad_enabled
                and uses_direct_flash_replay()
                and cache is None
                and not torch.compiler.is_compiling()
                and not torch.is_inference_mode_enabled()
                and not (hidden_states.is_cuda and is_cuda_stream_capturing())
            )
            in_slot = scope.slot(self, "input_ln_replay") if can_in_replay else None
            in_sig = (in_2d.shape, in_2d.dtype, in_2d.device, in_w.shape, in_w.dtype, in_w._version, in_eps)
            in_out: torch.Tensor | None = None
            res_out: torch.Tensor | None = None
            if in_slot is not None and not torch.is_grad_enabled() and not scope.is_recompute:
                prev_in = in_slot.pop("entry", None)
                if prev_in is not None and prev_in[-1] is not None:
                    prev_in[-1].release()
                if not torch.is_anomaly_enabled():
                    in_rstd_box: dict[str, torch.Tensor] = {}
                    in_out = centered_rms_norm(in_2d, in_w, in_eps, rstd_slot=in_rstd_box)
                    in_rstd = in_rstd_box.get("rstd")
                    if in_rstd is not None:
                        in_lease = _reserve_spark_attn_replay_bytes(
                            in_out.device, in_out.nbytes + in_rstd.nbytes, reserve_margin_bytes=norm_margin
                        )
                        if in_lease is not None:
                            in_slot["entry"] = ("full", in_out.detach(), in_rstd, in_sig, in_lease)
                        else:
                            in_slot["entry"] = ("rstd_only", in_rstd.detach(), in_sig, None)
            elif in_slot is not None and torch.is_grad_enabled() and scope.is_recompute:
                in_entry = in_slot.pop("entry", None)
                if in_entry is not None:
                    in_kind = in_entry[0]
                    in_lease = in_entry[-1]
                    if in_lease is not None:
                        in_lease.release()
                    if not torch.is_anomaly_enabled():
                        if in_kind == "full":
                            _, saved_in, saved_in_rstd, saved_in_sig, _ = in_entry
                            if (
                                saved_in_sig == in_sig
                                and saved_in.device == in_2d.device
                                and saved_in.dtype == in_2d.dtype
                                and saved_in_rstd.device == in_2d.device
                                and saved_in_rstd.dtype == torch.float32
                            ):
                                in_out, res_out = replay_centered_rms_norm_with_res(
                                    in_2d, in_w, saved_in, saved_in_rstd
                                )
                                in_rstd_live = saved_in_rstd
                        elif in_kind == "rstd_only":
                            _, saved_in_rstd, saved_in_sig, _ = in_entry
                            if (
                                saved_in_sig == in_sig
                                and saved_in_rstd.device == in_2d.device
                                and saved_in_rstd.dtype == torch.float32
                                and saved_in_rstd.numel() == in_2d.shape[0]
                            ):
                                in_out, res_out = replay_centered_rms_norm_from_rstd_with_res(
                                    in_2d, in_w, saved_in_rstd
                                )
                                in_rstd_live = saved_in_rstd
            if in_out is None:
                if torch.is_grad_enabled():
                    in_rstd_live_box: dict[str, torch.Tensor] = {}
                    in_out, res_out = centered_rms_norm_with_res(in_2d, in_w, in_eps, rstd_slot=in_rstd_live_box)
                    in_rstd_live = in_rstd_live_box.get("rstd")
                else:
                    in_out = centered_rms_norm(in_2d, in_w, in_eps)
            if res_out is not None:
                residual = res_out.view(orig_shape)
                in_res_2d = in_2d.detach()
                in_w_live = in_w
            hidden_states = in_out.view(orig_shape)
        else:
            hidden_states = in_norm(hidden_states)
        in_nctx = None
        if (
            not is_subblock_checkpointed(self, "attn")
            and torch.is_grad_enabled()
            and in_rstd_live is not None
            and in_res_2d is not None
            and in_w_live is not None
            and in_w_live.is_contiguous()
            and not _has_hooks(self.self_attn)
            and not torch.compiler.is_compiling()
            and not torch.is_inference_mode_enabled()
            and not torch.is_anomaly_enabled()
            and not (hidden_states.is_cuda and is_cuda_stream_capturing())
        ):
            in_nctx = {
                "norm_ptr": hidden_states.data_ptr(),
                "norm_ver": hidden_states._version,
                "norm_shape": hidden_states.shape,
                "norm_dtype": hidden_states.dtype,
                "res_2d": in_res_2d,
                "w": in_w_live,
                "rstd": in_rstd_live.detach(),
            }
        prev_o_margin = getattr(_latent_replay_tls, "o_proj_margin", 0)
        prev_fa_margin = getattr(_latent_replay_tls, "fa_margin", None)
        prev_in_nctx = getattr(_in_norm_tls, "ctx", None)
        _latent_replay_tls.o_proj_margin = tier2_margin
        _latent_replay_tls.fa_margin = fa_margin
        _in_norm_tls.ctx = in_nctx
        try:
            hidden_states, _ = self.self_attn(
                hidden_states=hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                **kwargs,
            )
        finally:
            _latent_replay_tls.o_proj_margin = prev_o_margin
            _latent_replay_tls.fa_margin = prev_fa_margin
            _in_norm_tls.ctx = prev_in_nctx
        if _can_fuse_attn_residual_pre_ffn(self, residual, hidden_states, check_env=False):
            width = self.post_attention_residual_gate.gate.numel()
            res_2d = residual.reshape(-1, width)
            x_2d = hidden_states.reshape(-1, width)
            gate_p = self.post_attention_residual_gate.gate
            pre_w = self.pre_feedforward_layernorm.weight
            temp = self.post_attention_residual_gate.temperature
            g_eps = self.post_attention_residual_gate.eps
            n1_eps = self.post_attention_layernorm.eps
            n2_eps = self.pre_feedforward_layernorm.eps
            can_attn_res_replay = (
                scope is not None
                and scope.is_reentrant
                and scope.grad_enabled
                and uses_direct_flash_replay()
                and cache is None
                and not torch.compiler.is_compiling()
                and not torch.is_inference_mode_enabled()
                and not (x_2d.is_cuda and is_cuda_stream_capturing())
            )
            ar_slot = scope.slot(self, "attn_res_pre_ffn_replay") if can_attn_res_replay else None
            ar_sig = (
                res_2d.shape,
                res_2d.dtype,
                x_2d.dtype,
                res_2d.device,
                gate_p.shape,
                gate_p.dtype,
                gate_p._version,
                pre_w.shape,
                pre_w.dtype,
                pre_w._version,
                temp,
                g_eps,
                n1_eps,
                n2_eps,
            )
            residual_out: torch.Tensor | None = None
            normed_out: torch.Tensor | None = None
            if ar_slot is not None and not torch.is_grad_enabled() and not scope.is_recompute:
                stats_slot: list[tuple[torch.Tensor, torch.Tensor] | None] = [None]
                residual_out, normed_out = rms_norm_residual_gate_centered_norm(
                    res_2d, x_2d, gate_p, pre_w, temp, g_eps, n1_eps, n2_eps, stats_slot=stats_slot
                )
                if stats_slot[0] is not None:
                    rstd1, rstd2 = stats_slot[0]
                    prev_entry = ar_slot.pop("entry", None)
                    if prev_entry is not None and prev_entry[-1] is not None:
                        prev_entry[-1].release()
                    stash_bytes = residual_out.nbytes + normed_out.nbytes + rstd1.nbytes + rstd2.nbytes
                    ar_lease = _reserve_spark_attn_replay_bytes(
                        residual_out.device, stash_bytes, reserve_margin_bytes=norm_margin
                    )
                    if ar_lease is not None:
                        ar_slot["entry"] = (
                            "full",
                            residual_out.detach(),
                            normed_out.detach(),
                            rstd1,
                            rstd2,
                            ar_sig,
                            ar_lease,
                        )
                    else:
                        ar_slot["entry"] = ("rstd_only", rstd1.detach(), rstd2.detach(), ar_sig, None)
            elif ar_slot is not None and torch.is_grad_enabled() and scope.is_recompute:
                entry = ar_slot.pop("entry", None)
                if entry is not None:
                    ar_kind = entry[0]
                    ar_lease = entry[-1]
                    if ar_lease is not None:
                        ar_lease.release()
                    if not torch.is_anomaly_enabled():
                        if ar_kind == "full":
                            _, saved_res, saved_norm, rstd1, rstd2, saved_sig, _ = entry
                            if (
                                saved_sig == ar_sig
                                and saved_res.device == res_2d.device
                                and saved_res.dtype == res_2d.dtype
                                and saved_norm.device == res_2d.device
                                and saved_norm.dtype == res_2d.dtype
                            ):
                                residual_out, normed_out = replay_rms_norm_residual_gate_centered_norm(
                                    res_2d, x_2d, gate_p, pre_w, temp, g_eps, saved_res, saved_norm, rstd1, rstd2
                                )
                        elif ar_kind == "rstd_only":
                            _, rstd1, rstd2, saved_sig, _ = entry
                            if (
                                saved_sig == ar_sig
                                and rstd1.device == res_2d.device
                                and rstd2.device == res_2d.device
                                and rstd1.dtype == torch.float32
                                and rstd2.dtype == torch.float32
                                and rstd1.numel() == res_2d.shape[0]
                                and rstd2.numel() == res_2d.shape[0]
                            ):
                                residual_out, normed_out = replay_rms_norm_residual_gate_centered_norm_from_rstd(
                                    res_2d, x_2d, gate_p, pre_w, temp, g_eps, rstd1, rstd2
                                )
            if residual_out is None or normed_out is None:
                residual_out, normed_out = rms_norm_residual_gate_centered_norm(
                    res_2d, x_2d, gate_p, pre_w, temp, g_eps, n1_eps, n2_eps
                )
            residual = residual_out.view(residual.shape)
            hidden_states = normed_out.view(residual.shape)
        elif _can_fuse_attn_residual(self, residual, hidden_states, check_env=False):
            width = self.post_attention_residual_gate.gate.numel()
            residual = rms_norm_residual_gate(
                residual.reshape(-1, width),
                hidden_states.reshape(-1, width),
                self.post_attention_residual_gate.gate,
                self.post_attention_residual_gate.temperature,
                self.post_attention_residual_gate.eps,
                self.post_attention_layernorm.eps,
            ).view(residual.shape)
            hidden_states = self.pre_feedforward_layernorm(residual)
        else:
            hidden_states = self.post_attention_layernorm(hidden_states)
            residual = self.post_attention_residual_gate(residual, hidden_states)
            hidden_states = self.pre_feedforward_layernorm(residual)
        if retry_banks:
            retry_launched, _ = try_prefetch_frozen_banks(
                retry_banks,
                dtype,
                n_tokens=n_tokens,
                extra_headroom_bytes=dispatch_headroom,
                dual_extra_headroom_bytes=dispatch_headroom,
                clear_existing=not prefetched,
                fallback_smaller=bwd_replay_active,
            )
            prefetched = prefetched or (retry_launched > 0)
        if has_frozen and cache is None:
            evict_persistent_for_headroom(prefetch_device, dispatch_headroom)
        is_unckpt_prefetch = (
            has_frozen
            and cache is None
            and scope is None
            and not is_adaptive_probe_active()
            and torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
            and not torch.is_inference_mode_enabled()
        )
        if is_unckpt_prefetch and hidden_states.requires_grad:
            prev_layer_ref = getattr(_latent_replay_tls, "prev_layer_ref", None)
            prev_mlp_ref = getattr(_latent_replay_tls, "prev_mlp_ref", None)
            if prev_mlp_ref is not None:
                _prev_mlp_ref = prev_mlp_ref
                _prev_layer_ref = prev_layer_ref
                _prev_dtype = dtype
                _prev_tokens = n_tokens
                _prev_extra = dispatch_headroom + early_attn_headroom
                _prev_dual = dispatch_headroom
                _prefetch_dev = prefetch_device
                _fired = [False]

                def _prefetch_prev_spark_mlp_bwd_hook(_grad: torch.Tensor) -> None:
                    if _fired[0]:
                        return
                    _fired[0] = True
                    register_backward_prefetch_cleanup(_prefetch_dev)
                    prev_mlp_mod = _prev_mlp_ref()
                    if prev_mlp_mod is None or not getattr(prev_mlp_mod, "has_frozen_banks", False):
                        return
                    prev_banks = _cached_mlp_frozen_banks(prev_mlp_mod)
                    if not prev_banks:
                        return
                    prev_layer_mod = _prev_layer_ref() if _prev_layer_ref is not None else None
                    prev_unckpt = (
                        prev_layer_mod is not None
                        and not getattr(prev_layer_mod, "gradient_checkpointing", False)
                        and not is_subblock_checkpointed(prev_layer_mod, "mlp")
                    )
                    target_banks = tuple(reversed(prev_banks)) if prev_unckpt else prev_banks
                    try_prefetch_frozen_banks(
                        target_banks,
                        _prev_dtype,
                        n_tokens=_prev_tokens,
                        extra_headroom_bytes=_prev_extra,
                        dual_extra_headroom_bytes=_prev_dual,
                        clear_existing=True,
                        fallback_smaller=False,
                    )

                hidden_states.register_hook(_prefetch_prev_spark_mlp_bwd_hook)
        latent_state: dict | None = None
        if (
            scope is not None
            and scope.is_reentrant
            and scope.grad_enabled
            and uses_direct_flash_replay()
            and cache is None
            and not torch.compiler.is_compiling()
            and not torch.is_inference_mode_enabled()
            and not is_cuda_stream_capturing()
        ):
            pre_proj = getattr(self.mlp, "pre_expert_proj", None)
            post_proj = getattr(self.mlp, "post_expert_proj", None)
            pre_norm = getattr(self.mlp, "pre_expert_norm", None)
            pre_ok = _ensure_latent_replay_linear(pre_proj, hidden_states)
            post_ok = _ensure_latent_replay_linear(post_proj, hidden_states)
            dispatcher = getattr(self.mlp, "dispatcher", None)
            can_skip_pre_norm_out = (
                isinstance(pre_norm, _UPSTREAM_RMS_NORM_CLS)
                and getattr(pre_norm, "with_scale", True)
                and getattr(pre_norm, "weight", None) is not None
                and getattr(self.mlp, "ep_size", 1) > 1
                and getattr(self.mlp, "expert_tp_size", 1) == 1
                and dispatcher is not None
                and not getattr(dispatcher, "_noop", True)
            )
            if pre_ok or post_ok or can_skip_pre_norm_out:
                latent_state = {
                    "slot": scope.slot(self, "latent_replay"),
                    "is_recompute": scope.is_recompute,
                    "pre_proj_id": id(pre_proj) if pre_ok else 0,
                    "post_proj_id": id(post_proj) if post_ok else 0,
                    "pre_norm_id": id(pre_norm) if can_skip_pre_norm_out else 0,
                    "tier2_margin": tier2_margin,
                    "can_skip_pre_norm_out": can_skip_pre_norm_out,
                }
        prev_latent_state = getattr(_latent_replay_tls, "state", None)
        if latent_state is not None:
            _latent_replay_tls.state = latent_state
        try:
            if replay_slot is not None and scope is not None:
                bank_margin_fn = None
                if not scope.is_recompute and tier3_base_margin > 0:
                    first_bank = mlp_banks[0] if mlp_banks else None
                    gate_up_extra = 2 << 30

                    def _spark_bank_replay_margin(
                        bank,
                        _out_nbytes: int,
                        _first=first_bank,
                        _base: int = tier3_base_margin,
                        _extra: int = gate_up_extra,
                    ) -> int:
                        if _first is not None and bank.data is _first.data:
                            return _base
                        return _base + _extra

                    bank_margin_fn = _spark_bank_replay_margin
                with frozen_bank_output_replay(
                    replay_slot, is_recompute=scope.is_recompute, reserve_margin_fn=bank_margin_fn
                ):
                    hidden_states = self.mlp(hidden_states)
            elif (
                not has_frozen
                and scope is not None
                and scope.is_reentrant
                and scope.grad_enabled
                and uses_direct_flash_replay()
                and getattr(self.mlp, "ep_size", 1) > 1
                and getattr(self.mlp, "_use_grouped_mm", False)
                and getattr(getattr(self.mlp, "expert_lora_dropout", None), "p", 0.0) == 0.0
                and not torch.compiler.is_compiling()
                and not torch.is_inference_mode_enabled()
                and not is_cuda_stream_capturing()
            ):
                gate_up_extra = (2 << 30) if tier3_base_margin > 0 else 0

                def _reserve_gmm_replay(
                    call_idx: int,
                    dev: torch.device,
                    nbytes: int,
                    _base: int = tier3_base_margin,
                    _extra: int = gate_up_extra,
                    _min_free: int | None = (8 * 1024**3) if bf16_frozen_lora else None,
                ):
                    return reserve_recompute_replay_bytes(
                        dev,
                        nbytes,
                        reserve_margin_bytes=_base + (_extra if call_idx == 0 else 0),
                        min_free_bytes=_min_free,
                    )

                with grouped_mm_output_replay(
                    scope.slot(self, "gmm_replay"),
                    is_recompute=scope.is_recompute,
                    call_reserve_fn=_reserve_gmm_replay,
                ):
                    hidden_states = self.mlp(hidden_states)
            else:
                hidden_states = self.mlp(hidden_states)
        finally:
            if latent_state is not None:
                _latent_replay_tls.state = prev_latent_state
    except BaseException:
        if prefetched or retry_banks or keep_prefetch_for_bwd:
            clear_prefetched_frozen_bank(prefetch_device)
        raise
    else:
        if (prefetched or retry_banks) and not keep_prefetch_for_bwd:
            clear_prefetched_frozen_bank(prefetch_device)
        if is_unckpt_prefetch:
            next_mlp_ref = getattr(_latent_replay_tls, "next_mlp_ref", None)
            next_mlp_mod = next_mlp_ref() if next_mlp_ref is not None else None
            if next_mlp_mod is not None and getattr(next_mlp_mod, "has_frozen_banks", False):
                next_banks = _cached_mlp_frozen_banks(next_mlp_mod)
                if next_banks:
                    try_prefetch_frozen_banks(
                        next_banks,
                        dtype,
                        n_tokens=n_tokens,
                        extra_headroom_bytes=dispatch_headroom + early_attn_headroom,
                        dual_extra_headroom_bytes=dispatch_headroom,
                        clear_existing=True,
                    )
    finally:
        _latent_replay_tls.min_free_bytes = prev_min_free
    if _can_fuse_ffn_residual(self, residual, hidden_states, check_env=False):
        width = self.post_feedforward_residual_gate.gate.numel()
        can_replay = (
            scope is not None
            and scope.is_reentrant
            and scope.grad_enabled
            and cache is None
            and not kwargs.get("output_hidden_states")
            and not getattr(getattr(self, "config", None), "output_hidden_states", False)
            and has_only_chaining_safe_hooks(self)
            and not torch.compiler.is_compiling()
            and not torch.is_anomaly_enabled()
            and not torch.is_inference_mode_enabled()
            and (not residual.is_cuda or not is_cuda_stream_capturing())
        )
        if (
            can_replay
            and scope.is_recompute
            and torch.is_grad_enabled()
            and (
                residual.requires_grad
                or hidden_states.requires_grad
                or self.post_feedforward_layernorm.weight.requires_grad
                or self.post_feedforward_residual_gate.gate.requires_grad
            )
        ):
            slot = scope.slot(self, "post_ffn_rstd")
            saved_rstd = slot.pop("rstd", None)
            if (
                saved_rstd is not None
                and saved_rstd.ndim == 1
                and saved_rstd.numel() == residual.numel() // width
                and saved_rstd.dtype == torch.float32
                and saved_rstd.device == residual.device
            ):
                hidden_states = replay_input_scaled_rms_norm_residual_gate(
                    residual.reshape(-1, width),
                    hidden_states.reshape(-1, width),
                    self.post_feedforward_layernorm.weight,
                    self.post_feedforward_residual_gate.gate,
                    saved_rstd,
                    self.post_feedforward_residual_gate.temperature,
                    self.post_feedforward_residual_gate.eps,
                ).view(residual.shape)
                return hidden_states
        rstd_slot = (
            scope.slot(self, "post_ffn_rstd")
            if (can_replay and not scope.is_recompute and not torch.is_grad_enabled())
            else None
        )
        hidden_states = input_scaled_rms_norm_residual_gate(
            residual.reshape(-1, width),
            hidden_states.reshape(-1, width),
            self.post_feedforward_layernorm.weight,
            self.post_feedforward_residual_gate.gate,
            self.post_feedforward_residual_gate.temperature,
            self.post_feedforward_residual_gate.eps,
            self.post_feedforward_layernorm.eps,
            rstd_slot=rstd_slot,
        ).view(residual.shape)
    else:
        hidden_states = self.post_feedforward_layernorm(hidden_states)
        hidden_states = self.post_feedforward_residual_gate(residual, hidden_states)
    return hidden_states


@takes_legacy_cache_names
def _decoder_layer_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    cache=None,
    **kwargs,
) -> torch.Tensor:
    cap_owned = begin_cuda_capture_scope(hidden_states.is_cuda)
    try:
        return _decoder_layer_forward_impl(
            self,
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            **kwargs,
        )
    finally:
        end_cuda_capture_scope(cap_owned)


@takes_legacy_cache_names
def _attention_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    attention_mask: torch.Tensor | None = None,
    cache=None,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if not _can_fuse_attention(self, hidden_states, position_embeddings):
        return UPSTREAM_ATTENTION_FORWARD(
            self,
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            cache=cache,
            **kwargs,
        )
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)
    cos, sin = position_embeddings if position_embeddings is not None else (None, None)
    q_scale = float(self.qk_scale_factor)

    scope = active_recompute_scope()
    attn_replay_slot: dict | None = None
    if (
        scope is not None
        and scope.is_reentrant
        and scope.grad_enabled
        and uses_direct_flash_replay()
        and cache is None
        and q_scale != 0.0
        and not (self.training and getattr(self, "attention_dropout", 0.0) != 0.0)
        and not torch.compiler.is_compiling()
        and not torch.is_inference_mode_enabled()
        and not is_cuda_stream_capturing()
    ):
        attn_replay_slot = scope.slot(self, "attn_proj_replay")

    attention_interface = modeling_muse_spark.ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, modeling_muse_spark.eager_attention_forward
    )
    use_flash_path = (
        cache is None
        and kwargs.get("head_mask") is None
        and not kwargs.get("output_attentions", False)
        and attention_interface is flash_attention.flash_attention_forward
    )
    can_ip_dqk = use_flash_path and not torch.is_anomaly_enabled()

    qkv_replayed = False
    if attn_replay_slot is not None and scope is not None:
        lora_args = _extract_attn_qkv_gate_lora_args(self, hidden_states)
        if lora_args is not None:
            lora_compute_dtype = _resolve_lora_dtype(lora_args[0], lora_args[9].dtype)
            lora_weight_sig = (
                lora_compute_dtype,
                tuple((p.shape, p.dtype, p.device, p._version) for p in lora_args[9:17]),
            )
            if not scope.is_recompute and not torch.is_grad_enabled():
                (q_raw, k_raw, v_raw, gate_logits), _, h_all, a_cat, b_cast, *_ = _fused_attn_proj_lora_fwd_impl(
                    *lora_args
                )
                q_4d = q_raw.view(hidden_shape)
                k_4d = k_raw.view(hidden_shape)
                n_tok = hidden_states.shape[0] * hidden_states.shape[1]
                # Never stash views aliasing live FSDP2 b_w when b_w.dtype == compute_dtype.
                stashed_b_cast = tuple(
                    b_t.detach() if raw_b.dtype != lora_compute_dtype else None
                    for raw_b, b_t in zip(lora_args[13:17], b_cast, strict=True)
                )
                qkv_bytes = (
                    q_4d.nbytes
                    + k_4d.nbytes
                    + v_raw.nbytes
                    + gate_logits.nbytes
                    + h_all.nbytes
                    + a_cat.nbytes
                    + sum(b_t.nbytes for b_t in stashed_b_cast if b_t is not None)
                    + n_tok * (q_4d.shape[2] + k_4d.shape[2]) * 4
                )
                qkv_lease = _reserve_spark_attn_replay_bytes(hidden_states.device, qkv_bytes)
                rstd_box: dict[str, torch.Tensor] | None = {} if qkv_lease is not None else None
                try:
                    query_states, key_states = qk_rms_norm_rope_bthd(
                        q_4d,
                        k_4d,
                        cos,
                        sin,
                        self.qk_norm.eps,
                        q_scale,
                        orthogonal_rope=True,
                        rstd_slot=rstd_box,
                    )
                    del q_raw, k_raw, q_4d, k_4d
                    if qkv_lease is not None:
                        if rstd_box is not None and "rstd" in rstd_box:
                            attn_replay_slot["qkv"] = (
                                query_states.detach(),
                                key_states.detach(),
                                v_raw.detach(),
                                gate_logits.detach(),
                                rstd_box["rstd"].detach(),
                                h_all.detach(),
                                a_cat.detach(),
                                stashed_b_cast,
                                lora_weight_sig,
                                qkv_lease,
                            )
                        else:
                            qkv_lease.release()
                except BaseException:
                    if qkv_lease is not None:
                        qkv_lease.release()
                    raise
                value_states = v_raw.view(hidden_shape)
                qkv_replayed = True
            elif scope.is_recompute and torch.is_grad_enabled():
                qkv_entry = attn_replay_slot.pop("qkv", None)
                if qkv_entry is not None:
                    (
                        saved_q_out,
                        saved_k_out,
                        saved_v,
                        saved_g,
                        saved_rstd,
                        saved_h_all,
                        saved_a_cat,
                        saved_b_cast,
                        saved_lora_sig,
                        qkv_lease,
                    ) = qkv_entry
                    qkv_lease.release()
                    if (
                        saved_q_out.shape[:2] == input_shape
                        and saved_q_out.shape[-1] == self.head_dim
                        and saved_q_out.dtype == hidden_states.dtype
                        and saved_q_out.device == hidden_states.device
                        and saved_v.shape[:2] == input_shape
                        and saved_g.shape[:2] == input_shape
                    ):
                        reused_a_cat = saved_a_cat if saved_lora_sig == lora_weight_sig else None
                        reused_b_cast = saved_b_cast if saved_lora_sig == lora_weight_sig else None
                        q_stub, k_stub, v_raw, gate_logits = _ReplayAttnProjLoRA.apply(
                            *lora_args,
                            saved_h_all,
                            saved_v,
                            saved_g,
                            saved_q_out.shape,
                            saved_k_out.shape,
                            reused_a_cat,
                            reused_b_cast,
                        )
                        query_states, key_states = replay_qk_rms_norm_rope_bthd(
                            q_stub,
                            k_stub,
                            saved_q_out,
                            saved_k_out,
                            saved_rstd,
                            cos,
                            sin,
                            q_scale,
                            in_place_dqk=can_ip_dqk,
                        )
                        value_states = v_raw.view(hidden_shape)
                        qkv_replayed = True
        elif hidden_states.shape[0] * hidden_states.shape[1] >= _MIN_PLAIN_ATTN_REPLAY_TOKENS:
            plain_ws = _extract_attn_qkv_gate_plain_weights(self, hidden_states)
            if plain_ws is not None:
                if not scope.is_recompute and not torch.is_grad_enabled():
                    with torch.amp.autocast(hidden_states.device.type, enabled=False):
                        q_raw, k_raw, v_raw, gate_logits = _project_qkv_gate_plain_fwd(hidden_states, *plain_ws)
                    q_4d = q_raw.view(hidden_shape)
                    k_4d = k_raw.view(hidden_shape)
                    rstd_box = {}
                    query_states, key_states = qk_rms_norm_rope_bthd(
                        q_4d,
                        k_4d,
                        cos,
                        sin,
                        self.qk_norm.eps,
                        q_scale,
                        orthogonal_rope=True,
                        rstd_slot=rstd_box,
                    )
                    del q_raw, k_raw, q_4d, k_4d
                    rstd = rstd_box.get("rstd")
                    if rstd is not None:
                        qkv_bytes = (
                            query_states.nbytes + key_states.nbytes + v_raw.nbytes + gate_logits.nbytes + rstd.nbytes
                        )
                        qkv_lease = _reserve_spark_attn_replay_bytes(hidden_states.device, qkv_bytes)
                        if qkv_lease is not None:
                            attn_replay_slot["qkv_plain"] = (
                                query_states.detach(),
                                key_states.detach(),
                                v_raw.detach(),
                                gate_logits.detach(),
                                rstd.detach(),
                                qkv_lease,
                            )
                    value_states = v_raw.view(hidden_shape)
                    qkv_replayed = True
                elif scope.is_recompute and torch.is_grad_enabled():
                    qkv_entry = attn_replay_slot.pop("qkv_plain", None)
                    if qkv_entry is not None:
                        saved_q_out, saved_k_out, saved_v, saved_g, saved_rstd, qkv_lease = qkv_entry
                        qkv_lease.release()
                        wq, wk, wv, wg = plain_ws
                        q_heads = wq.shape[0] // self.head_dim
                        kv_heads = wk.shape[0] // self.head_dim
                        n_tok = hidden_states.shape[0] * hidden_states.shape[1]
                        if (
                            saved_q_out.shape == (*input_shape, q_heads, self.head_dim)
                            and saved_q_out.dtype == hidden_states.dtype
                            and saved_q_out.device == hidden_states.device
                            and saved_k_out.shape == (*input_shape, kv_heads, self.head_dim)
                            and saved_k_out.dtype == hidden_states.dtype
                            and saved_k_out.device == hidden_states.device
                            and saved_v.shape == (*input_shape, wv.shape[0])
                            and saved_v.dtype == hidden_states.dtype
                            and saved_v.device == hidden_states.device
                            and saved_g.shape == (*input_shape, wg.shape[0])
                            and saved_g.dtype == hidden_states.dtype
                            and saved_g.device == hidden_states.device
                            and saved_rstd.ndim == 1
                            and saved_rstd.numel() == n_tok * (q_heads + kv_heads)
                            and saved_rstd.dtype == torch.float32
                            and saved_rstd.device == hidden_states.device
                            and (hidden_states.requires_grad or any(w.requires_grad for w in plain_ws))
                        ):
                            q_stub, k_stub, v_raw, gate_logits = _ReplayAttnProjPlain.apply(
                                hidden_states,
                                *plain_ws,
                                saved_v,
                                saved_g,
                                saved_q_out.shape,
                                saved_k_out.shape,
                            )
                            query_states, key_states = replay_qk_rms_norm_rope_bthd(
                                q_stub,
                                k_stub,
                                saved_q_out,
                                saved_k_out,
                                saved_rstd,
                                cos,
                                sin,
                                q_scale,
                                in_place_dqk=can_ip_dqk,
                            )
                            value_states = v_raw.view(hidden_shape)
                            qkv_replayed = True

    if not qkv_replayed:
        q_raw, k_raw, v_raw, gate_logits = _project_qkv_gate(self, hidden_states)
        query_states, key_states = qk_rms_norm_rope_bthd(
            q_raw.view(hidden_shape),
            k_raw.view(hidden_shape),
            cos,
            sin,
            self.qk_norm.eps,
            q_scale,
            orthogonal_rope=True,
            in_place_dqk=can_ip_dqk,
        )
        del q_raw, k_raw
        value_states = v_raw.view(hidden_shape)

    if use_flash_path:
        batch_size, seq_length = input_shape[0], input_shape[1]
        direct = resolve_direct_flash_call(
            self,
            self.config._attn_implementation,
            attention_mask,
            batch_size,
            seq_length,
            query_states,
            kwargs,
        )
        if direct is not None:
            flash_fn, call_kwargs, is_varlen = direct
            fa_margin = getattr(_latent_replay_tls, "fa_margin", None)
            fa_min_free = getattr(_latent_replay_tls, "min_free_bytes", None)
            if is_varlen:
                total_tokens = batch_size * seq_length
                attn_output = run_replayed_direct_flash(
                    self,
                    self.config._attn_implementation,
                    flash_fn,
                    query_states.view(total_tokens, -1, self.head_dim),
                    key_states.view(total_tokens, -1, self.head_dim),
                    value_states.view(total_tokens, -1, self.head_dim),
                    call_kwargs,
                    reserve_margin_bytes=fa_margin,
                    min_free_bytes=fa_min_free,
                )
            else:
                attn_output = run_replayed_direct_flash(
                    self,
                    self.config._attn_implementation,
                    flash_fn,
                    query_states,
                    key_states,
                    value_states,
                    call_kwargs,
                    reserve_margin_bytes=fa_margin,
                    min_free_bytes=fa_min_free,
                )
        else:
            is_causal = kwargs.get("is_causal")
            is_causal = is_causal if is_causal is not None else self.is_causal
            flash_kwargs = (
                {k: v for k, v in kwargs.items() if k not in _FLASH_EXPLICIT_KEYS}
                if (kwargs and not _FLASH_EXPLICIT_KEYS.isdisjoint(kwargs))
                else kwargs
            )
            attn_output = flash_attention._flash_attention_forward(
                query_states,
                key_states,
                value_states,
                attention_mask,
                query_length=seq_length,
                is_causal=is_causal,
                dropout=self.attention_dropout if self.training else 0.0,
                softmax_scale=self.scaling,
                sliding_window=self.sliding_window,
                use_top_left_mask=flash_attention._use_top_left_mask,
                target_dtype=flash_attention.get_target_dtype(query_states, self),
                attn_implementation=self.config._attn_implementation,
                layer_idx=self.layer_idx,
                **flash_kwargs,
            )
        attn_weights = None
    else:
        query_states = query_states.transpose(1, 2)
        key_states = key_states.transpose(1, 2)
        value_states = value_states.transpose(1, 2)
        if cache is not None:
            key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)
        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=self.attention_dropout if self.training else 0.0,
            scaling=self.scaling,
            sliding_window=self.sliding_window,
            **kwargs,
        )

    attn_output = _project_o_norm_gate_lora(
        self.o_proj,
        attn_output,
        gate_logits,
        self.o_norm.eps,
        input_shape,
        replay_slot=attn_replay_slot,
        is_recompute=bool(scope is not None and scope.is_recompute),
        reserve_margin_bytes=getattr(_latent_replay_tls, "o_proj_margin", 0),
    )
    return attn_output, attn_weights


def _hook_module_name(hook) -> str:
    owner = getattr(hook, "__self__", None)
    mod = getattr(owner, "__module__", None) or getattr(hook, "__module__", "")
    return mod if isinstance(mod, str) else ""


def _is_deterministic_hook(hook) -> bool:
    mod = _hook_module_name(hook)
    return (
        mod.startswith(("torch.distributed.", "halo.distributed.fsdp")) or mod == "transformers.utils.output_capturing"
    )


def _has_only_deterministic_hooks(module: nn.Module) -> bool:
    return has_only_chaining_safe_hooks(module)


def _is_rng_free_decoder_layer(layer: nn.Module) -> bool:
    if (
        nn.modules.module._global_forward_hooks
        or nn.modules.module._global_forward_pre_hooks
        or getattr(getattr(layer, "self_attn", None), "attention_dropout", 0.0) != 0
        or getattr(getattr(layer, "mlp", None), "router_jitter_noise", 0.0) != 0
    ):
        return False
    for mod in layer.modules():
        if isinstance(mod, nn.modules.dropout._DropoutNd) and mod.p > 0:
            return False
        if getattr(mod, "stochastic_rounding", False):
            return False
        for table in (mod._forward_hooks, mod._forward_pre_hooks):
            for hook in table.values():
                if not _is_deterministic_hook(hook):
                    return False
    return True


def _install_rng_free_ckpt(layer: nn.Module) -> None:
    """Wrap an RNG-free decoder layer's default checkpoint callable with ``preserve_rng_state=False`` so GC skips
    per-layer CPU/CUDA RNG state save/restore while keeping ``_ep_scoped`` and ``__wrapped__`` intact."""
    if torch.compiler.is_compiling() or not getattr(layer, "gradient_checkpointing", False):
        return
    ckpt = getattr(layer, "_gradient_checkpointing_func", None)
    if not callable(ckpt) or getattr(ckpt, _NO_RNG_CKPT_ATTR, False):
        return
    inner = ckpt
    while hasattr(inner, "__wrapped__"):
        inner = inner.__wrapped__
    is_default_ckpt = inner is torch_checkpoint.checkpoint or (
        isinstance(inner, functools.partial)
        and inner.func is torch_checkpoint.checkpoint
        and "preserve_rng_state" not in inner.keywords
    )
    if not is_default_ckpt or not _is_rng_free_decoder_layer(layer):
        return

    @functools.wraps(ckpt)
    def _ckpt_no_rng(*args, **kwargs):
        if (
            "preserve_rng_state" not in kwargs
            and not nn.modules.module._global_forward_hooks
            and not nn.modules.module._global_forward_pre_hooks
            and _has_only_deterministic_hooks(layer)
        ):
            kwargs["preserve_rng_state"] = False
        return ckpt(*args, **kwargs)

    if hasattr(ckpt, "_ep_scoped"):
        _ckpt_no_rng._ep_scoped = ckpt._ep_scoped
    setattr(_ckpt_no_rng, _NO_RNG_CKPT_ATTR, True)
    layer._gradient_checkpointing_func = _ckpt_no_rng


def _resolve_synthesized_rotary(
    model: nn.Module, inputs_embeds: torch.Tensor, *, seq_len: int | None = None
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """Return ``(position_ids, (cos, sin))`` for ``position_ids=None``, caching the high-water ``(max_seq_len,
    device, dtype)`` entry and slicing ``[:, :seq_len]`` for shorter variable-length batches."""
    seq_len = inputs_embeds.shape[1] if seq_len is None else seq_len
    device = inputs_embeds.device
    dtype = inputs_embeds.dtype
    rotary_emb = model.rotary_emb
    inv_freq = getattr(rotary_emb, "inv_freq", None)
    can_cache = (
        not torch.compiler.is_compiling()
        and not torch.is_inference_mode_enabled()
        and type(rotary_emb) is modeling_muse_spark.MuseSparkTextRotaryEmbedding
        and getattr(rotary_emb, "rope_type", "default") != "dynamic"
        and not _has_hooks(rotary_emb)
        and isinstance(inv_freq, torch.Tensor)
        and not inv_freq.requires_grad
        and not inv_freq.is_inference()
        and (device.type != "cuda" or not is_cuda_stream_capturing())
    )
    key = None
    if can_cache:
        key = (
            device,
            dtype,
            inv_freq.data_ptr(),
            inv_freq._version,
            getattr(rotary_emb, "attention_scaling", None),
        )
        cached = getattr(model, _ROTARY_CACHE_ATTR, None)
        if cached is not None and cached[0] == key:
            _, cached_len, pos_ids, pos_ver, cos, cos_ver, sin, sin_ver = cached
            if (
                seq_len <= cached_len
                and pos_ids._version == pos_ver
                and cos._version == cos_ver
                and sin._version == sin_ver
            ):
                if seq_len == cached_len:
                    return pos_ids, (cos, sin)
                pos_slice = pos_ids[:, :seq_len]
                mark_unpacked_position_ids(pos_slice)
                return pos_slice, (cos[:, :seq_len], sin[:, :seq_len])

    position_ids = torch.arange(seq_len, device=device).unsqueeze(0)
    mark_unpacked_position_ids(position_ids)
    position_embeddings = rotary_emb(inputs_embeds, position_ids)
    if (
        can_cache
        and getattr(rotary_emb, "inv_freq", None) is inv_freq
        and inv_freq.data_ptr() == key[2]
        and inv_freq._version == key[3]
        and isinstance(position_embeddings, tuple)
        and len(position_embeddings) == 2
        and isinstance(position_embeddings[0], torch.Tensor)
        and isinstance(position_embeddings[1], torch.Tensor)
        and not position_embeddings[0].requires_grad
        and not position_embeddings[1].requires_grad
        and not position_ids.is_inference()
        and not position_embeddings[0].is_inference()
        and not position_embeddings[1].is_inference()
    ):
        cos, sin = position_embeddings
        setattr(
            model,
            _ROTARY_CACHE_ATTR,
            (key, seq_len, position_ids, position_ids._version, cos, cos._version, sin, sin._version),
        )
    return position_ids, position_embeddings


def _build_model_forward(original):
    @takes_legacy_cache_names
    @functools.wraps(original)
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool | None = None,
        **kwargs,
    ) -> MoeModelOutputWithPast:
        use_cache_eff = bool(getattr(self.config, "use_cache", False)) if use_cache is None else bool(use_cache)
        if (
            not uses_muse_spark_kernels()
            or cache is not None
            or use_cache_eff
            or kwargs.get("output_hidden_states")
            or kwargs.get("output_attentions")
            or kwargs.get("output_router_logits")
            or kwargs.get("return_dict") is False
            or not getattr(self.config, "use_return_dict", True)
            or getattr(self.config, "output_hidden_states", False)
            or getattr(self.config, "output_attentions", False)
            or getattr(self.config, "output_router_logits", False)
            or (input_ids is None) ^ (inputs_embeds is not None)
        ):
            return original(
                self,
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                **kwargs,
            )

        for key in ("return_dict", "output_hidden_states", "output_attentions", "output_router_logits"):
            kwargs.pop(key, None)

        layers = self.layers[: self.config.num_hidden_layers]
        n_layers = len(layers)
        grad_enabled = torch.is_grad_enabled()
        position_ids_was_none = position_ids is None
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None

        unpad_indices: torch.Tensor | None = None
        unpad_mask_bool: torch.Tensor | None = None
        unpad_keep_tail = 0
        unpad_kept_active = 0
        layer_kwargs = kwargs
        layer_position_ids = position_ids
        hooks_preverified = is_unpad_subtree_hooks_verified(self)

        pre_embed_done = False
        if (
            inputs_embeds is None
            and input_ids is not None
            and input_ids.is_cuda
            and input_ids.ndim == 2
            and not isinstance(attention_mask, dict)
            and self.config._attn_implementation in _DIRECT_FLASH_IMPLS
            and getattr(self.config, "attn_logit_softcapping", None) is None
            and self.training
            and grad_enabled
            and not torch.compiler.is_compiling()
            and input_ids.numel() >= WHOLE_BACKBONE_UNPAD_MIN_TOKENS
            and torch.is_tensor(attention_mask)
            and attention_mask.is_cuda
            and attention_mask.ndim == 2
            and not attention_mask.is_floating_point()
            and attention_mask.shape == input_ids.shape
            and (has_pending_async_unpad_stats(attention_mask) or not is_memoized_all_ones_mask(attention_mask))
            and "cu_seq_lens_q" not in kwargs
            and "cu_seq_lens_k" not in kwargs
            and not is_cuda_stream_capturing()
            and n_layers > 0
            and isinstance(self.embed_tokens, nn.Embedding)
            and getattr(self.embed_tokens, "weight", None) is not None
            and self.embed_tokens.weight.is_cuda
            and (hooks_preverified or not _has_non_fsdp_hooks(self.embed_tokens))
            and isinstance(self.norm, (_UPSTREAM_RMS_NORM_CLS, modeling_muse_spark.MuseSparkRMSNorm, nn.Identity))
            and (hooks_preverified or not _has_non_fsdp_hooks(self.norm))
            and all(
                type(layer.self_attn) is modeling_muse_spark.MuseSparkTextAttention
                and (hooks_preverified or has_only_unpad_safe_subtree_hooks(layer))
                and getattr(layer.mlp, "_forced_topk_indices", None) is None
                and not getattr(layer.mlp, "_capture_routing", False)
                for layer in layers
            )
            and (
                position_ids_was_none
                or (position_ids.ndim == 2 and not flash_utils._is_packed_sequence(position_ids, input_ids.shape[0]))
            )
        ):
            orig_bsz, orig_seq = input_ids.shape[0], input_ids.shape[1]
            keep_tail = get_unpad_logits_to_keep()
            mask_bool, seqlens, n_real, max_seqlen, min_seqlen, safe_pad, n_kept_active = resolve_unpad_stats(
                attention_mask, keep_tail
            )
            total_tokens = orig_bsz * orig_seq
            if n_real == total_tokens:
                inputs_embeds = self.embed_tokens(input_ids)
                if position_ids_was_none:
                    position_ids, position_embeddings = _resolve_synthesized_rotary(self, inputs_embeds)
                    layer_position_ids = position_ids
                hidden_states = inputs_embeds
                causal_mask_mapping = {"full_attention": None, "sliding_attention": None}
                pre_embed_done = True
            elif safe_pad and min_seqlen > 0 and 0 < n_real <= int(WHOLE_BACKBONE_UNPAD_MAX_KEEP_RATIO * total_tokens):
                unpad_indices = build_true_indices_sync_free(mask_bool, n_real)
                unpad_mask_bool = mask_bool
                unpad_keep_tail = keep_tail
                unpad_kept_active = n_kept_active
                cu_seqlens = F.pad(torch.cumsum(seqlens, dim=0, dtype=torch.int32), (1, 0))
                packed_ids = input_ids.reshape(total_tokens).index_select(0, unpad_indices).unsqueeze(0)
                hidden_states = self.embed_tokens(packed_ids)
                if position_ids_was_none:
                    _, synth_rotary = _resolve_synthesized_rotary(self, hidden_states, seq_len=orig_seq)
                    position_embeddings = gather_unpad_rotary(synth_rotary, unpad_indices, orig_bsz, orig_seq)
                elif getattr(self.rotary_emb, "rope_type", "default") != "dynamic":
                    unpad_pos_ids = (
                        position_ids[0].index_select(0, unpad_indices.remainder(orig_seq))
                        if position_ids.shape[0] == 1
                        else position_ids.reshape(total_tokens).index_select(0, unpad_indices)
                    ).unsqueeze(0)
                    position_embeddings = self.rotary_emb(hidden_states, unpad_pos_ids)
                else:
                    position_embeddings = gather_unpad_rotary(
                        self.rotary_emb(hidden_states, position_ids), unpad_indices, orig_bsz, orig_seq
                    )
                layer_position_ids = None
                layer_kwargs = {
                    **kwargs,
                    "cu_seq_lens_q": cu_seqlens,
                    "cu_seq_lens_k": cu_seqlens,
                    "max_length_q": max_seqlen,
                    "max_length_k": max_seqlen,
                }
                causal_mask_mapping = {"full_attention": None, "sliding_attention": None}
                pre_embed_done = True
            else:
                inputs_embeds = self.embed_tokens(input_ids)
                if position_ids_was_none:
                    position_ids, position_embeddings = _resolve_synthesized_rotary(self, inputs_embeds)
                    layer_position_ids = position_ids
                hidden_states = inputs_embeds
                mask_kwargs = {
                    "config": self.config,
                    "inputs_embeds": inputs_embeds,
                    "attention_mask": attention_mask,
                    "cache": cache,
                    "position_ids": position_ids,
                }
                causal_mask_mapping = {
                    "full_attention": modeling_muse_spark.create_causal_mask(**mask_kwargs),
                    "sliding_attention": modeling_muse_spark.create_sliding_window_causal_mask(**mask_kwargs),
                }
                pre_embed_done = True

        if not pre_embed_done:
            if inputs_embeds is None:
                inputs_embeds = self.embed_tokens(input_ids)
            if position_ids_was_none:
                position_ids, position_embeddings = _resolve_synthesized_rotary(self, inputs_embeds)
                layer_position_ids = position_ids
            hidden_states = inputs_embeds
            orig_bsz, orig_seq = hidden_states.shape[0], hidden_states.shape[1]
            unpad_candidate = (
                self.config._attn_implementation in _DIRECT_FLASH_IMPLS
                and getattr(self.config, "attn_logit_softcapping", None) is None
                and self.training
                and grad_enabled
                and not torch.compiler.is_compiling()
                and hidden_states.is_cuda
                and hidden_states.ndim == 3
                and orig_bsz * orig_seq >= WHOLE_BACKBONE_UNPAD_MIN_TOKENS
                and torch.is_tensor(attention_mask)
                and attention_mask.is_cuda
                and attention_mask.ndim == 2
                and not attention_mask.is_floating_point()
                and attention_mask.shape == (orig_bsz, orig_seq)
                and "cu_seq_lens_q" not in kwargs
                and "cu_seq_lens_k" not in kwargs
                and not is_cuda_stream_capturing()
                and n_layers > 0
                and isinstance(self.norm, (_UPSTREAM_RMS_NORM_CLS, modeling_muse_spark.MuseSparkRMSNorm, nn.Identity))
                and (hooks_preverified or not _has_non_fsdp_hooks(self.norm))
                and all(
                    type(layer.self_attn) is modeling_muse_spark.MuseSparkTextAttention
                    and (hooks_preverified or has_only_unpad_safe_subtree_hooks(layer))
                    and getattr(layer.mlp, "_forced_topk_indices", None) is None
                    and not getattr(layer.mlp, "_capture_routing", False)
                    for layer in layers
                )
                and (
                    position_ids_was_none
                    or (position_ids.ndim == 2 and not flash_utils._is_packed_sequence(position_ids, orig_bsz))
                )
            )
            if isinstance(attention_mask, dict):
                causal_mask_mapping = attention_mask
            elif self.config._attn_implementation in _DIRECT_FLASH_IMPLS and (
                attention_mask is None
                or (
                    not (unpad_candidate and has_pending_async_unpad_stats(attention_mask))
                    and torch.is_tensor(attention_mask)
                    and attention_mask.ndim == 2
                    and attention_mask.shape == hidden_states.shape[:2]
                    and is_memoized_all_ones_mask(attention_mask)
                )
            ):
                causal_mask_mapping = {"full_attention": None, "sliding_attention": None}
            elif unpad_candidate:
                keep_tail = get_unpad_logits_to_keep()
                mask_bool, seqlens, n_real, max_seqlen, min_seqlen, safe_pad, n_kept_active = resolve_unpad_stats(
                    attention_mask, keep_tail
                )
                total_tokens = orig_bsz * orig_seq
                if n_real == total_tokens:
                    causal_mask_mapping = {"full_attention": None, "sliding_attention": None}
                elif (
                    safe_pad
                    and min_seqlen > 0
                    and 0 < n_real <= int(WHOLE_BACKBONE_UNPAD_MAX_KEEP_RATIO * total_tokens)
                ):
                    unpad_indices = build_true_indices_sync_free(mask_bool, n_real)
                    unpad_mask_bool = mask_bool
                    unpad_keep_tail = keep_tail
                    unpad_kept_active = n_kept_active
                    cu_seqlens = F.pad(torch.cumsum(seqlens, dim=0, dtype=torch.int32), (1, 0))
                    hidden_states = (
                        hidden_states.reshape(total_tokens, hidden_states.shape[-1])
                        .index_select(0, unpad_indices)
                        .unsqueeze(0)
                    )
                    if position_embeddings is not None:
                        position_embeddings = gather_unpad_rotary(
                            position_embeddings, unpad_indices, orig_bsz, orig_seq
                        )
                    elif getattr(self.rotary_emb, "rope_type", "default") != "dynamic":
                        unpad_pos_ids = (
                            position_ids[0].index_select(0, unpad_indices.remainder(orig_seq))
                            if position_ids.shape[0] == 1
                            else position_ids.reshape(total_tokens).index_select(0, unpad_indices)
                        ).unsqueeze(0)
                        position_embeddings = self.rotary_emb(hidden_states, unpad_pos_ids)
                    else:
                        position_embeddings = gather_unpad_rotary(
                            self.rotary_emb(hidden_states, position_ids), unpad_indices, orig_bsz, orig_seq
                        )
                    layer_position_ids = None
                    layer_kwargs = {
                        **kwargs,
                        "cu_seq_lens_q": cu_seqlens,
                        "cu_seq_lens_k": cu_seqlens,
                        "max_length_q": max_seqlen,
                        "max_length_k": max_seqlen,
                    }
                    causal_mask_mapping = {"full_attention": None, "sliding_attention": None}
                else:
                    mask_kwargs = {
                        "config": self.config,
                        "inputs_embeds": inputs_embeds,
                        "attention_mask": attention_mask,
                        "cache": cache,
                        "position_ids": position_ids,
                    }
                    causal_mask_mapping = {
                        "full_attention": modeling_muse_spark.create_causal_mask(**mask_kwargs),
                        "sliding_attention": modeling_muse_spark.create_sliding_window_causal_mask(**mask_kwargs),
                    }
            else:
                mask_kwargs = {
                    "config": self.config,
                    "inputs_embeds": inputs_embeds,
                    "attention_mask": attention_mask,
                    "cache": cache,
                    "position_ids": position_ids,
                }
                causal_mask_mapping = {
                    "full_attention": modeling_muse_spark.create_causal_mask(**mask_kwargs),
                    "sliding_attention": modeling_muse_spark.create_sliding_window_causal_mask(**mask_kwargs),
                }

        if position_embeddings is None:
            position_embeddings = self.rotary_emb(hidden_states, position_ids)

        ckpt_from = [0] * (n_layers + 1)
        for idx in range(n_layers - 1, -1, -1):
            ckpt_from[idx] = ckpt_from[idx + 1] + (1 if getattr(layers[idx], "gradient_checkpointing", False) else 0)
        layer_refs = [weakref.ref(layer) for layer in layers]
        mlp_refs = [weakref.ref(layer.mlp) if getattr(layer, "mlp", None) is not None else None for layer in layers]
        prev_rem_ckpt = getattr(_latent_replay_tls, "rem_ckpt", None)
        prev_layer_ref_saved = getattr(_latent_replay_tls, "prev_layer_ref", None)
        prev_mlp_ref_saved = getattr(_latent_replay_tls, "prev_mlp_ref", None)
        prev_next_mlp_saved = getattr(_latent_replay_tls, "next_mlp_ref", None)
        try:
            for i, decoder_layer in enumerate(layers):
                if grad_enabled and getattr(decoder_layer, "gradient_checkpointing", False):
                    _install_rng_free_ckpt(decoder_layer)
                _latent_replay_tls.rem_ckpt = ckpt_from[i + 1]
                _latent_replay_tls.prev_layer_ref = layer_refs[i - 1] if i > 0 else None
                _latent_replay_tls.prev_mlp_ref = mlp_refs[i - 1] if i > 0 else None
                _latent_replay_tls.next_mlp_ref = mlp_refs[i + 1] if i + 1 < n_layers else None
                hidden_states = decoder_layer(
                    hidden_states,
                    attention_mask=causal_mask_mapping[self.config.layer_types[i]],
                    position_embeddings=position_embeddings if self.config.layer_rope_theta[i] else None,
                    position_ids=layer_position_ids,
                    cache=cache,
                    **layer_kwargs,
                )
        finally:
            _latent_replay_tls.rem_ckpt = prev_rem_ckpt
            _latent_replay_tls.prev_layer_ref = prev_layer_ref_saved
            _latent_replay_tls.prev_mlp_ref = prev_mlp_ref_saved
            _latent_replay_tls.next_mlp_ref = prev_next_mlp_saved

        hidden_states = self.norm(hidden_states)
        if unpad_indices is not None:
            eff_keep = min(orig_seq, unpad_keep_tail) if unpad_keep_tail > 0 else 0
            if (
                is_packed_unpad_tail_allowed()
                and unpad_mask_bool is not None
                and eff_keep > 0
                and hidden_states.is_cuda
                and 0 < unpad_kept_active <= int(WHOLE_BACKBONE_UNPAD_MAX_KEEP_RATIO * orig_bsz * eff_keep)
            ):
                record_unpad_result(
                    hidden_states,
                    unpad_mask_bool,
                    unpad_keep_tail,
                    unpad_kept_active,
                    packed_indices=unpad_indices,
                    orig_shape=(orig_bsz, orig_seq),
                )
            else:
                hidden_states = scatter_unpad_hidden(hidden_states, unpad_indices, orig_bsz, orig_seq)
                if unpad_mask_bool is not None:
                    record_unpad_result(hidden_states, unpad_mask_bool, unpad_keep_tail, unpad_kept_active)
        return MoeModelOutputWithPast(last_hidden_state=hidden_states, cache=cache)

    setattr(forward, _MODEL_FORWARD_ATTR, True)
    setattr(forward, USES_UNPAD_STATS_ATTR, True)
    return forward


def _collect_muse_spark_warmup_units(model: nn.Module) -> list[Callable[[], None]]:
    """Collect reachable Muse Spark Triton warm-up units so :func:`warm_registered_kernels` pools and rank-rotates
    them together with head/CE warm-ups across ranks. Rank-local, no collective."""
    if not uses_muse_spark_kernels() or not torch.cuda.is_available():
        return []
    hints = current_warmup_hints()
    allow_cpu_staged = (
        hints.use_peft is not None
        or hints.has_images is not None
        or hints.needs_varlen is not None
        or hints.uses_head_ce is not None
        or hints.needs_full_logits is not None
    )
    default_dev: torch.device | None = None
    by_device: dict[tuple[torch.device, torch.dtype], tuple[set, set, set, set, set, set, set, set, set]] = {}
    ep_routers_by_device: dict[torch.device, set[tuple[int, int, int]]] = {}

    def _bucket(device: torch.device, dtype: torch.dtype):
        return by_device.setdefault((device, dtype), (set(), set(), set(), set(), set(), set(), set(), set(), set()))

    def _target_dev(tensor: torch.Tensor) -> torch.device | None:
        nonlocal default_dev
        if tensor.is_meta:
            return None
        if tensor.is_cuda:
            return tensor.device
        if not allow_cpu_staged:
            return None
        if default_dev is None:
            default_dev = torch.device(f"cuda:{torch.cuda.current_device()}")
        return default_dev

    # Identify norms and gates that decoder layers always run through a fused kernel, so standalone fallback kernels
    # are not needlessly compiled on cold startup.
    fused_submodules: set[int] = set()
    for module in model.modules():
        if isinstance(module, modeling_muse_spark.MuseSparkTextDecoderLayer):
            attn_gate = module.post_attention_residual_gate.gate
            if (
                attn_gate.dtype in _SUPPORTED_DTYPES
                and _is_plain_tensor(attn_gate)
                and (dev := _target_dev(attn_gate)) is not None
            ):
                fused_submodules.add(id(module.post_attention_residual_gate))
                pre_w = getattr(module.pre_feedforward_layernorm, "weight", None)
                if (
                    attn_gate.numel() <= MAX_SINGLE_PASS_NORM
                    and pre_w is not None
                    and not pre_w.is_meta
                    and pre_w.dtype == attn_gate.dtype
                    and _is_plain_tensor(pre_w)
                ):
                    _bucket(dev, attn_gate.dtype)[6].add(
                        (
                            attn_gate.numel(),
                            float(module.post_attention_residual_gate.temperature),
                            float(module.post_attention_residual_gate.eps),
                            float(module.post_attention_layernorm.eps),
                            float(module.pre_feedforward_layernorm.eps),
                        )
                    )
                else:
                    _bucket(dev, attn_gate.dtype)[3].add(
                        (
                            attn_gate.numel(),
                            float(module.post_attention_residual_gate.temperature),
                            float(module.post_attention_residual_gate.eps),
                            float(module.post_attention_layernorm.eps),
                        )
                    )
            ffn_gate = module.post_feedforward_residual_gate.gate
            ffn_w = getattr(module.post_feedforward_layernorm, "weight", None)
            if (
                ffn_gate.dtype in _SUPPORTED_DTYPES
                and _is_plain_tensor(ffn_gate)
                and ffn_w is not None
                and not ffn_w.is_meta
                and ffn_w.dtype == ffn_gate.dtype
                and _is_plain_tensor(ffn_w)
                and (dev := _target_dev(ffn_gate)) is not None
            ):
                fused_submodules.add(id(module.post_feedforward_residual_gate))
                fused_submodules.add(id(module.post_feedforward_layernorm))
                _bucket(dev, ffn_gate.dtype)[4].add(
                    (
                        ffn_gate.numel(),
                        float(module.post_feedforward_residual_gate.temperature),
                        float(module.post_feedforward_residual_gate.eps),
                        float(module.post_feedforward_layernorm.eps),
                    )
                )
        elif isinstance(module, modeling_muse_spark.MuseSparkTextAttention):
            q_base = getattr(module.q_proj, "base_layer", module.q_proj)
            k_base = getattr(module.k_proj, "base_layer", module.k_proj)
            q_weight = getattr(q_base, "weight", None)
            k_weight = getattr(k_base, "weight", None)
            if (
                q_weight is not None
                and k_weight is not None
                and not k_weight.is_meta
                and q_weight.dtype in _SUPPORTED_DTYPES
                and (dev := _target_dev(q_weight)) is not None
            ):
                mesh = getattr(q_weight, "device_mesh", None)
                mesh_dims = getattr(mesh, "mesh_dim_names", None) or ()
                tp_size = mesh["tp"].size() if "tp" in mesh_dims else 1
                n_q = q_weight.shape[0] // (module.head_dim * tp_size)
                n_k = k_weight.shape[0] // (module.head_dim * tp_size)
                if n_q > 0 and n_k > 0:
                    _bucket(dev, q_weight.dtype)[5].add((n_q, n_k, module.head_dim, float(module.qk_norm.eps)))
        else:
            # Duck-type EP MuseSpark MoE layers without importing halo.distributed: their experts container holds
            # post_expert_norm as a ModuleDict entry and fuses it into post-expert unpermute rather than calling it
            # standalone, and their frozen fp32 gate runs the split-3 router kernels.
            experts = getattr(module, "experts", None)
            if isinstance(experts, nn.ModuleDict) and "post_expert_norm" in experts:
                pen = experts["post_expert_norm"]
                pen_w = getattr(pen, "weight", None)
                top_k = getattr(module, "top_k", None)
                pre_proj_w = getattr(getattr(module, "pre_expert_proj", None), "weight", None)
                act_dtype = (
                    pre_proj_w.dtype
                    if (pre_proj_w is not None and not pre_proj_w.is_meta and pre_proj_w.dtype in _SUPPORTED_DTYPES)
                    else (pen_w.dtype if pen_w is not None else None)
                )
                if (
                    isinstance(pen, modeling_muse_spark.MuseSparkTextInputScaledRMSNorm)
                    and pen_w is not None
                    and not pen_w.is_meta
                    and pen_w.dtype in _SUPPORTED_DTYPES
                    and act_dtype in _SUPPORTED_DTYPES
                    and _is_plain_tensor(pen_w)
                    and isinstance(top_k, int)
                    and top_k > 0
                    and pen_w.numel() <= MAX_FUSED_POST_EXPERT_HIDDEN
                    and (dev := _target_dev(pen_w)) is not None
                ):
                    if getattr(module, "_use_grouped_mm", False):
                        fused_submodules.add(id(pen))
                    _bucket(dev, act_dtype)[7].add((pen_w.numel(), top_k, float(pen.eps), pen_w.dtype))
                pre_norm = getattr(module, "pre_expert_norm", None)
                pre_norm_w = getattr(pre_norm, "weight", None)
                if (
                    isinstance(pre_norm, _UPSTREAM_RMS_NORM_CLS)
                    and getattr(pre_norm, "with_scale", True)
                    and pre_norm_w is not None
                    and not pre_norm_w.is_meta
                    and pre_norm_w.dtype in _SUPPORTED_DTYPES
                    and _is_plain_tensor(pre_norm_w)
                    and pre_norm_w.ndim == 1
                    and pre_norm_w.numel() <= MAX_SINGLE_PASS_NORM
                    and (dev := _target_dev(pre_norm_w)) is not None
                ):
                    _bucket(dev, pre_norm_w.dtype)[8].add((pre_norm_w.numel(), float(pre_norm.eps)))
                gate = getattr(module, "gate", None)
                gw = getattr(gate, "weight", None)
                if (
                    gw is not None
                    and not gw.is_meta
                    and gw.ndim == 2
                    and gw.dtype == torch.float32
                    and _is_plain_tensor(gw)
                    and gw.shape[0] <= 1024
                    and (hints.use_peft is True or not gw.requires_grad)
                    and isinstance(top_k, int)
                    and top_k > 0
                    and (dev := _target_dev(gw)) is not None
                ):
                    ep_routers_by_device.setdefault(dev, set()).add((int(gw.shape[0]), int(gw.shape[1]), top_k))

    for module in model.modules():
        if id(module) in fused_submodules:
            continue
        if isinstance(module, modeling_muse_spark.MuseSparkTextCenteredRMSNorm):
            param = module.weight
            if (
                param.dtype in _SUPPORTED_DTYPES
                and _is_plain_tensor(param)
                and (dev := _target_dev(param)) is not None
            ):
                _bucket(dev, param.dtype)[0].add((param.numel(), float(module.eps)))
        elif isinstance(module, modeling_muse_spark.MuseSparkTextInputScaledRMSNorm):
            param = module.weight
            if (
                param.dtype in _SUPPORTED_DTYPES
                and _is_plain_tensor(param)
                and (dev := _target_dev(param)) is not None
            ):
                _bucket(dev, param.dtype)[1].add((param.numel(), float(module.eps)))
        elif isinstance(module, modeling_muse_spark.MuseSparkResidualGate):
            param = module.gate
            if (
                param.dtype in _SUPPORTED_DTYPES
                and _is_plain_tensor(param)
                and (dev := _target_dev(param)) is not None
            ):
                _bucket(dev, param.dtype)[2].add((param.numel(), float(module.temperature), float(module.eps)))
    units: list[Callable[[], None]] = []
    for (device, dtype), (
        centered,
        input_scaled,
        residual,
        attn_res,
        ffn_res,
        attn_heads,
        attn_res_pre_ffn,
        ep_unpermute,
        weighted_norms,
    ) in sorted(by_device.items(), key=str):
        if hints.use_peft is True:
            warm_trainable, warm_frozen = False, True
        elif hints.use_peft is False:
            warm_trainable, warm_frozen = True, False
        else:
            has_trainable_norm = any(
                getattr(m, "weight", getattr(m, "gate", None)).requires_grad
                for m in model.modules()
                if isinstance(
                    m,
                    (
                        modeling_muse_spark.MuseSparkTextCenteredRMSNorm,
                        modeling_muse_spark.MuseSparkTextInputScaledRMSNorm,
                        modeling_muse_spark.MuseSparkResidualGate,
                    ),
                )
                and getattr(m, "weight", getattr(m, "gate", None)) is not None
            )
            has_frozen_norm = any(
                not getattr(m, "weight", getattr(m, "gate", None)).requires_grad
                for m in model.modules()
                if isinstance(
                    m,
                    (
                        modeling_muse_spark.MuseSparkTextCenteredRMSNorm,
                        modeling_muse_spark.MuseSparkTextInputScaledRMSNorm,
                        modeling_muse_spark.MuseSparkResidualGate,
                    ),
                )
                and getattr(m, "weight", getattr(m, "gate", None)) is not None
            )
            warm_trainable = has_trainable_norm or not has_frozen_norm
            warm_frozen = has_frozen_norm or not has_trainable_norm
        ep_routers = ep_routers_by_device.pop(device, set()) if dtype == torch.bfloat16 else frozenset()
        units.extend(
            build_muse_spark_warmup_units(
                device,
                dtype,
                dtype,
                centered,
                input_scaled,
                residual,
                attn_res,
                ffn_res,
                attn_heads,
                attn_res_pre_ffn,
                weighted_layouts=weighted_norms,
                ep_unpermute_layouts=ep_unpermute,
                ep_router_layouts=ep_routers,
                warm_trainable=warm_trainable,
                warm_frozen=warm_frozen,
                warm_frozen_res=hints.input_requires_grad is not True,
                warm_no_grad=hints.needs_no_grad is not False,
                warm_ffn_res_plain_ng=hints.reentrant_lora_no_eval is not True,
                warm_frozen_sw=hints.input_requires_grad is not True,
                lora_rank=hints.lora_rank or 32,
                max_seq_len=hints.max_seq_len,
                max_batch_size=hints.max_batch_size,
                min_batch_size=hints.min_batch_size,
                per_row_position_ids=hints.per_row_position_ids,
            )
        )
        if centered and warm_frozen and dtype in (torch.bfloat16, torch.float16):
            h_warm = max(h for h, _ in centered)
            r_tot = 4 * (hints.lora_rank or 32)

            def _warm_spark_lora_da(dev=device, dt=dtype, h=h_warm, r=r_tot):
                x_t = torch.zeros((2048, h), device=dev, dtype=dt)
                w_t = torch.zeros((h,), device=dev, dtype=dt)
                rstd_t = torch.ones((2048,), device=dev, dtype=torch.float32)
                dh_t = torch.zeros((2048, r), device=dev, dtype=dt)
                centered_rms_norm_lora_da_bwd(x_t, w_t, rstd_t, dh_t, a_param_dtype=dt, add_in_weight_dtype=True)

            units.append(_warm_spark_lora_da)
    return units


def warm_muse_spark(model: nn.Module) -> None:
    """Compile every reachable Muse Spark Triton kernel that ``model``'s CUDA modules will launch, so no step compiles
    mid-run. Rank-local, no collective; a no-op with the knob off."""
    for unit in rotate_units_for_local_rank(_collect_muse_spark_warmup_units(model)):
        unit()


def apply_muse_spark_patches() -> None:
    """Idempotent."""
    rms = _UPSTREAM_RMS_NORM_CLS
    if not getattr(rms.forward, _PATCHED_ATTR, False):
        verify_upstream_parameters(rms.forward, ("self", "hidden_states"), "_rms_norm_forward")
        setattr(_rms_norm_forward, _PATCHED_ATTR, True)
        patch_layer_forward(rms, _rms_norm_forward)

    gate = modeling_muse_spark.MuseSparkResidualGate
    if not getattr(gate.forward, _PATCHED_ATTR, False):
        verify_upstream_parameters(gate.forward, ("self", "residual", "hidden_states"), "_residual_gate_forward")
        setattr(_residual_gate_forward, _PATCHED_ATTR, True)
        patch_layer_forward(gate, _residual_gate_forward)

    centered = modeling_muse_spark.MuseSparkTextCenteredRMSNorm
    if not getattr(centered.forward, _PATCHED_ATTR, False):
        verify_upstream_parameters(centered.forward, ("self", "x"), "_centered_rms_norm_forward")
        setattr(_centered_rms_norm_forward, _PATCHED_ATTR, True)
        patch_layer_forward(centered, _centered_rms_norm_forward)

    input_scaled = modeling_muse_spark.MuseSparkTextInputScaledRMSNorm
    if not getattr(input_scaled.forward, _PATCHED_ATTR, False):
        verify_upstream_parameters(input_scaled.forward, ("self", "x"), "_input_scaled_rms_norm_forward")
        setattr(_input_scaled_rms_norm_forward, _PATCHED_ATTR, True)
        patch_layer_forward(input_scaled, _input_scaled_rms_norm_forward)

    layer = modeling_muse_spark.MuseSparkTextDecoderLayer
    if not getattr(layer.forward, _PATCHED_ATTR, False):
        verify_upstream_parameters(
            layer.forward,
            ("self", "hidden_states", "position_embeddings", "attention_mask", "position_ids", "cache", "kwargs"),
            "_decoder_layer_forward",
        )
        setattr(_decoder_layer_forward, _PATCHED_ATTR, True)
        patch_layer_forward(layer, _decoder_layer_forward)

    attn = modeling_muse_spark.MuseSparkTextAttention
    if not getattr(attn.forward, _PATCHED_ATTR, False):
        verify_upstream_parameters(
            attn.forward,
            ("self", "hidden_states", "position_embeddings", "attention_mask", "cache", "kwargs"),
            "_attention_forward",
        )
        setattr(_attention_forward, _PATCHED_ATTR, True)
        patch_layer_forward(attn, _attention_forward)

    model_cls = modeling_muse_spark.MuseSparkTextModel
    if not getattr(model_cls.forward, _MODEL_FORWARD_ATTR, False):
        verify_upstream_parameters(
            model_cls.forward,
            ("self", "input_ids", "attention_mask", "position_ids", "cache", "inputs_embeds", "use_cache", "kwargs"),
            "_model_forward",
        )
        patch_layer_forward(model_cls, _build_model_forward(model_cls.forward))

    register_kernel_warmup_units(_collect_muse_spark_warmup_units)
