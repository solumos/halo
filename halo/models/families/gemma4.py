"""Gemma 4 family patches: bit-exact fused Q+K Triton RoPE with layout transpose, FSDP2-safe fused ``gate_proj``+
``up_proj`` dense MLP, hybrid 0-ULP triple-RMSNorm with exact-order router scaling, and vectorized residual-scale."""

from __future__ import annotations

import functools
import inspect
import threading

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd.function import once_differentiable
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.gemma4 import modeling_gemma4

from halo.env import (
    uses_direct_flash_replay,
    uses_ep_async_dw,
    uses_gemma4_fused_gate_up,
    uses_gemma4_fused_layer,
    uses_gemma4_fused_qkv_sep,
)
from halo.hardware import (
    begin_cuda_capture_scope,
    end_cuda_capture_scope,
    is_cuda_stream_capturing,
    supports_flash_attention,
)
from halo.kernels.fused_glu import GluCombine, fused_glu_enabled
from halo.kernels.fused_rotary import (
    fused_rotary_bshd_to_bhsd,
    fused_rotary_qk_bshd_to_bhsd,
    fused_rotary_qk_bshd_to_gh_bhsd,
    supports_fused_rotary,
    warm_fused_rotary_kernels,
)
from halo.kernels.gemma4_norms import (
    POST_FFN_REPLAY_MIN_ROWS,
    QKV_ROTARY_DTYPES,
    QKV_ROTARY_MAX_HEAD_DIM,
    QKV_ROTARY_MIN_HEAD_DIM,
    TRIPLE_NORM_REPLAY_MIN_ROWS,
    fused_geglu,
    fused_geglu_packed,
    fused_kv_packed_rmsnorm,
    fused_kv_shared_rmsnorm_bhsd,
    fused_post_attn_triple_rmsnorm,
    fused_post_attn_triple_rmsnorm_with_rstd,
    fused_post_ffn_norm_res_scale,
    fused_post_ffn_norm_res_scale_with_rstd,
    fused_qk_shared_rmsnorm_rotary,
    fused_qk_shared_rmsnorm_rotary_sep,
    fused_qkv_rmsnorm_rotary,
    fused_qkv_rmsnorm_rotary_q_and_kv,
    fused_qkv_rmsnorm_rotary_qk_and_v,
    fused_qkv_rmsnorm_rotary_sep,
    fused_qkv_rmsnorm_rotary_sep_with_rstd,
    fused_qkv_rmsnorm_rotary_with_rstd,
    fused_residual_add_scale,
    fused_router_norm_scale,
    fused_router_post_proj,
    fused_router_post_proj_with_raw,
    fused_router_renorm_scale,
    geglu_packed_bwd_with_act,
    geglu_packed_fwd,
    post_attn_norm_res_add_with_rstd,
    replay_fused_post_ffn_norm_res_scale,
    replay_fused_qkv_rmsnorm_rotary,
    replay_fused_qkv_rmsnorm_rotary_sep,
    replay_fused_router_post_proj,
    replay_post_attn_norm_res_add,
    replay_triple_rmsnorm,
    supports_fused_post_ffn_norm_res_scale,
    supports_fused_router_post_proj,
    supports_triple_rmsnorm,
    supports_triple_rmsnorm_input,
    triple_rmsnorm,
    triple_rmsnorm_with_rstd,
    warm_gemma4_norm_kernels,
)
from halo.kernels.grouped_mm import grouped_mm_output_replay
from halo.kernels.rms_norm import (
    fused_rms_norm_multi_proj_linear,
    fused_rms_norm_q_and_stacked_kv_linear,
    fused_rms_norm_stacked_linear,
    fused_rms_norm_with_residual,
    fused_rms_norm_with_rstd,
    replay_fused_rms_norm_with_residual,
    rms_norm_scale_with_rstd,
    supports_fused_rms_norm,
)
from halo.models.adaptive_checkpointing import is_adaptive_probe_active, is_subblock_checkpointed
from halo.models.attention.backend_setup import (
    is_memoized_all_ones_mask,
    mark_unpacked_position_ids,
    reserve_recompute_replay_bytes,
)
from halo.models.attention.inkling2_relative_flex import consume_mask_probe
from halo.models.attention.sdpa_flex_sliding import (
    FLEX_BLOCK_TILE,
    SDPA_FLEX_SLIDING,
    cached_sliding_block_mask,
    flex_sliding_attention,
    uses_bshd_sliding_flash,
    uses_gh_tiled_wide,
)
from halo.models.gradient_checkpointing import active_recompute_scope, patch_layer_forward
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.recompute_terminal import (
    SHARED_OVERLAP_MAX_TOKENS,
    ReplayDualLinear,
    ReplayLinear,
    ReplayTripleLinear,
    SkipFwdLinearZeroAlloc,
    has_only_chaining_safe_hooks,
    install_rng_free_ckpt,
    is_plain_replay_linear,
    is_recompute_skip_target,
)
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters

UPSTREAM_ATTENTION_FORWARD = modeling_gemma4.Gemma4TextAttention.forward
UPSTREAM_DECODER_LAYER_FORWARD = modeling_gemma4.Gemma4TextDecoderLayer.forward
UPSTREAM_TEXT_MODEL_FORWARD = modeling_gemma4.Gemma4TextModel.forward
UPSTREAM_MODEL_FORWARD = modeling_gemma4.Gemma4Model.forward

# Measured faster on 4xH200 FSDP2 from N>=4,096 (below 4k, double-concatenating 23.8 MiB weights in fwd+bwd
# exceeds the saved activation read on Gemma 4's H=2816, M=2112 dense MLP).
_FUSED_GATE_UP_MIN_ROWS = 4096
# Strictly descending FLOPs/byte ROI margins across Gemma 4 Pass-1/Pass-2 replay tiers:
#   Tier 1 (0 GiB):   o_proj (4096-8192 FLOP/B)
#   Tier 2 (1.5 GiB): dense MLP gate_up (2816 FLOP/B) & MoE gate_up (call_idx==0, 2816 FLOP/B)
#   Tier 3 (4 GiB):   qkv/qk_packed (2816 FLOP/B) & dense MLP down_proj (2112 FLOP/B)
#   Tier 4 (8 GiB):   MoE down_proj (call_idx>=1, 704 FLOP/B — sheds first under VRAM pressure)
_GEMMA4_TIER2_REPLAY_MARGIN_BYTES = (3 << 30) // 2
_GEMMA4_TIER3_REPLAY_MARGIN_BYTES = 4 << 30
_GEMMA4_MOE_DOWN_REPLAY_MARGIN_BYTES = 8 << 30
# QKV norm+rotary Pass-2 replay wins at >=8k tokens (2.028x @8k in job-1970) while adding launch/stash overhead <=4k.
# Minimum token count for recompute-on-backward activation drops (G5/G6A/G6B/G7); below 8k Gemma 4 is launch-bound
# with ample free HBM, so single-GEMM QKV and saved norms run faster without extra backward launches.
_GEMMA4_RECOMPUTE_DROP_MIN_TOKENS = 8192

_GEMMA4_QKV_NR_REPLAY_MIN_TOKENS = 8192


_MLP_EVENT_RING_SIZE = 32
_mlp_overlap_stream_lock = threading.Lock()
_mlp_overlap_streams: dict[int, torch.cuda.Stream] = {}
_mlp_overlap_events: dict[int, list[torch.cuda.Event]] = {}
_mlp_overlap_cursors: dict[int, int] = {}
_mlp_sync_queued_params: dict[tuple[int, int], list[nn.Parameter]] = {}


def _next_mlp_event(device: torch.device) -> torch.cuda.Event:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    with _mlp_overlap_stream_lock:
        ring = _mlp_overlap_events.get(dev_idx)
        if ring is None:
            ring = [torch.cuda.Event() for _ in range(_MLP_EVENT_RING_SIZE)]
            _mlp_overlap_events[dev_idx] = ring
            _mlp_overlap_cursors[dev_idx] = 0
        cursor = _mlp_overlap_cursors[dev_idx]
        ev = ring[cursor]
        _mlp_overlap_cursors[dev_idx] = (cursor + 1) % _MLP_EVENT_RING_SIZE
        return ev


def _get_mlp_overlap_stream(device: torch.device) -> torch.cuda.Stream:
    """Dedicated per-device CUDA stream for dense MLP overlap so it never collides with ``grouped_mm``'s EP ``dW``
    stream and never stalls expert ``dW`` mid-layer."""
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    stream = _mlp_overlap_streams.get(dev_idx)
    if stream is not None:
        return stream
    with _mlp_overlap_stream_lock:
        stream = _mlp_overlap_streams.get(dev_idx)
        if stream is None:
            stream = torch.cuda.Stream(device=dev_idx)
            _mlp_overlap_streams[dev_idx] = stream
        return stream


def _sync_mlp_overlap_stream_on_backward_exit(device: torch.device, params: tuple[nn.Parameter, ...] = ()) -> None:
    task_id = torch._C._current_graph_task_id()
    if task_id == -1:
        return
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (task_id, dev_idx)
    with _mlp_overlap_stream_lock:
        queued = _mlp_sync_queued_params.get(key)
        if queued is not None:
            if params:
                queued.extend(params)
            return
        _mlp_sync_queued_params[key] = list(params)

    def _sync_cb() -> None:
        with _mlp_overlap_stream_lock:
            cb_params = _mlp_sync_queued_params.pop(key, ())
            stream = _mlp_overlap_streams.get(dev_idx)
        if stream is not None:
            cur = torch.cuda.current_stream(dev_idx)
            cur.wait_stream(stream)
            for p in cb_params:
                if p.grad is not None:
                    p.grad.record_stream(cur)

    torch.autograd.Variable._execution_engine.queue_callback(_sync_cb)


def _reserve_gemma4_gmm_replay_call(call_idx: int, device: torch.device, nbytes: int):
    """ROI-ordered MoE ``grouped_mm`` replay reservation keeping 4x-higher-ROI ``gate_up`` ahead of ``down_proj``."""
    margin = _GEMMA4_TIER2_REPLAY_MARGIN_BYTES if call_idx == 0 else _GEMMA4_MOE_DOWN_REPLAY_MARGIN_BYTES
    return reserve_recompute_replay_bytes(device, nbytes, reserve_margin_bytes=margin)


_GLU_MUL_ATTR = "_halo_glu_mul"
_PATCHED_ATTR = "_halo_gemma4_patched"
_ROTARY_CACHE_ATTR = "_halo_gemma4_rotary_cache"
_TEXT_MODEL_PARAMS = (
    "self",
    "input_ids",
    "attention_mask",
    "position_ids",
    "cache",
    "inputs_embeds",
    "per_layer_inputs",
    "use_cache",
    "logits_to_keep",
    "kwargs",
)
_MODEL_PARAMS = (
    "self",
    "input_ids",
    "pixel_values",
    "pixel_values_videos",
    "input_features",
    "attention_mask",
    "input_features_mask",
    "position_ids",
    "cache",
    "mm_token_type_ids",
    "inputs_embeds",
    "use_cache",
    "image_position_ids",
    "video_position_ids",
    "num_frames_per_video",
    "per_layer_inputs",
    "mm_encoder_outputs",
    "kwargs",
)
_KV_PACKED_MAX_HEAD_DIM = 1024


def _can_alias_cat_dim0(*weights: torch.Tensor) -> bool:
    """Whether two or more 2-D weights sit back-to-back in storage so dim-0 concatenation is a zero-copy view."""
    if len(weights) < 2 or torch.compiler.is_compiling():
        return False
    first = weights[0]
    if type(first.data) is not torch.Tensor or first.numel() <= 0 or not first.is_contiguous() or first.ndim != 2:
        return False
    storage = first.untyped_storage()
    storage_ptr = storage.data_ptr()
    expected_ptr = first.data_ptr() + first.nbytes
    total_numel = first.numel()
    for w in weights[1:]:
        if (
            type(w.data) is not torch.Tensor
            or w.numel() <= 0
            or not w.is_contiguous()
            or w.ndim != 2
            or w.shape[1] != first.shape[1]
            or w.dtype != first.dtype
            or w.device != first.device
            or w.untyped_storage().data_ptr() != storage_ptr
            or w.data_ptr() != expected_ptr
        ):
            return False
        expected_ptr += w.nbytes
        total_numel += w.numel()
    needed = (first.storage_offset() + total_numel) * first.element_size()
    return storage.nbytes() >= needed


def _try_alias_cat_dim0_no_grad(*weights: torch.Tensor) -> torch.Tensor | None:
    """Zero-copy dim-0 concatenation view under ``no_grad`` when 2-D weights sit back-to-back in FSDP2 storage."""
    if torch.is_grad_enabled() or not _can_alias_cat_dim0(*weights):
        return None
    first = weights[0]
    total_rows = sum(w.shape[0] for w in weights)
    out = torch.empty((0,), dtype=first.dtype, device=first.device)
    out.set_(
        first.untyped_storage(),
        first.storage_offset(),
        (total_rows, first.shape[1]),
        (first.shape[1], 1),
    )
    return out


def _stacked_linear_backward(ctx, grad_out: torch.Tensor, needs_w: tuple[bool, ...]):
    saved = ctx.saved_tensors
    x, weights = saved[0], saved[1:]
    if grad_out.dtype != x.dtype:
        grad_out = grad_out.to(x.dtype)
    dx: torch.Tensor | None = None
    go_2d = grad_out.reshape(-1, grad_out.shape[-1])
    if ctx.needs_input_grad[0]:
        w_cat = _try_alias_cat_dim0_no_grad(*weights)
        if w_cat is not None:
            dx = torch.matmul(grad_out, w_cat)
            del w_cat
        else:
            go_parts = go_2d.split(ctx.out_sizes, dim=-1)
            dx_2d = torch.mm(go_parts[0], weights[0])
            for part, w in zip(go_parts[1:], weights[1:], strict=True):
                torch.addmm(dx_2d, part, w, out=dx_2d)
            dx = dx_2d.view_as(x)
    if all(needs_w):
        x_2d = x.reshape(-1, x.shape[-1])
        dw_cat = torch.mm(go_2d.T, x_2d)
        d_weights = dw_cat.split(ctx.out_sizes, dim=0)
    elif any(needs_w):
        x_2d = x.reshape(-1, x.shape[-1])
        go_parts = go_2d.split(ctx.out_sizes, dim=-1)
        d_weights = tuple(torch.mm(part.T, x_2d) if req else None for part, req in zip(go_parts, needs_w, strict=True))
    else:
        d_weights = (None,) * len(weights)
    return dx, d_weights


class _FusedStackedLinear(torch.autograd.Function):
    """Fused multi-output linear saving original weights rather than the concatenated buffer (FSDP2-reshard safe)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, *weights: torch.Tensor) -> torch.Tensor:
        out_sizes = tuple(w.shape[0] for w in weights)
        ctx.save_for_backward(x, *weights)
        ctx.out_sizes = out_sizes
        total_out = sum(out_sizes)
        if x.numel() == 0:
            out_dtype = (
                torch.get_autocast_dtype(x.device.type) if torch.is_autocast_enabled(x.device.type) else x.dtype
            )
            return x.new_empty((*x.shape[:-1], total_out), dtype=out_dtype)
        w_cat = _try_alias_cat_dim0_no_grad(*weights)
        if w_cat is None:
            weights_bytes = sum(w.nbytes for w in weights)
            use_strided = (
                x.is_cuda
                and not (
                    torch.is_autocast_enabled(x.device.type) and x.dtype != torch.get_autocast_dtype(x.device.type)
                )
                and x.nbytes < weights_bytes
                and all(w.dtype == x.dtype and w.is_contiguous() and (w.shape[0] % 8) == 0 for w in weights)
            )
            if use_strided:
                x_2d = x.reshape(-1, x.shape[-1])
                if 0 in x_2d.stride():
                    x_2d = x_2d.contiguous()
                out_2d = x.new_empty((x_2d.shape[0], total_out))
                col = 0
                with torch.amp.autocast(x.device.type, enabled=False):
                    for w, size in zip(weights, out_sizes, strict=True):
                        torch.mm(x_2d, w.t(), out=out_2d[:, col : col + size])
                        col += size
                return out_2d.view(*x.shape[:-1], total_out)
            w_cat = torch.cat(weights, dim=0)
        out = F.linear(x, w_cat)
        del w_cat
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        dx, d_weights = _stacked_linear_backward(ctx, grad_out, ctx.needs_input_grad[1:])
        return (dx, *d_weights)


class _NormSourceStackedLinear(torch.autograd.Function):
    """Fused multi-output linear for uncheckpointed Gemma 4 MLP dropping ``mlp_in`` (``-44/-88/-176 MiB/L``) and
    recomputing it from saved ``(res_2d, norm_w, rstd)`` via ``rms_norm_scale_with_rstd`` only when ``dW`` is needed."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        res_2d: torch.Tensor,
        norm_w: torch.Tensor,
        rstd: torch.Tensor,
        *weights: torch.Tensor,
    ) -> torch.Tensor:
        ctx.set_materialize_grads(False)
        out_sizes = tuple(w.shape[0] for w in weights)
        if res_2d.is_cuda:
            cur_stream = torch.cuda.current_stream(res_2d.device)
            res_2d.record_stream(cur_stream)
            norm_w.record_stream(cur_stream)
            rstd.record_stream(cur_stream)
        ctx.save_for_backward(res_2d, norm_w, rstd, *weights)
        ctx.out_sizes = out_sizes
        ctx.x_shape = x.shape
        ctx.x_dtype = x.dtype
        ctx.x_numel = x.numel()
        ctx.x_device = x.device
        total_out = sum(out_sizes)
        if x.numel() == 0:
            out_dtype = (
                torch.get_autocast_dtype(x.device.type) if torch.is_autocast_enabled(x.device.type) else x.dtype
            )
            return x.new_empty((*x.shape[:-1], total_out), dtype=out_dtype)
        w_cat = _try_alias_cat_dim0_no_grad(*weights)
        if w_cat is None:
            weights_bytes = sum(w.nbytes for w in weights)
            use_strided = (
                x.is_cuda
                and not (
                    torch.is_autocast_enabled(x.device.type) and x.dtype != torch.get_autocast_dtype(x.device.type)
                )
                and x.nbytes < weights_bytes
                and all(w.dtype == x.dtype and w.is_contiguous() and (w.shape[0] % 8) == 0 for w in weights)
            )
            if use_strided:
                x_2d = x.reshape(-1, x.shape[-1])
                if 0 in x_2d.stride():
                    x_2d = x_2d.contiguous()
                out_2d = x.new_empty((x_2d.shape[0], total_out))
                col = 0
                with torch.amp.autocast(x.device.type, enabled=False):
                    for w, size in zip(weights, out_sizes, strict=True):
                        torch.mm(x_2d, w.t(), out=out_2d[:, col : col + size])
                        col += size
                return out_2d.view(*x.shape[:-1], total_out)
            w_cat = torch.cat(weights, dim=0)
        out = F.linear(x, w_cat)
        del w_cat
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor | None):
        res_2d, norm_w, rstd, *weights_list = ctx.saved_tensors
        weights = tuple(weights_list)
        if res_2d.is_cuda:
            bwd_stream = torch.cuda.current_stream(res_2d.device)
            res_2d.record_stream(bwd_stream)
            norm_w.record_stream(bwd_stream)
            rstd.record_stream(bwd_stream)
        needs_x = ctx.needs_input_grad[0]
        needs_w = ctx.needs_input_grad[4:]
        if grad_out is None or not (needs_x or any(needs_w)):
            return (None,) * (4 + len(weights))
        if ctx.x_numel == 0:
            return (
                torch.empty(ctx.x_shape, dtype=ctx.x_dtype, device=ctx.x_device) if needs_x else None,
                None,
                None,
                None,
                *(torch.zeros_like(w) if req else None for w, req in zip(weights, needs_w, strict=True)),
            )
        if grad_out.dtype != ctx.x_dtype:
            grad_out = grad_out.to(ctx.x_dtype)
        go_2d = grad_out.reshape(-1, grad_out.shape[-1])
        if 0 in go_2d.stride():
            go_2d = go_2d.contiguous()
        with torch.amp.autocast(go_2d.device.type, enabled=False):
            dx: torch.Tensor | None = None
            if needs_x:
                w_cat = _try_alias_cat_dim0_no_grad(*weights)
                if w_cat is not None:
                    dx = torch.mm(go_2d, w_cat).view(ctx.x_shape)
                    del w_cat
                else:
                    go_parts = go_2d.split(ctx.out_sizes, dim=-1)
                    dx_2d = torch.mm(go_parts[0], weights[0])
                    for part, w in zip(go_parts[1:], weights[1:], strict=True):
                        torch.addmm(dx_2d, part, w, out=dx_2d)
                    dx = dx_2d.view(ctx.x_shape)
            if any(needs_w):
                x_2d = rms_norm_scale_with_rstd(
                    res_2d, norm_w, rstd, casting_mode="gemma", out_dtype=ctx.x_dtype
                ).reshape(-1, res_2d.shape[-1])
                if all(needs_w):
                    dw_cat = torch.mm(go_2d.T, x_2d)
                    d_weights = dw_cat.split(ctx.out_sizes, dim=0)
                else:
                    go_parts = go_2d.split(ctx.out_sizes, dim=-1)
                    d_weights = tuple(
                        torch.mm(part.T, x_2d) if req else None for part, req in zip(go_parts, needs_w, strict=True)
                    )
                del x_2d
            else:
                d_weights = (None,) * len(weights)
        return (dx, None, None, None, *d_weights)


class _RouterNormSourceLinear(torch.autograd.Function):
    """Uncheckpointed ``router.proj`` linear dropping ``router_scaled`` (``-44/-88/-176 MiB/L``) by folding
    ``rstd_1d`` into ``[T, E]`` ``dscores`` and post-scaling ``dW`` by ``r_scale * r_root`` (zero temp ``[T, H]``)."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w: torch.Tensor,
        res_2d: torch.Tensor,
        rstd_1d: torch.Tensor,
        r_scale: torch.Tensor,
        r_root: torch.Tensor | float,
    ) -> torch.Tensor:
        ctx.set_materialize_grads(False)
        ctx.x_shape = x.shape
        ctx.x_dtype = x.dtype
        ctx.x_numel = x.numel()
        ctx.x_device = x.device
        if isinstance(r_root, torch.Tensor):
            ctx.r_root_scalar = None
            ctx.save_for_backward(w, res_2d, rstd_1d, r_scale, r_root)
        else:
            ctx.r_root_scalar = float(r_root)
            ctx.save_for_backward(w, res_2d, rstd_1d, r_scale)
        return F.linear(x, w)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor | None):
        needs_x, needs_w = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        if grad_out is None or not (needs_x or needs_w):
            return None, None, None, None, None, None
        if ctx.r_root_scalar is None:
            w, res_2d, rstd_1d, r_scale, r_root = ctx.saved_tensors
        else:
            w, res_2d, rstd_1d, r_scale = ctx.saved_tensors
            r_root = ctx.r_root_scalar
        if ctx.x_numel == 0:
            return (
                torch.empty(ctx.x_shape, dtype=ctx.x_dtype, device=ctx.x_device) if needs_x else None,
                torch.zeros_like(w) if needs_w else None,
                None,
                None,
                None,
                None,
            )
        with torch.amp.autocast(w.device.type, enabled=False):
            go_2d = (grad_out.to(w.dtype) if grad_out.dtype != w.dtype else grad_out).reshape(-1, w.shape[0])
            if 0 in go_2d.stride():
                go_2d = go_2d.contiguous()
            dx: torch.Tensor | None = None
            if needs_x:
                dx = torch.mm(go_2d, w).view(ctx.x_shape)
                if dx.dtype != ctx.x_dtype:
                    dx = dx.to(ctx.x_dtype)
            dw: torch.Tensor | None = None
            if needs_w:
                go_scaled = (go_2d.float() * rstd_1d[:, None]).to(res_2d.dtype)
                dw_raw = torch.mm(go_scaled.t(), res_2d)
                r_root_f = (
                    r_root.to(device=r_scale.device, dtype=torch.float32).reshape(())
                    if isinstance(r_root, torch.Tensor)
                    else r_root
                )
                scale_vec = r_scale.float() * r_root_f
                dw = (dw_raw.float() * scale_vec[None, :]).to(w.dtype)
        return dx, dw, None, None, None, None


class _ReplayStackedLinear(_FusedStackedLinear):
    """Pass-2 recompute replay for ``_FusedStackedLinear``: skips the forward GEMM while saving live FSDP2 weights."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, saved_out: torch.Tensor, *weights: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(x, *weights)
        ctx.out_sizes = tuple(w.shape[0] for w in weights)
        out = saved_out.detach()
        if out.is_cuda:
            out.record_stream(torch.cuda.current_stream(out.device))
        return out.view_as(out)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        dx, d_weights = _stacked_linear_backward(ctx, grad_out, ctx.needs_input_grad[2:])
        return (dx, None, *d_weights)


def _stacked_linear_with_replay(
    owner: nn.Module,
    slot_name: str,
    x: torch.Tensor,
    weights: tuple[torch.Tensor, ...],
    *,
    scope,
    margin_bytes: int,
) -> torch.Tensor:
    """Run ``_FusedStackedLinear`` with budgeted Pass-1->Pass-2 replay under reentrant gradient checkpointing."""
    if (
        scope is not None
        and scope.is_reentrant
        and scope.grad_enabled
        and uses_direct_flash_replay()
        and not torch.compiler.is_compiling()
        and not torch.is_inference_mode_enabled()
        and not (x.is_cuda and is_cuda_stream_capturing())
    ):
        slot = scope.slot(owner, slot_name)
        total_out = sum(w.shape[0] for w in weights)
        if not scope.is_recompute:
            for stale_key in ("out", "outs"):
                prev = slot.pop(stale_key, None)
                if prev is not None and prev[-1] is not None:
                    prev[-1].release()
            out = _FusedStackedLinear.apply(x, *weights)
            if not torch.is_grad_enabled() and out.shape == (*x.shape[:-1], total_out):
                lease = reserve_recompute_replay_bytes(x.device, out.nbytes, reserve_margin_bytes=margin_bytes)
                if lease is not None:
                    slot["out"] = (out.detach(), lease)
            return out
        entry = slot.pop("out", None)
        if entry is not None:
            saved_out, lease = entry
            lease.release()
            if (
                torch.is_grad_enabled()
                and (x.requires_grad or any(w.requires_grad for w in weights))
                and saved_out.shape == (*x.shape[:-1], total_out)
                and saved_out.dtype == x.dtype
                and saved_out.device == x.device
            ):
                return _ReplayStackedLinear.apply(x, saved_out, *weights)
    return _FusedStackedLinear.apply(x, *weights)


def _multi_proj_with_replay(
    owner: nn.Module,
    slot_name: str,
    x: torch.Tensor,
    weights: tuple[torch.Tensor, ...],
    *,
    scope,
    margin_bytes: int,
) -> tuple[torch.Tensor, ...]:
    """Run ``_FusedMultiProjLinear`` with budgeted Pass-1->Pass-2 replay via ``ReplayDualLinear`` /
    ``ReplayTripleLinear`` under reentrant gradient checkpointing."""
    if (
        len(weights) in (2, 3)
        and scope is not None
        and scope.is_reentrant
        and scope.grad_enabled
        and uses_direct_flash_replay()
        and not torch.compiler.is_compiling()
        and not torch.is_inference_mode_enabled()
        and not (x.is_cuda and is_cuda_stream_capturing())
    ):
        slot = scope.slot(owner, slot_name)
        if not scope.is_recompute:
            for stale_key in ("out", "outs"):
                prev = slot.pop(stale_key, None)
                if prev is not None and prev[-1] is not None:
                    prev[-1].release()
            outs = _FusedMultiProjLinear.apply(x, *weights)
            if not torch.is_grad_enabled() and not torch.is_anomaly_enabled():
                total_bytes = sum(o.nbytes for o in outs)
                lease = reserve_recompute_replay_bytes(x.device, total_bytes, reserve_margin_bytes=margin_bytes)
                if lease is not None:
                    slot["outs"] = (tuple(o.detach() for o in outs), lease)
            return outs
        entry = slot.pop("outs", None)
        if entry is not None:
            saved_outs, lease = entry
            if lease is not None:
                lease.release()
            if (
                torch.is_grad_enabled()
                and not torch.is_anomaly_enabled()
                and (x.requires_grad or any(w.requires_grad for w in weights))
                and len(saved_outs) == len(weights)
                and all(
                    o.shape == (*x.shape[:-1], w.shape[0]) and o.dtype == x.dtype and o.device == x.device
                    for o, w in zip(saved_outs, weights, strict=True)
                )
            ):
                if len(weights) == 2:
                    return ReplayDualLinear.apply(x, weights[0], weights[1], saved_outs[0], saved_outs[1])
                return ReplayTripleLinear.apply(
                    x, weights[0], weights[1], weights[2], saved_outs[0], saved_outs[1], saved_outs[2]
                )
    return _FusedMultiProjLinear.apply(x, *weights)


def _plain_linear_with_replay(
    owner: nn.Module,
    slot_name: str,
    linear: nn.Module,
    x: torch.Tensor,
    *,
    scope,
    margin_bytes: int,
    can_replay: bool | None = None,
) -> torch.Tensor:
    """Run a bias-free plain ``nn.Linear`` with budgeted Pass-1->Pass-2 replay under reentrant checkpointing."""
    replay_ok = (
        can_replay
        if can_replay is not None
        else (
            scope is not None
            and scope.is_reentrant
            and scope.grad_enabled
            and uses_direct_flash_replay()
            and not torch.compiler.is_compiling()
            and not torch.is_inference_mode_enabled()
        )
    )
    if replay_ok and scope is not None and is_plain_replay_linear(linear, x):
        slot = scope.slot(owner, slot_name)
        if not scope.is_recompute:
            out = F.linear(x, linear.weight)
            if not torch.is_grad_enabled() and out.shape == (*x.shape[:-1], linear.weight.shape[0]):
                lease = reserve_recompute_replay_bytes(x.device, out.nbytes, reserve_margin_bytes=margin_bytes)
                if lease is not None:
                    slot["out"] = (out.detach(), lease)
            return out
        entry = slot.pop("out", None)
        if entry is not None:
            saved_out, lease = entry
            lease.release()
            if (
                torch.is_grad_enabled()
                and (x.requires_grad or linear.weight.requires_grad)
                and saved_out.shape == (*x.shape[:-1], linear.weight.shape[0])
                and saved_out.dtype == x.dtype
                and saved_out.device == x.device
            ):
                return ReplayLinear.apply(x, linear.weight, saved_out)
    return linear(x)


class _FusedMultiProjLinear(torch.autograd.Function):
    """Separate bias-free linear projections whose backward folds ``dx`` with ``beta=1`` ``addmm`` and runs ``dW``
    GEMMs back-to-back while ``x2d`` stays hot in L2."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, *weights: torch.Tensor) -> tuple[torch.Tensor, ...]:
        ctx.save_for_backward(x, *weights)
        return tuple(F.linear(x, w) for w in weights)

    @staticmethod
    @once_differentiable
    def backward(ctx, *grads: torch.Tensor | None):
        saved = ctx.saved_tensors
        x, weights = saved[0], saved[1:]
        needs_x = ctx.needs_input_grad[0]
        needs_ws = ctx.needs_input_grad[1:]
        g2ds: list[torch.Tensor | None] = []
        dx: torch.Tensor | None = None
        for grad, w in zip(grads, weights, strict=True):
            if grad is None:
                g2ds.append(None)
                continue
            if grad.dtype != x.dtype:
                grad = grad.to(x.dtype)
            g2d = grad.reshape(-1, w.shape[0])
            g2ds.append(g2d)
            if needs_x:
                if dx is None:
                    dx = torch.mm(g2d, w)
                else:
                    torch.addmm(dx, g2d, w, out=dx)
        if dx is not None:
            dx = dx.view_as(x)
        x2d = x.reshape(-1, x.shape[-1]) if any(needs_ws) else None
        d_weights = tuple(
            torch.mm(g2d.t(), x2d) if (g2d is not None and needs_w) else None
            for g2d, needs_w in zip(g2ds, needs_ws, strict=True)
        )
        return (dx, *d_weights)


# Chunked GeGLU+down backward activates at >=32k rows so peak temporary act+dact stays bounded at 16k rows.
_GEGLU_FULL_BWD_CHUNK_ROWS = 16384


def _find_contiguous_weight_order(*weights: torch.Tensor) -> tuple[int, ...] | None:
    """Return permutation indices sorting ``weights`` into one contiguous dim-0 storage block, or ``None``."""
    indexed = sorted(enumerate(weights), key=lambda item: item[1].data_ptr())
    ordered = tuple(w for _, w in indexed)
    if _can_alias_cat_dim0(*ordered):
        return tuple(idx for idx, _ in indexed)
    return None


def _supports_fp32_out_mm(device: torch.device, act_dtype: torch.dtype, w_dtype: torch.dtype) -> bool:
    return (
        device.type == "cuda"
        and act_dtype in (torch.bfloat16, torch.float16)
        and w_dtype == torch.float32
        and torch.cuda.get_device_capability(device)[0] >= 8
    )


class _FusedGeGLUDownProjFull(torch.autograd.Function):
    """Activation-dropping ``down_proj(geglu(gate_up))`` for Gemma 4 dense MLP: avoids saving ``act`` across
    uncheckpointed layers and skips both GeGLU forward and ``down_proj`` GEMM during Pass-2 terminal skip."""

    @staticmethod
    def forward(ctx, gate_up: torch.Tensor, w_down: torch.Tensor, skip_fwd: bool = False) -> torch.Tensor:
        gu_shape = gate_up.shape
        cols = gu_shape[-1] // 2
        gu_2d = gate_up.reshape(-1, 2 * cols).contiguous()
        ctx.save_for_backward(gu_2d, w_down)
        ctx.gu_shape = gu_shape
        ctx.w_dtype = w_down.dtype
        out_shape = (*gu_shape[:-1], w_down.shape[0])
        if skip_fwd:
            return torch.empty(out_shape, dtype=gu_2d.dtype, device=gu_2d.device)
        with torch.no_grad(), torch.amp.autocast(gu_2d.device.type, enabled=False):
            act = geglu_packed_fwd(gu_2d)
            w_c = w_down if w_down.dtype == act.dtype else w_down.to(act.dtype)
            out = torch.mm(act, w_c.t()).view(out_shape)
            del act
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        gu_2d, w_down = ctx.saved_tensors
        need_gu, need_w = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        if not (need_gu or need_w):
            return None, None, None
        n_rows = gu_2d.shape[0]
        go_2d = grad_out.reshape(-1, w_down.shape[0])
        if 0 in go_2d.stride():
            go_2d = go_2d.contiguous()
        w_c = w_down if w_down.dtype == gu_2d.dtype else w_down.to(gu_2d.dtype)
        go_c = go_2d if go_2d.dtype == gu_2d.dtype else go_2d.to(gu_2d.dtype)
        fp32_out = _supports_fp32_out_mm(gu_2d.device, gu_2d.dtype, ctx.w_dtype)

        if n_rows >= 2 * _GEGLU_FULL_BWD_CHUNK_ROWS:
            dgu_2d = torch.empty_like(gu_2d) if need_gu else None
            dw = torch.zeros(w_down.shape, device=gu_2d.device, dtype=ctx.w_dtype) if need_w else None
            with torch.amp.autocast(gu_2d.device.type, enabled=False):
                for r0 in range(0, n_rows, _GEGLU_FULL_BWD_CHUNK_ROWS):
                    r1 = min(r0 + _GEGLU_FULL_BWD_CHUNK_ROWS, n_rows)
                    go_sl = go_c[r0:r1]
                    dact_sl = torch.mm(go_sl, w_c) if need_gu else None
                    dgu_sl, act_sl = geglu_packed_bwd_with_act(
                        gu_2d[r0:r1], dact_sl, write_dgu=need_gu, write_act=need_w
                    )
                    del dact_sl
                    if need_gu and dgu_sl is not None and dgu_2d is not None:
                        dgu_2d[r0:r1].copy_(dgu_sl)
                    del dgu_sl
                    if need_w and act_sl is not None and dw is not None:
                        if fp32_out:
                            torch.addmm(dw, go_sl.t(), act_sl, out_dtype=torch.float32, out=dw)
                        elif dw.dtype == act_sl.dtype:
                            dw.addmm_(go_sl.t(), act_sl)
                        else:
                            dw.add_(torch.mm(go_sl.t(), act_sl).to(dw.dtype))
                    del act_sl
            dgu = dgu_2d.view(ctx.gu_shape) if dgu_2d is not None else None
            return dgu, dw, None

        with torch.amp.autocast(gu_2d.device.type, enabled=False):
            dact = torch.mm(go_c, w_c) if need_gu else None
            dgu_2d, act_tmp = geglu_packed_bwd_with_act(gu_2d, dact, write_dgu=need_gu, write_act=need_w)
            del dact
            dw = None
            if need_w and act_tmp is not None:
                if fp32_out:
                    dw = torch.mm(go_c.t(), act_tmp, out_dtype=torch.float32)
                else:
                    dw = torch.mm(go_c.t(), act_tmp)
                    if dw.dtype != ctx.w_dtype:
                        dw = dw.to(ctx.w_dtype)
            del act_tmp
        dgu = dgu_2d.view(ctx.gu_shape) if dgu_2d is not None else None
        return dgu, dw, None


class _FusedQAndStackedKVLinear(torch.autograd.Function):
    """Separate ``q_proj`` plus zero-copy FSDP2-adjacent stacked ``[k_proj; v_proj]`` (2 GEMMs instead of 3 in fwd,
    ``dx``, and ``dW``) saving only original weight tensors so FSDP2 resharding remains safe."""

    @staticmethod
    def forward(
        ctx, x: torch.Tensor, w_q: torch.Tensor, w_k: torch.Tensor, w_v: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        w_kv = _try_alias_cat_dim0_no_grad(w_k, w_v)
        if w_kv is None:
            w_kv = torch.cat((w_k, w_v), dim=0)
        q_out = F.linear(x, w_q)
        kv_packed = F.linear(x, w_kv)
        del w_kv
        ctx.save_for_backward(x, w_q, w_k, w_v)
        return q_out, kv_packed

    @staticmethod
    @once_differentiable
    def backward(ctx, dq: torch.Tensor | None, dkv_packed: torch.Tensor | None):
        x, w_q, w_k, w_v = ctx.saved_tensors
        needs_x, needs_q, needs_k, needs_v = ctx.needs_input_grad
        dq_2d = dq.to(x.dtype).reshape(-1, w_q.shape[0]) if dq is not None else None
        k_out, v_out = w_k.shape[0], w_v.shape[0]
        dkv_2d = dkv_packed.to(x.dtype).reshape(-1, k_out + v_out) if dkv_packed is not None else None

        dx: torch.Tensor | None = None
        if needs_x:
            if dq_2d is not None:
                dx = torch.mm(dq_2d, w_q)
            if dkv_2d is not None:
                w_kv = _try_alias_cat_dim0_no_grad(w_k, w_v)
                if w_kv is not None:
                    if dx is None:
                        dx = torch.mm(dkv_2d, w_kv)
                    else:
                        torch.addmm(dx, dkv_2d, w_kv, out=dx)
                    del w_kv
                else:
                    dk_2d, dv_2d = dkv_2d.split((k_out, v_out), dim=-1)
                    if dx is None:
                        dx = torch.mm(dk_2d, w_k)
                    else:
                        torch.addmm(dx, dk_2d, w_k, out=dx)
                    torch.addmm(dx, dv_2d, w_v, out=dx)
            if dx is not None:
                dx = dx.view_as(x)

        x_2d = x.reshape(-1, x.shape[-1]) if (needs_q or needs_k or needs_v) else None
        dw_q = torch.mm(dq_2d.t(), x_2d) if (needs_q and dq_2d is not None) else None
        dw_k: torch.Tensor | None = None
        dw_v: torch.Tensor | None = None
        if dkv_2d is not None and (needs_k or needs_v):
            if needs_k and needs_v:
                dw_kv = torch.mm(dkv_2d.t(), x_2d)
                dw_k, dw_v = dw_kv.split((k_out, v_out), dim=0)
            elif needs_k:
                dw_k = torch.mm(dkv_2d[:, :k_out].t(), x_2d)
            else:
                dw_v = torch.mm(dkv_2d[:, k_out:].t(), x_2d)
        return dx, dw_q, dw_k, dw_v


def _has_module_hooks(module: nn.Module) -> bool:
    return bool(
        module._forward_hooks or module._forward_pre_hooks or module._backward_hooks or module._backward_pre_hooks
    )


def _can_use_fused_projs(x: torch.Tensor, *projs: nn.Module) -> bool:
    if not x.is_cuda:
        return False
    if torch.is_autocast_enabled(x.device.type) and x.dtype != torch.get_autocast_dtype(x.device.type):
        return False
    return all(
        type(p) is nn.Linear
        and p.bias is None
        and "forward" not in vars(p)
        and not _has_module_hooks(p)
        and p.weight.dtype == x.dtype
        and type(p.weight.data) is torch.Tensor
        for p in projs
    )


_LORA_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_post_attn_tls = threading.local()


@functools.cache
def _cached_zero_1(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    return torch.zeros(1, device=device, dtype=dtype)


def _zero_1(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if device.type == "cuda" and is_cuda_stream_capturing():
        return torch.zeros(1, device=device, dtype=dtype)
    return _cached_zero_1(device, dtype)


def _resolve_lora_dtype(x: torch.Tensor, adapter_dtype: torch.dtype) -> torch.dtype:
    if x.is_cuda and torch.is_autocast_enabled("cuda"):
        return torch.get_autocast_dtype("cuda")
    return adapter_dtype


def _supports_fp32_out_mm(device: torch.device, compute_dtype: torch.dtype, target_dtype: torch.dtype) -> bool:
    return (
        device.type == "cuda"
        and compute_dtype in (torch.bfloat16, torch.float16)
        and target_dtype == torch.float32
        and supports_flash_attention()
    )


def _is_plain_tensor(t: torch.Tensor) -> bool:
    return type(t) in (nn.Parameter, torch.Tensor) and not hasattr(t, "_local_tensor") and type(t.data) is torch.Tensor


def _has_global_hooks() -> bool:
    return bool(
        nn.modules.module._global_forward_hooks
        or nn.modules.module._global_forward_pre_hooks
        or nn.modules.module._global_backward_hooks
        or nn.modules.module._global_backward_pre_hooks
    )


def _has_non_fsdp_hooks(module: nn.Module) -> bool:
    if module._forward_pre_hooks or module._backward_hooks or module._backward_pre_hooks:
        return True
    for hook in module._forward_hooks.values():
        owner = getattr(hook, "__self__", None)
        mod = (
            getattr(owner, "__module__", None)
            or getattr(hook, "__module__", None)
            or getattr(type(hook), "__module__", "")
        )
        if not (isinstance(mod, str) and mod.startswith(("torch.distributed.fsdp", "halo.distributed.fsdp"))):
            return True
    return False


def _extract_fusable_lora_proj(
    proj: nn.Module, x: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor, float] | None:
    """Return ``(base_w, base_b, a_w, b_w, scale)`` for a hook-free frozen-base PEFT LoRA projection, else ``None``."""
    if type(proj) is nn.Linear or type(proj).__name__ != "Linear":
        return None
    if (
        not x.is_cuda
        or x.numel() == 0
        or type(x) is not torch.Tensor
        or x.dtype not in _LORA_DTYPES
        or torch.compiler.is_compiling()
        or is_cuda_stream_capturing()
        or _has_global_hooks()
    ):
        return None
    if (
        getattr(proj, "disable_adapters", True)
        or getattr(proj, "merged", True)
        or getattr(proj, "fan_in_fan_out", False)
        or "forward" in vars(proj)
        or _has_module_hooks(proj)
    ):
        return None
    active = getattr(proj, "active_adapters", ())
    if not isinstance(active, (list, tuple)) or len(active) != 1:
        return None
    adapter = active[0]
    base_layer = getattr(proj, "base_layer", None)
    lora_a_map = getattr(proj, "lora_A", None)
    lora_b_map = getattr(proj, "lora_B", None)
    scaling_map = getattr(proj, "scaling", None)
    dropout_map = getattr(proj, "lora_dropout", None)
    if (
        type(base_layer) is not nn.Linear
        or "forward" in vars(base_layer)
        or _has_non_fsdp_hooks(base_layer)
        or lora_a_map is None
        or lora_b_map is None
        or scaling_map is None
        or adapter not in lora_a_map
        or adapter not in lora_b_map
        or adapter not in scaling_map
    ):
        return None
    if (
        getattr(proj, "use_dora", {}).get(adapter, False)
        or getattr(proj, "use_alora", {}).get(adapter, False)
        or getattr(proj, "lora_variant", {}).get(adapter)
        or getattr(proj, "lora_magnitude_vector", None)
    ):
        return None
    if dropout_map is not None and adapter in dropout_map:
        dp = dropout_map[adapter]
        if not (
            isinstance(dp, nn.Identity)
            or (isinstance(dp, nn.modules.dropout._DropoutNd) and dp.p == 0.0 and not _has_module_hooks(dp))
        ):
            return None
    lora_a = lora_a_map[adapter]
    lora_b = lora_b_map[adapter]
    if (
        type(lora_a) is not nn.Linear
        or type(lora_b) is not nn.Linear
        or "forward" in vars(lora_a)
        or "forward" in vars(lora_b)
        or _has_module_hooks(lora_a)
        or _has_module_hooks(lora_b)
        or lora_a.bias is not None
        or lora_b.bias is not None
    ):
        return None
    base_w, base_b = base_layer.weight, base_layer.bias
    a_w, b_w = lora_a.weight, lora_b.weight
    if base_w.requires_grad or (base_b is not None and base_b.requires_grad):
        return None
    if not (_is_plain_tensor(base_w) and _is_plain_tensor(a_w) and _is_plain_tensor(b_w)):
        return None
    if base_b is not None and (not _is_plain_tensor(base_b) or base_b.device != x.device or base_b.dtype != x.dtype):
        return None
    if (
        base_w.device != x.device
        or a_w.device != x.device
        or b_w.device != x.device
        or base_w.dtype != x.dtype
        or a_w.dtype != b_w.dtype
        or a_w.dtype not in _LORA_DTYPES
    ):
        return None
    if torch.is_autocast_enabled("cuda"):
        ac = torch.get_autocast_dtype("cuda")
        if ac != x.dtype or ac not in (torch.bfloat16, torch.float16):
            return None
    return base_w, base_b, a_w, b_w, float(scaling_map[adapter])


def _extract_multi_proj_lora_args(x: torch.Tensor, *projs: nn.Module):
    parts = [_extract_fusable_lora_proj(p, x) for p in projs]
    if any(p is None for p in parts):
        return None
    first_a_dtype = parts[0][2].dtype
    if any(p[2].dtype != first_a_dtype for p in parts[1:]):
        return None
    return tuple(parts)


def _fused_multi_proj_lora_fwd_impl(
    x: torch.Tensor,
    w_bases: tuple[torch.Tensor, ...],
    b_bases: tuple[torch.Tensor | None, ...],
    a_ws: tuple[torch.Tensor, ...],
    b_ws: tuple[torch.Tensor, ...],
    scales: tuple[float, ...],
):
    x_shape = x.shape
    x_2d = x.reshape(-1, x_shape[-1])
    a_param_dtype = a_ws[0].dtype
    compute_dtype = _resolve_lora_dtype(x, a_param_dtype)
    x_lora = x_2d if x_2d.dtype == compute_dtype else x_2d.to(compute_dtype)
    ranks = tuple(a.shape[0] for a in a_ws)
    if a_param_dtype == compute_dtype:
        a_cat = torch.cat(a_ws, dim=0)
    else:
        a_cat = torch.empty((sum(ranks), x_shape[-1]), device=x.device, dtype=compute_dtype)
        offset = 0
        for a, r in zip(a_ws, ranks, strict=True):
            a_cat[offset : offset + r].copy_(a)
            offset += r
    b_cast = tuple(b if b.dtype == compute_dtype else b.to(compute_dtype) for b in b_ws)
    h_all = F.linear(x_lora, a_cat)
    h_parts = h_all.split(ranks, dim=-1)

    outs: list[torch.Tensor] = []
    if all(bb is None for bb in b_bases) and (w_cat := _try_alias_cat_dim0_no_grad(*w_bases)) is not None:
        base_cat = F.linear(x_2d, w_cat)
        del w_cat
        base_outs = [o.contiguous() for o in base_cat.split([w.shape[0] for w in w_bases], dim=-1)]
    else:
        base_outs = [F.linear(x_2d, w, bb) for w, bb in zip(w_bases, b_bases, strict=True)]
    for out_2d, h_i, b_c, sc, w in zip(base_outs, h_parts, b_cast, scales, w_bases, strict=True):
        if b_c.dtype == out_2d.dtype:
            out_2d.addmm_(h_i, b_c.t(), beta=1.0, alpha=sc)
        else:
            out_2d.add_((F.linear(h_i, b_c) * sc).to(out_2d.dtype))
        outs.append(out_2d.view(*x_shape[:-1], w.shape[0]))
    return tuple(outs), x_lora, h_all, a_cat, b_cast, ranks, compute_dtype, a_param_dtype


def _fused_multi_proj_lora_bwd_core(ctx, grads: tuple[torch.Tensor | None, ...], *, tensor_offset: int):
    n = ctx.n_projs
    ranks = ctx.ranks
    scales = ctx.scales
    compute_dtype = ctx.compute_dtype
    a_param_dtype = ctx.a_param_dtype
    x_shape = ctx.x_shape
    x_dtype = ctx.x_dtype

    saved = ctx.saved_tensors
    x_lora, h_all, a_cat = saved[0], saved[1], saved[2]
    w_bases = saved[3 : 3 + n]
    b_cast = saved[3 + n : 3 + 2 * n]

    need_x = ctx.needs_input_grad[0]
    need_as = tuple(ctx.needs_input_grad[tensor_offset + i] for i in range(n))
    need_bs = tuple(ctx.needs_input_grad[tensor_offset + n + i] for i in range(n))
    any_need_a = any(need_as)

    g_2ds: list[torch.Tensor | None] = []
    g_loras: list[torch.Tensor | None] = []
    for g, w in zip(grads, w_bases, strict=True):
        if g is None:
            g_2ds.append(None)
            g_loras.append(None)
            continue
        g2 = g.reshape(-1, w.shape[0])
        if 0 in g2.stride():
            g2 = g2.contiguous()
        g_2ds.append(g2)
        g_loras.append(g2 if g2.dtype == compute_dtype else g2.to(compute_dtype))

    ref_g = next((gl for gl in g_loras if gl is not None), None)
    if ref_g is None:
        return (None, *(None for _ in range(2 + 2 * n)))

    fp32_out = _supports_fp32_out_mm(ref_g.device, compute_dtype, a_param_dtype)
    zero_1 = _zero_1(ref_g.device, compute_dtype) if any(s != 1.0 for s in scales) else None
    zero_fp32 = _zero_1(ref_g.device, torch.float32) if (zero_1 is not None and fp32_out) else None

    h_parts = h_all.split(ranks, dim=-1)
    d_bs: list[torch.Tensor | None] = [None] * n
    dh_cat = (
        torch.empty((ref_g.shape[0], sum(ranks)), device=ref_g.device, dtype=compute_dtype)
        if (need_x or any_need_a)
        else None
    )
    offset = 0
    for i in range(n):
        r = ranks[i]
        gl = g_loras[i]
        sc = scales[i]
        if gl is not None and need_bs[i]:
            if fp32_out:
                if sc == 1.0:
                    d_bs[i] = torch.mm(gl.t(), h_parts[i], out_dtype=torch.float32)
                else:
                    d_bs[i] = torch.addmm(zero_fp32, gl.t(), h_parts[i], beta=0.0, alpha=sc, out_dtype=torch.float32)
            else:
                db = (
                    torch.mm(gl.t(), h_parts[i])
                    if sc == 1.0
                    else torch.addmm(zero_1, gl.t(), h_parts[i], beta=0.0, alpha=sc)
                )
                d_bs[i] = db if db.dtype == a_param_dtype else db.to(a_param_dtype)
        if dh_cat is not None:
            dh_slice = dh_cat[:, offset : offset + r]
            if gl is not None:
                if sc == 1.0:
                    torch.mm(gl, b_cast[i], out=dh_slice)
                else:
                    torch.addmm(zero_1, gl, b_cast[i], beta=0.0, alpha=sc, out=dh_slice)
            else:
                dh_slice.zero_()
        offset += r

    d_as: list[torch.Tensor | None] = [None] * n
    if any_need_a and dh_cat is not None:
        if all(need_as):
            if fp32_out:
                d_a_all = torch.mm(dh_cat.t(), x_lora, out_dtype=torch.float32)
            else:
                d_a_all = torch.mm(dh_cat.t(), x_lora)
                if d_a_all.dtype != a_param_dtype:
                    d_a_all = d_a_all.to(a_param_dtype)
            d_as = list(d_a_all.split(ranks, dim=0))
        else:
            offset = 0
            for i, r in enumerate(ranks):
                if need_as[i]:
                    dh_i = dh_cat[:, offset : offset + r]
                    if fp32_out:
                        d_as[i] = torch.mm(dh_i.t(), x_lora, out_dtype=torch.float32)
                    else:
                        da = torch.mm(dh_i.t(), x_lora)
                        d_as[i] = da if da.dtype == a_param_dtype else da.to(a_param_dtype)
                offset += r

    d_x = None
    if need_x:
        if dh_cat is not None and ref_g.shape[0] >= 4096 and compute_dtype == x_dtype:
            d_x = torch.mm(dh_cat, a_cat)
            for g2, w in zip(g_2ds, w_bases, strict=True):
                if g2 is not None:
                    g_cast = g2 if g2.dtype == x_dtype else g2.to(x_dtype)
                    d_x.addmm_(g_cast, w)
        else:
            for g2, w in zip(g_2ds, w_bases, strict=True):
                if g2 is not None:
                    g_cast = g2 if g2.dtype == x_dtype else g2.to(x_dtype)
                    if d_x is None:
                        d_x = torch.mm(g_cast, w)
                    else:
                        d_x.addmm_(g_cast, w)
            if dh_cat is not None:
                if d_x is None:
                    d_x = torch.mm(dh_cat, a_cat)
                    if d_x.dtype != x_dtype:
                        d_x = d_x.to(x_dtype)
                elif compute_dtype == d_x.dtype:
                    d_x.addmm_(dh_cat, a_cat)
                else:
                    d_x.add_(torch.mm(dh_cat, a_cat).to(d_x.dtype))
        if d_x is not None:
            d_x = d_x.view(x_shape)

    return (d_x, None, None, *d_as, *d_bs)


class _FusedMultiProjLoRA(torch.autograd.Function):
    """Fused N-way (QK or QKV) frozen-base PEFT LoRA projection sharing one ``lora_A`` GEMM and in-place ``d_x``."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, meta: tuple, *tensors: torch.Tensor) -> tuple[torch.Tensor, ...]:
        ctx.set_materialize_grads(False)
        n, w_bases, b_bases, scales = meta
        a_ws = tensors[:n]
        b_ws = tensors[n : 2 * n]
        outs, x_lora, h_all, a_cat, b_cast, ranks, compute_dtype, a_param_dtype = _fused_multi_proj_lora_fwd_impl(
            x, w_bases, b_bases, a_ws, b_ws, scales
        )
        ctx.save_for_backward(x_lora, h_all, a_cat, *w_bases, *b_cast)
        ctx.n_projs = n
        ctx.ranks = ranks
        ctx.scales = scales
        ctx.compute_dtype = compute_dtype
        ctx.a_param_dtype = a_param_dtype
        ctx.x_shape = x.shape
        ctx.x_dtype = x.dtype
        return outs

    @staticmethod
    @once_differentiable
    def backward(ctx, *grads: torch.Tensor | None):
        d_x, _, _, *rest = _fused_multi_proj_lora_bwd_core(ctx, grads, tensor_offset=2)
        return (d_x, None, *rest)


class _ReplayMultiProjLoRA(torch.autograd.Function):
    """Pass-2 zero-GEMM replay for :class:`_FusedMultiProjLoRA` reusing Pass-1 outputs and non-aliasing casts."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        meta: tuple,
        payload: tuple,
        *tensors: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        ctx.set_materialize_grads(False)
        n, w_bases, _b_bases, scales = meta
        saved_outs, saved_h_all, saved_a_cat, saved_b_cast = payload
        a_ws = tensors[:n]
        b_ws = tensors[n : 2 * n]
        x_shape = x.shape
        x_2d = x.reshape(-1, x_shape[-1])
        a_param_dtype = a_ws[0].dtype
        compute_dtype = _resolve_lora_dtype(x, a_param_dtype)
        x_lora = x_2d if x_2d.dtype == compute_dtype else x_2d.to(compute_dtype)
        ranks = tuple(a.shape[0] for a in a_ws)
        cur_stream = torch.cuda.current_stream(x.device) if x.is_cuda else None
        if saved_a_cat is not None:
            if cur_stream is not None and saved_a_cat.is_cuda:
                saved_a_cat.record_stream(cur_stream)
            a_cat = saved_a_cat
        elif a_param_dtype == compute_dtype:
            a_cat = torch.cat(a_ws, dim=0)
        else:
            a_cat = torch.empty((sum(ranks), x_shape[-1]), device=x.device, dtype=compute_dtype)
            offset = 0
            for a, r in zip(a_ws, ranks, strict=True):
                a_cat[offset : offset + r].copy_(a)
                offset += r
        b_cast: list[torch.Tensor] = []
        for pos, b in enumerate(b_ws):
            cb = saved_b_cast[pos] if (saved_b_cast is not None and pos < len(saved_b_cast)) else None
            if cb is not None:
                if cur_stream is not None and cb.is_cuda:
                    cb.record_stream(cur_stream)
                b_cast.append(cb)
            else:
                b_cast.append(b if b.dtype == compute_dtype else b.to(compute_dtype))
        if cur_stream is not None and saved_h_all.is_cuda:
            saved_h_all.record_stream(cur_stream)
        ctx.save_for_backward(x_lora, saved_h_all.detach(), a_cat, *w_bases, *b_cast)
        ctx.n_projs = n
        ctx.ranks = ranks
        ctx.scales = scales
        ctx.compute_dtype = compute_dtype
        ctx.a_param_dtype = a_param_dtype
        ctx.x_shape = x_shape
        ctx.x_dtype = x.dtype
        out_views: list[torch.Tensor] = []
        for o in saved_outs:
            if cur_stream is not None and o.is_cuda:
                o.record_stream(cur_stream)
            od = o.detach()
            out_views.append(od.view_as(od))
        return tuple(out_views)

    @staticmethod
    @once_differentiable
    def backward(ctx, *grads: torch.Tensor | None):
        d_x, _, _, *rest = _fused_multi_proj_lora_bwd_core(ctx, grads, tensor_offset=3)
        return (d_x, None, None, *rest)


def _multi_proj_lora_with_replay(
    owner: nn.Module,
    slot_name: str,
    x: torch.Tensor,
    parts: tuple[tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor, float], ...],
    *,
    scope,
    margin_bytes: int,
) -> tuple[torch.Tensor, ...]:
    n = len(parts)
    w_bases = tuple(p[0] for p in parts)
    b_bases = tuple(p[1] for p in parts)
    a_ws = tuple(p[2] for p in parts)
    b_ws = tuple(p[3] for p in parts)
    scales = tuple(p[4] for p in parts)
    meta = (n, w_bases, b_bases, scales)
    compute_dtype = _resolve_lora_dtype(x, a_ws[0].dtype)
    weight_sig = (
        compute_dtype,
        tuple((p.shape, p.dtype, p.device, p._version) for p in (*a_ws, *b_ws)),
    )
    can_replay = (
        scope is not None
        and scope.is_reentrant
        and scope.grad_enabled
        and uses_direct_flash_replay()
        and not torch.compiler.is_compiling()
        and not torch.is_inference_mode_enabled()
        and not torch.is_anomaly_enabled()
        and not (x.is_cuda and is_cuda_stream_capturing())
    )
    if not torch.is_grad_enabled():
        outs, _, h_all, a_cat, b_cast, *_ = _fused_multi_proj_lora_fwd_impl(x, w_bases, b_bases, a_ws, b_ws, scales)
        if can_replay and not scope.is_recompute:
            slot = scope.slot(owner, slot_name)
            prev = slot.pop("lora", None)
            if prev is not None and prev[-1] is not None:
                prev[-1].release()
            # Never stash views aliasing live FSDP2 weights when dtype == compute_dtype.
            stashed_b = tuple(
                b_t.detach() if raw_b.dtype != compute_dtype else None for raw_b, b_t in zip(b_ws, b_cast, strict=True)
            )
            stash_bytes = (
                sum(o.nbytes for o in outs)
                + h_all.nbytes
                + a_cat.nbytes
                + sum(0 if bt is None else bt.nbytes for bt in stashed_b)
            )
            lease = reserve_recompute_replay_bytes(x.device, stash_bytes, reserve_margin_bytes=margin_bytes)
            if lease is not None:
                slot["lora"] = (
                    tuple(o.detach() for o in outs),
                    h_all.detach(),
                    a_cat.detach(),
                    stashed_b,
                    weight_sig,
                    lease,
                )
        return outs
    if can_replay and scope.is_recompute:
        slot = scope.slot(owner, slot_name)
        entry = slot.pop("lora", None)
        if entry is not None:
            saved_outs, saved_h, saved_a_cat, saved_b, saved_sig, lease = entry
            lease.release()
            n_tok = x.numel() // x.shape[-1]
            if (
                saved_sig == weight_sig
                and len(saved_outs) == n
                and all(
                    o.shape == (*x.shape[:-1], w.shape[0]) and o.dtype == x.dtype and o.device == x.device
                    for o, w in zip(saved_outs, w_bases, strict=True)
                )
                and saved_h.shape == (n_tok, sum(a.shape[0] for a in a_ws))
                and saved_h.dtype == compute_dtype
                and saved_h.device == x.device
                and (x.requires_grad or any(p.requires_grad for p in (*a_ws, *b_ws)))
            ):
                return _ReplayMultiProjLoRA.apply(x, meta, (saved_outs, saved_h, saved_a_cat, saved_b), *a_ws, *b_ws)
    return _FusedMultiProjLoRA.apply(x, meta, *a_ws, *b_ws)


def _fused_single_proj_lora_fwd_impl(
    x: torch.Tensor,
    w_base: torch.Tensor,
    b_base: torch.Tensor | None,
    a_w: torch.Tensor,
    b_w: torch.Tensor,
    scale: float,
):
    x_shape = x.shape
    x_2d = x.reshape(-1, x_shape[-1])
    a_param_dtype = a_w.dtype
    compute_dtype = _resolve_lora_dtype(x, a_param_dtype)
    x_lora = x_2d if x_2d.dtype == compute_dtype else x_2d.to(compute_dtype)
    a_c = a_w if a_w.dtype == compute_dtype else a_w.to(compute_dtype)
    b_c = b_w if b_w.dtype == compute_dtype else b_w.to(compute_dtype)
    h = F.linear(x_lora, a_c)
    out_2d = F.linear(x_2d, w_base, b_base)
    if b_c.dtype == out_2d.dtype:
        out_2d.addmm_(h, b_c.t(), beta=1.0, alpha=scale)
    else:
        out_2d.add_((F.linear(h, b_c) * scale).to(out_2d.dtype))
    return out_2d.view(*x_shape[:-1], w_base.shape[0]), x_lora, h, a_c, b_c, compute_dtype, a_param_dtype


def _fused_single_proj_lora_bwd_core(ctx, grad_out: torch.Tensor):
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
    zero_1 = _zero_1(g_lora.device, g_lora.dtype) if scale != 1.0 else None
    zero_fp32 = _zero_1(g_lora.device, torch.float32) if (scale != 1.0 and fp32_out) else None

    dh = None
    if need_x or need_a:
        dh = torch.mm(g_lora, b_c) if scale == 1.0 else torch.addmm(zero_1, g_lora, b_c, beta=0.0, alpha=scale)
    d_b = None
    if need_b:
        if fp32_out:
            d_b = (
                torch.mm(g_lora.t(), h, out_dtype=torch.float32)
                if scale == 1.0
                else torch.addmm(zero_fp32, g_lora.t(), h, beta=0.0, alpha=scale, out_dtype=torch.float32)
            )
        else:
            d_b = (
                torch.mm(g_lora.t(), h) if scale == 1.0 else torch.addmm(zero_1, g_lora.t(), h, beta=0.0, alpha=scale)
            )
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
    return d_x, None, None, d_a, d_b, None


class _FusedSingleProjLoRA(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_base: torch.Tensor,
        b_base: torch.Tensor | None,
        a_w: torch.Tensor,
        b_w: torch.Tensor,
        scale: float,
    ) -> torch.Tensor:
        out, x_lora, h, a_c, b_c, compute_dtype, a_param_dtype = _fused_single_proj_lora_fwd_impl(
            x, w_base, b_base, a_w, b_w, scale
        )
        ctx.save_for_backward(x_lora, h, w_base, a_c, b_c)
        ctx.x_shape = x.shape
        ctx.x_dtype = x.dtype
        ctx.a_param_dtype = a_param_dtype
        ctx.compute_dtype = compute_dtype
        ctx.scale = scale
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        return _fused_single_proj_lora_bwd_core(ctx, grad_out)


class _ReplaySingleProjLoRA(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_base: torch.Tensor,
        b_base: torch.Tensor | None,
        a_w: torch.Tensor,
        b_w: torch.Tensor,
        scale: float,
        saved_out: torch.Tensor,
        saved_h: torch.Tensor,
        saved_a_c: torch.Tensor | None,
        saved_b_c: torch.Tensor | None,
    ) -> torch.Tensor:
        del b_base
        x_shape = x.shape
        x_2d = x.reshape(-1, x_shape[-1])
        a_param_dtype = a_w.dtype
        compute_dtype = _resolve_lora_dtype(x, a_param_dtype)
        x_lora = x_2d if x_2d.dtype == compute_dtype else x_2d.to(compute_dtype)
        a_c = saved_a_c if saved_a_c is not None else (a_w if a_w.dtype == compute_dtype else a_w.to(compute_dtype))
        b_c = saved_b_c if saved_b_c is not None else (b_w if b_w.dtype == compute_dtype else b_w.to(compute_dtype))
        if x.is_cuda:
            cur_stream = torch.cuda.current_stream(x.device)
            saved_out.record_stream(cur_stream)
            saved_h.record_stream(cur_stream)
            if saved_a_c is not None:
                a_c.record_stream(cur_stream)
            if saved_b_c is not None:
                b_c.record_stream(cur_stream)
        ctx.save_for_backward(x_lora, saved_h.detach(), w_base, a_c, b_c)
        ctx.x_shape = x_shape
        ctx.x_dtype = x.dtype
        ctx.a_param_dtype = a_param_dtype
        ctx.compute_dtype = compute_dtype
        ctx.scale = scale
        od = saved_out.detach()
        return od.view_as(od)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        return (*_fused_single_proj_lora_bwd_core(ctx, grad_out), None, None, None, None)


class _SkipFwdSingleProjLoRA(torch.autograd.Function):
    """Pass-2 zero-alloc stub for LoRA ``o_proj`` when ``post_attention_layernorm`` replays Pass-1 ``saved_o``."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_base: torch.Tensor,
        b_base: torch.Tensor | None,
        a_w: torch.Tensor,
        b_w: torch.Tensor,
        scale: float,
        saved_h: torch.Tensor,
        saved_a_c: torch.Tensor | None,
        saved_b_c: torch.Tensor | None,
    ) -> torch.Tensor:
        del b_base
        x_shape = x.shape
        x_2d = x.reshape(-1, x_shape[-1])
        a_param_dtype = a_w.dtype
        compute_dtype = _resolve_lora_dtype(x, a_param_dtype)
        x_lora = x_2d if x_2d.dtype == compute_dtype else x_2d.to(compute_dtype)
        a_c = saved_a_c if saved_a_c is not None else (a_w if a_w.dtype == compute_dtype else a_w.to(compute_dtype))
        b_c = saved_b_c if saved_b_c is not None else (b_w if b_w.dtype == compute_dtype else b_w.to(compute_dtype))
        if x.is_cuda:
            cur_stream = torch.cuda.current_stream(x.device)
            saved_h.record_stream(cur_stream)
            if saved_a_c is not None:
                a_c.record_stream(cur_stream)
            if saved_b_c is not None:
                b_c.record_stream(cur_stream)
        ctx.save_for_backward(x_lora, saved_h.detach(), w_base, a_c, b_c)
        ctx.x_shape = x_shape
        ctx.x_dtype = x.dtype
        ctx.a_param_dtype = a_param_dtype
        ctx.compute_dtype = compute_dtype
        ctx.scale = scale
        return x.new_empty(1).expand(*x_shape[:-1], w_base.shape[0])

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        return (*_fused_single_proj_lora_bwd_core(ctx, grad_out), None, None, None)


def _single_proj_lora_with_replay(
    owner: nn.Module,
    slot_name: str,
    x: torch.Tensor,
    parts: tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor, float],
    *,
    scope,
    margin_bytes: int,
    skip_out_stash: bool = False,
    skip_fwd_pass2: bool = False,
) -> torch.Tensor:
    w_base, b_base, a_w, b_w, scale = parts
    compute_dtype = _resolve_lora_dtype(x, a_w.dtype)
    weight_sig = (
        compute_dtype,
        (a_w.shape, a_w.dtype, a_w.device, a_w._version),
        (b_w.shape, b_w.dtype, b_w.device, b_w._version),
    )
    can_replay = (
        scope is not None
        and scope.is_reentrant
        and scope.grad_enabled
        and uses_direct_flash_replay()
        and not torch.compiler.is_compiling()
        and not torch.is_inference_mode_enabled()
        and not torch.is_anomaly_enabled()
        and not (x.is_cuda and is_cuda_stream_capturing())
    )
    if not torch.is_grad_enabled():
        out, _, h, a_c, b_c, *_ = _fused_single_proj_lora_fwd_impl(x, w_base, b_base, a_w, b_w, scale)
        if can_replay and not scope.is_recompute:
            slot = scope.slot(owner, slot_name)
            prev = slot.pop("lora", None)
            if prev is not None and prev[-1] is not None:
                prev[-1].release()
            stashed_a = a_c.detach() if a_w.dtype != compute_dtype else None
            stashed_b = b_c.detach() if b_w.dtype != compute_dtype else None
            stash_bytes = (
                (0 if skip_out_stash else out.nbytes)
                + h.nbytes
                + (0 if stashed_a is None else stashed_a.nbytes)
                + (0 if stashed_b is None else stashed_b.nbytes)
            )
            lease = reserve_recompute_replay_bytes(x.device, stash_bytes, reserve_margin_bytes=margin_bytes)
            if lease is not None:
                slot["lora"] = (
                    None if skip_out_stash else out.detach(),
                    h.detach(),
                    stashed_a,
                    stashed_b,
                    weight_sig,
                    lease,
                )
        return out
    if can_replay and scope.is_recompute:
        slot = scope.slot(owner, slot_name)
        entry = slot.pop("lora", None)
        if entry is not None:
            saved_out, saved_h, saved_a, saved_b, saved_sig, lease = entry
            lease.release()
            n_tok = x.numel() // x.shape[-1]
            if (
                saved_sig == weight_sig
                and saved_h.shape == (n_tok, a_w.shape[0])
                and saved_h.dtype == compute_dtype
                and saved_h.device == x.device
                and (x.requires_grad or a_w.requires_grad or b_w.requires_grad)
            ):
                if skip_fwd_pass2:
                    return _SkipFwdSingleProjLoRA.apply(x, w_base, b_base, a_w, b_w, scale, saved_h, saved_a, saved_b)
                if (
                    saved_out is not None
                    and saved_out.shape == (*x.shape[:-1], w_base.shape[0])
                    and saved_out.dtype == x.dtype
                    and saved_out.device == x.device
                ):
                    return _ReplaySingleProjLoRA.apply(
                        x, w_base, b_base, a_w, b_w, scale, saved_out, saved_h, saved_a, saved_b
                    )
    return _FusedSingleProjLoRA.apply(x, w_base, b_base, a_w, b_w, scale)


def _o_proj_with_replay(attn: nn.Module, attn_output: torch.Tensor, scope) -> torch.Tensor:
    post_ctx = getattr(_post_attn_tls, "ctx", None)
    post_active = post_ctx is not None and post_ctx[0] is attn
    post_eligible = post_active and post_ctx[1]
    post_pass1 = post_active and post_ctx[2]
    post_pass2 = post_active and post_ctx[3]
    can_replay = post_ctx[4] if post_active else None
    lora_parts = _extract_fusable_lora_proj(attn.o_proj, attn_output) if uses_gemma4_fused_layer() else None
    if lora_parts is not None:
        return _single_proj_lora_with_replay(
            attn,
            "gemma4_o_proj_replay",
            attn_output,
            lora_parts,
            scope=scope,
            margin_bytes=0,
            skip_out_stash=post_pass1,
            skip_fwd_pass2=post_pass2,
        )
    if (
        post_pass2
        and torch.is_grad_enabled()
        and is_plain_replay_linear(attn.o_proj, attn_output)
        and (attn_output.requires_grad or attn.o_proj.weight.requires_grad)
    ):
        return SkipFwdLinearZeroAlloc.apply(attn_output, attn.o_proj.weight)
    if post_eligible and is_plain_replay_linear(attn.o_proj, attn_output):
        return F.linear(attn_output, attn.o_proj.weight)
    return _plain_linear_with_replay(
        attn, "gemma4_o_proj_replay", attn.o_proj, attn_output, scope=scope, margin_bytes=0, can_replay=can_replay
    )


def _peek_scope_slot(scope, owner: object, name: str, *, last: bool = False) -> dict | None:
    if scope is None:
        return None
    slots = scope._slots.get((id(owner), name))
    if not slots:
        return None
    idx = scope._cursors.get((id(owner), name), 0)
    if last:
        return slots[idx - 1] if 0 < idx <= len(slots) else None
    return slots[idx] if idx < len(slots) else None


def _apply_rotary_bshd_to_bhsd(states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    if supports_fused_rotary(states, cos, sin):
        return fused_rotary_bshd_to_bhsd(states, cos, sin)
    return modeling_gemma4.apply_rotary_pos_emb(states, cos, sin, unsqueeze_dim=2).transpose(1, 2)


def _can_use_fused_qkv_norm_rotary(
    attn,
    hidden_states: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, float] | None:
    """Return ``(q_weight, k_weight, eps)`` when ``q_norm/k_norm/v_norm`` and ``(cos, sin)`` qualify for 0-ULP fused
    norm+RoPE+layout store, else ``None``."""
    head_dim = attn.head_dim
    dtype = hidden_states.dtype
    if (
        hidden_states.ndim != 3
        or dtype not in QKV_ROTARY_DTYPES
        or not (QKV_ROTARY_MIN_HEAD_DIM <= head_dim <= QKV_ROTARY_MAX_HEAD_DIM)
        or (head_dim & (head_dim - 1)) != 0
        or not (cos.is_cuda and sin.is_cuda)
        or cos.device != hidden_states.device
        or sin.device != hidden_states.device
        or cos.dtype != dtype
        or sin.dtype != dtype
        or cos.ndim != 3
        or sin.ndim != 3
        or cos.shape != sin.shape
        or cos.shape[-1] != head_dim
        or cos.shape[1] != hidden_states.shape[1]
        or cos.shape[0] not in (1, hidden_states.shape[0])
        or cos.stride(-1) != 1
        or sin.stride(-1) != 1
        or cos.stride() != sin.stride()
        or cos.requires_grad
        or sin.requires_grad
    ):
        return None
    q_norm, k_norm, v_norm = attn.q_norm, attn.k_norm, attn.v_norm
    q_weight = getattr(q_norm, "weight", None)
    k_weight = getattr(k_norm, "weight", None)
    q_eps = getattr(q_norm, "eps", getattr(q_norm, "variance_epsilon", None))
    k_eps = getattr(k_norm, "eps", getattr(k_norm, "variance_epsilon", None))
    v_eps = getattr(v_norm, "eps", getattr(v_norm, "variance_epsilon", None))
    if (
        q_weight is None
        or k_weight is None
        or q_weight.dtype != dtype
        or k_weight.dtype != dtype
        or type(q_weight.data) is not torch.Tensor
        or type(k_weight.data) is not torch.Tensor
        or q_weight.shape != (head_dim,)
        or k_weight.shape != (head_dim,)
        or _has_module_hooks(q_norm)
        or _has_module_hooks(k_norm)
        or _has_module_hooks(v_norm)
        or "forward" in vars(q_norm)
        or "forward" in vars(k_norm)
        or "forward" in vars(v_norm)
        or not getattr(q_norm, "with_scale", True)
        or not getattr(k_norm, "with_scale", True)
        or getattr(v_norm, "with_scale", True)
        or getattr(v_norm, "weight", None) is not None
        or q_eps is None
        or q_eps != k_eps
        or q_eps != v_eps
    ):
        return None
    return q_weight, k_weight, float(q_eps)


def _resolve_qkv_target_layout(
    attn,
    is_flex_sliding: bool,
    batch: int,
    seq_len: int,
    q_heads: int,
    kv_heads: int,
    dtype: torch.dtype,
    device: torch.device,
    attention_mask: torch.Tensor | None,
    dropout: float,
    kwargs: dict,
) -> str:
    if is_flex_sliding and uses_gh_tiled_wide(
        attn,
        batch,
        seq_len,
        q_heads,
        kv_heads,
        attn.head_dim,
        dtype,
        device,
        attention_mask,
        attn.sliding_window,
        dropout,
        kwargs,
    ):
        return "gh_bhsd"
    if is_flex_sliding and uses_bshd_sliding_flash(
        attn,
        batch,
        seq_len,
        q_heads,
        kv_heads,
        attn.head_dim,
        dtype,
        device,
        attention_mask,
        attn.sliding_window,
        dropout,
        kwargs,
    ):
        return "bshd"
    return "bhsd"


def _qkv_norm_rotary_packed_with_replay(
    attn,
    slot_key: str,
    qkv_packed: torch.Tensor,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
    q_heads: int,
    kv_heads: int,
    head_dim: int,
    *,
    layout: str,
    shared_kv: bool,
    scope,
    margin_bytes: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    can_replay = (
        scope is not None
        and scope.is_reentrant
        and scope.grad_enabled
        and uses_direct_flash_replay()
        and qkv_packed.shape[0] * qkv_packed.shape[1] >= _GEMMA4_QKV_NR_REPLAY_MIN_TOKENS
        and not torch.compiler.is_compiling()
        and not torch.is_inference_mode_enabled()
        and not torch.is_anomaly_enabled()
        and not (qkv_packed.is_cuda and is_cuda_stream_capturing())
    )
    if can_replay:
        slot = scope.slot(attn, slot_key)
        sig = (
            qkv_packed.shape,
            qkv_packed.dtype,
            qkv_packed.device,
            w_q.shape,
            w_q.dtype,
            w_q._version,
            w_k.shape,
            w_k.dtype,
            w_k._version,
            cos.shape,
            cos.dtype,
            cos.stride(),
            cos._version,
            sin.shape,
            sin.dtype,
            sin.stride(),
            sin._version,
            layout,
            shared_kv,
            q_heads,
            kv_heads,
            head_dim,
            eps,
        )
        if not scope.is_recompute and not torch.is_grad_enabled():
            prev = slot.pop("qkv_nr", None)
            if prev is not None and prev[-1] is not None:
                prev[-1].release()
            q_o, k_o, v_o, rstd_1d = fused_qkv_rmsnorm_rotary_with_rstd(
                qkv_packed,
                w_q,
                w_k,
                cos,
                sin,
                eps,
                q_heads,
                kv_heads,
                head_dim,
                layout=layout,
                shared_kv=shared_kv,
            )
            if rstd_1d is not None:
                nbytes = q_o.nbytes + k_o.nbytes + v_o.nbytes + rstd_1d.nbytes
                lease = reserve_recompute_replay_bytes(q_o.device, nbytes, reserve_margin_bytes=margin_bytes)
                if lease is not None:
                    slot["qkv_nr"] = (q_o.detach(), k_o.detach(), v_o.detach(), rstd_1d.detach(), sig, lease)
            return q_o, k_o, v_o
        if scope.is_recompute and torch.is_grad_enabled():
            entry = slot.pop("qkv_nr", None)
            if entry is not None:
                sq, sk, sv, sr, saved_sig, lease = entry
                if lease is not None:
                    lease.release()
                if (
                    saved_sig == sig
                    and sr.device == qkv_packed.device
                    and sr.dtype == torch.float32
                    and (qkv_packed.requires_grad or w_q.requires_grad or w_k.requires_grad)
                ):
                    return replay_fused_qkv_rmsnorm_rotary(
                        qkv_packed,
                        w_q,
                        w_k,
                        cos,
                        sin,
                        sq,
                        sk,
                        sv,
                        sr,
                        q_heads,
                        kv_heads,
                        head_dim,
                        layout=layout,
                        shared_kv=shared_kv,
                    )
    fn = fused_qk_shared_rmsnorm_rotary if shared_kv else fused_qkv_rmsnorm_rotary
    return fn(qkv_packed, w_q, w_k, cos, sin, eps, q_heads, kv_heads, head_dim, layout=layout)


def _qkv_norm_rotary_sep_with_replay(
    attn,
    slot_key: str,
    q_raw: torch.Tensor,
    k_raw: torch.Tensor,
    v_raw: torch.Tensor | None,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
    q_heads: int,
    kv_heads: int,
    head_dim: int,
    *,
    layout: str,
    shared_kv: bool,
    scope,
    margin_bytes: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    can_replay = (
        scope is not None
        and scope.is_reentrant
        and scope.grad_enabled
        and uses_direct_flash_replay()
        and q_raw.shape[0] * q_raw.shape[1] >= _GEMMA4_QKV_NR_REPLAY_MIN_TOKENS
        and not torch.compiler.is_compiling()
        and not torch.is_inference_mode_enabled()
        and not torch.is_anomaly_enabled()
        and not (q_raw.is_cuda and is_cuda_stream_capturing())
    )
    if can_replay:
        slot = scope.slot(attn, slot_key)
        sig = (
            q_raw.shape,
            k_raw.shape,
            v_raw.shape if v_raw is not None else None,
            q_raw.dtype,
            k_raw.dtype,
            v_raw.dtype if v_raw is not None else None,
            q_raw.device,
            w_q.shape,
            w_q.dtype,
            w_q._version,
            w_k.shape,
            w_k.dtype,
            w_k._version,
            cos.shape,
            cos.dtype,
            cos.stride(),
            cos._version,
            sin.shape,
            sin.dtype,
            sin.stride(),
            sin._version,
            layout,
            shared_kv,
            q_heads,
            kv_heads,
            head_dim,
            eps,
        )
        if not scope.is_recompute and not torch.is_grad_enabled():
            prev = slot.pop("qkv_nr", None)
            if prev is not None and prev[-1] is not None:
                prev[-1].release()
            q_o, k_o, v_o, rstd_1d = fused_qkv_rmsnorm_rotary_sep_with_rstd(
                q_raw,
                k_raw,
                v_raw,
                w_q,
                w_k,
                cos,
                sin,
                eps,
                q_heads,
                kv_heads,
                head_dim,
                layout=layout,
                shared_kv=shared_kv,
            )
            if rstd_1d is not None:
                nbytes = q_o.nbytes + k_o.nbytes + v_o.nbytes + rstd_1d.nbytes
                lease = reserve_recompute_replay_bytes(q_o.device, nbytes, reserve_margin_bytes=margin_bytes)
                if lease is not None:
                    slot["qkv_nr"] = (q_o.detach(), k_o.detach(), v_o.detach(), rstd_1d.detach(), sig, lease)
            return q_o, k_o, v_o
        if scope.is_recompute and torch.is_grad_enabled():
            entry = slot.pop("qkv_nr", None)
            if entry is not None:
                sq, sk, sv, sr, saved_sig, lease = entry
                if lease is not None:
                    lease.release()
                if (
                    saved_sig == sig
                    and sr.device == q_raw.device
                    and sr.dtype == torch.float32
                    and (
                        q_raw.requires_grad
                        or k_raw.requires_grad
                        or (v_raw is not None and v_raw.requires_grad)
                        or w_q.requires_grad
                        or w_k.requires_grad
                    )
                ):
                    return replay_fused_qkv_rmsnorm_rotary_sep(
                        q_raw,
                        k_raw,
                        v_raw,
                        w_q,
                        w_k,
                        cos,
                        sin,
                        sq,
                        sk,
                        sv,
                        sr,
                        q_heads,
                        kv_heads,
                        head_dim,
                        layout=layout,
                        shared_kv=shared_kv,
                    )
    if shared_kv:
        return fused_qk_shared_rmsnorm_rotary_sep(
            q_raw, k_raw, w_q, w_k, cos, sin, eps, q_heads, kv_heads, head_dim, layout=layout
        )
    assert v_raw is not None
    return fused_qkv_rmsnorm_rotary_sep(
        q_raw, k_raw, v_raw, w_q, w_k, cos, sin, eps, q_heads, kv_heads, head_dim, layout=layout
    )


@takes_legacy_cache_names
def _gemma4_attention_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor | None,
    shared_kv_states,
    cache=None,
    **kwargs,
):
    """Upstream ``Gemma4TextAttention.forward`` with bit-exact fused Q+K RoPE + transpose on CUDA."""
    precomp_entry = getattr(_post_attn_tls, "precomp_qkv", None)
    precomp: tuple | None = None
    if precomp_entry is not None and precomp_entry[0] is self:
        _post_attn_tls.precomp_qkv = None
        precomp = precomp_entry

    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)
    cos, sin = position_embeddings

    impl = self.config._attn_implementation
    if self.__dict__.get("_halo_attn_impl") == impl:
        attention_interface = self.__dict__["_halo_attn_fn"]
    else:
        attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(impl, modeling_gemma4.eager_attention_forward)
        self.__dict__["_halo_attn_impl"] = impl
        self.__dict__["_halo_attn_fn"] = attention_interface

    dropout = self.attention_dropout if self.training else 0.0

    if self.is_kv_shared_layer:
        if precomp is not None and precomp[1] == "q_only":
            q_raw = precomp[2]
        else:
            q_scope = active_recompute_scope()
            q_lora = _extract_fusable_lora_proj(self.q_proj, hidden_states) if uses_gemma4_fused_layer() else None
            if q_lora is not None:
                q_raw = _single_proj_lora_with_replay(
                    self,
                    "gemma4_q_only_replay",
                    hidden_states,
                    q_lora,
                    scope=q_scope,
                    margin_bytes=_GEMMA4_TIER3_REPLAY_MARGIN_BYTES,
                )
            else:
                q_raw = _plain_linear_with_replay(
                    self,
                    "gemma4_q_only_replay",
                    self.q_proj,
                    hidden_states,
                    scope=q_scope,
                    margin_bytes=_GEMMA4_TIER3_REPLAY_MARGIN_BYTES,
                )
        query_states = self.q_norm(q_raw.view(hidden_shape))
        query_states = _apply_rotary_bshd_to_bhsd(query_states, cos, sin)
        key_states, value_states = shared_kv_states[self.layer_type]
    else:
        fused_layer = uses_gemma4_fused_layer()
        is_flex_sliding = (
            attention_interface is flex_sliding_attention and cache is None and not self.store_full_length_kv
        )
        rotary_done = False
        if (
            self.v_proj is not None
            and fused_layer
            and (precomp is not None or _can_use_fused_projs(hidden_states, self.q_proj, self.k_proj, self.v_proj))
        ):
            q_out = self.q_proj.weight.shape[0]
            k_out, v_out = self.k_proj.weight.shape[0], self.v_proj.weight.shape[0]
            qkv_ws = (self.q_proj.weight, self.k_proj.weight, self.v_proj.weight)
            qkv_order = _find_contiguous_weight_order(*qkv_ws) if precomp is None else None
            kv_order = (
                _find_contiguous_weight_order(self.k_proj.weight, self.v_proj.weight)
                if (precomp is None and qkv_order is None)
                else None
            )
            attn_scope = active_recompute_scope()
            can_alias_qkv = qkv_order == (0, 1, 2)
            can_unckpt_permuted = (attn_scope is None and (qkv_order is not None or kv_order is not None)) or (
                precomp is not None and precomp[1] in ("qkv_packed", "q_and_kv_packed", "qk_and_v_packed")
            )
            qkv_norm_spec = (
                _can_use_fused_qkv_norm_rotary(self, hidden_states, cos, sin)
                if (
                    k_out == v_out
                    and q_out % self.head_dim == 0
                    and k_out % self.head_dim == 0
                    and (can_alias_qkv or can_unckpt_permuted or uses_gemma4_fused_qkv_sep())
                )
                else None
            )
            if qkv_norm_spec is not None:
                q_weight, k_weight, q_eps = qkv_norm_spec
                q_heads, kv_heads = q_out // self.head_dim, k_out // self.head_dim
                target_layout = _resolve_qkv_target_layout(
                    self,
                    is_flex_sliding,
                    input_shape[0],
                    input_shape[1],
                    q_heads,
                    kv_heads,
                    hidden_states.dtype,
                    hidden_states.device,
                    attention_mask,
                    dropout,
                    kwargs,
                )
                if precomp is not None and precomp[1] == "qkv_packed":
                    qkv_packed, p_order = precomp[2], precomp[3]
                    dims_by_id = (q_out, k_out, v_out)
                    offs = [0, 0, 0]
                    cur_off = 0
                    for idx_p in p_order:
                        offs[idx_p] = cur_off
                        cur_off += dims_by_id[idx_p]
                    query_states, key_states, value_states = fused_qkv_rmsnorm_rotary(
                        qkv_packed,
                        q_weight,
                        k_weight,
                        cos,
                        sin,
                        q_eps,
                        q_heads,
                        kv_heads,
                        self.head_dim,
                        layout=target_layout,
                        q_in_off=offs[0],
                        k_in_off=offs[1],
                        v_in_off=offs[2],
                    )
                elif precomp is not None and precomp[1] == "q_and_kv_packed":
                    q_raw, kv_packed, v_first = precomp[2], precomp[3], precomp[4]
                    query_states, key_states, value_states = fused_qkv_rmsnorm_rotary_q_and_kv(
                        q_raw,
                        kv_packed,
                        q_weight,
                        k_weight,
                        cos,
                        sin,
                        q_eps,
                        q_heads,
                        kv_heads,
                        self.head_dim,
                        layout=target_layout,
                        v_first=v_first,
                    )
                elif precomp is not None and precomp[1] == "qk_and_v_packed":
                    qk_packed, v_raw, k_first = precomp[2], precomp[3], precomp[4]
                    query_states, key_states, value_states = fused_qkv_rmsnorm_rotary_qk_and_v(
                        qk_packed,
                        v_raw,
                        q_weight,
                        k_weight,
                        cos,
                        sin,
                        q_eps,
                        q_heads,
                        kv_heads,
                        self.head_dim,
                        layout=target_layout,
                        k_first=k_first,
                    )
                elif precomp is not None and precomp[1] == "multi":
                    q_raw, k_raw, v_raw = precomp[2]
                    query_states, key_states, value_states = fused_qkv_rmsnorm_rotary_sep(
                        q_raw,
                        k_raw,
                        v_raw,
                        q_weight,
                        k_weight,
                        cos,
                        sin,
                        q_eps,
                        q_heads,
                        kv_heads,
                        self.head_dim,
                        layout=target_layout,
                    )
                elif can_alias_qkv:
                    qkv_packed = _stacked_linear_with_replay(
                        self,
                        "gemma4_qkv_replay",
                        hidden_states,
                        qkv_ws,
                        scope=attn_scope,
                        margin_bytes=_GEMMA4_TIER3_REPLAY_MARGIN_BYTES,
                    )
                    query_states, key_states, value_states = _qkv_norm_rotary_packed_with_replay(
                        self,
                        "gemma4_qkv_nr_replay",
                        qkv_packed,
                        q_weight,
                        k_weight,
                        cos,
                        sin,
                        q_eps,
                        q_heads,
                        kv_heads,
                        self.head_dim,
                        layout=target_layout,
                        shared_kv=False,
                        scope=attn_scope,
                        margin_bytes=_GEMMA4_TIER3_REPLAY_MARGIN_BYTES,
                    )
                elif qkv_order is not None and attn_scope is None:
                    dims_by_id = (q_out, k_out, v_out)
                    offs = [0, 0, 0]
                    cur_off = 0
                    for idx_p in qkv_order:
                        offs[idx_p] = cur_off
                        cur_off += dims_by_id[idx_p]
                    ordered_ws = tuple(qkv_ws[idx_p] for idx_p in qkv_order)
                    qkv_packed = _FusedStackedLinear.apply(hidden_states, *ordered_ws)
                    query_states, key_states, value_states = fused_qkv_rmsnorm_rotary(
                        qkv_packed,
                        q_weight,
                        k_weight,
                        cos,
                        sin,
                        q_eps,
                        q_heads,
                        kv_heads,
                        self.head_dim,
                        layout=target_layout,
                        q_in_off=offs[0],
                        k_in_off=offs[1],
                        v_in_off=offs[2],
                    )
                elif kv_order is not None and attn_scope is None:
                    v_first = kv_order == (1, 0)
                    w_kv0, w_kv1 = (
                        (self.v_proj.weight, self.k_proj.weight)
                        if v_first
                        else (self.k_proj.weight, self.v_proj.weight)
                    )
                    q_raw, kv_packed = _FusedQAndStackedKVLinear.apply(hidden_states, self.q_proj.weight, w_kv0, w_kv1)
                    query_states, key_states, value_states = fused_qkv_rmsnorm_rotary_q_and_kv(
                        q_raw,
                        kv_packed,
                        q_weight,
                        k_weight,
                        cos,
                        sin,
                        q_eps,
                        q_heads,
                        kv_heads,
                        self.head_dim,
                        layout=target_layout,
                        v_first=v_first,
                    )
                else:
                    q_raw, k_raw, v_raw = _multi_proj_with_replay(
                        self,
                        "gemma4_qkv_replay",
                        hidden_states,
                        qkv_ws,
                        scope=attn_scope,
                        margin_bytes=_GEMMA4_TIER3_REPLAY_MARGIN_BYTES,
                    )
                    query_states, key_states, value_states = _qkv_norm_rotary_sep_with_replay(
                        self,
                        "gemma4_qkv_nr_replay",
                        q_raw,
                        k_raw,
                        v_raw,
                        q_weight,
                        k_weight,
                        cos,
                        sin,
                        q_eps,
                        q_heads,
                        kv_heads,
                        self.head_dim,
                        layout=target_layout,
                        shared_kv=False,
                        scope=attn_scope,
                        margin_bytes=_GEMMA4_TIER3_REPLAY_MARGIN_BYTES,
                    )
                rotary_done = True
            else:
                k_weight = getattr(self.k_norm, "weight", None)
                k_eps = getattr(self.k_norm, "eps", getattr(self.k_norm, "variance_epsilon", None))
                v_eps = getattr(self.v_norm, "eps", getattr(self.v_norm, "variance_epsilon", None))
                if precomp is not None and precomp[1] == "q_and_kv_packed_fallback":
                    q_raw, kv_packed = precomp[2], precomp[3]
                    query_states = self.q_norm(q_raw.view(hidden_shape))
                    key_normed, value_bshd = fused_kv_packed_rmsnorm(
                        kv_packed, k_weight, k_eps, k_out // self.head_dim, self.head_dim
                    )
                    value_states = value_bshd.transpose(1, 2)
                elif precomp is not None and precomp[1] == "multi":
                    q_raw, k_raw, v_raw = precomp[2]
                    query_states = self.q_norm(q_raw.view(hidden_shape))
                    key_normed = self.k_norm(k_raw.view(hidden_shape))
                    value_states = self.v_norm(v_raw.view(hidden_shape)).transpose(1, 2)
                elif (
                    _can_alias_cat_dim0(self.k_proj.weight, self.v_proj.weight)
                    and k_out == v_out
                    and k_out % self.head_dim == 0
                    and 1 <= self.head_dim <= _KV_PACKED_MAX_HEAD_DIM
                    and (self.head_dim & (self.head_dim - 1)) == 0
                    and k_weight is not None
                    and k_weight.dtype == hidden_states.dtype
                    and type(k_weight.data) is torch.Tensor
                    and not _has_module_hooks(self.k_norm)
                    and not _has_module_hooks(self.v_norm)
                    and "forward" not in vars(self.k_norm)
                    and "forward" not in vars(self.v_norm)
                    and getattr(self.k_norm, "with_scale", True)
                    and not getattr(self.v_norm, "with_scale", True)
                    and getattr(self.v_norm, "weight", None) is None
                    and k_eps is not None
                    and k_eps == v_eps
                ):
                    q_raw, kv_packed = _FusedQAndStackedKVLinear.apply(
                        hidden_states, self.q_proj.weight, self.k_proj.weight, self.v_proj.weight
                    )
                    query_states = self.q_norm(q_raw.view(hidden_shape))
                    key_normed, value_bshd = fused_kv_packed_rmsnorm(
                        kv_packed, k_weight, k_eps, k_out // self.head_dim, self.head_dim
                    )
                    value_states = value_bshd.transpose(1, 2)
                else:
                    q_raw, k_raw, v_raw = _FusedMultiProjLinear.apply(
                        hidden_states, self.q_proj.weight, self.k_proj.weight, self.v_proj.weight
                    )
                    query_states = self.q_norm(q_raw.view(hidden_shape))
                    key_normed = self.k_norm(k_raw.view(hidden_shape))
                    value_states = self.v_norm(v_raw.view(hidden_shape)).transpose(1, 2)
        elif (
            self.v_proj is not None
            and fused_layer
            and (qkv_lora := _extract_multi_proj_lora_args(hidden_states, self.q_proj, self.k_proj, self.v_proj))
            is not None
        ):
            q_raw, k_raw, v_raw = _multi_proj_lora_with_replay(
                self,
                "gemma4_qkv_lora_replay",
                hidden_states,
                qkv_lora,
                scope=active_recompute_scope(),
                margin_bytes=_GEMMA4_TIER3_REPLAY_MARGIN_BYTES,
            )
            q_out, k_out, v_out = qkv_lora[0][0].shape[0], qkv_lora[1][0].shape[0], qkv_lora[2][0].shape[0]
            qkv_norm_spec = (
                _can_use_fused_qkv_norm_rotary(self, hidden_states, cos, sin)
                if (
                    uses_gemma4_fused_qkv_sep()
                    and k_out == v_out
                    and q_out % self.head_dim == 0
                    and k_out % self.head_dim == 0
                )
                else None
            )
            if qkv_norm_spec is not None:
                q_weight, k_weight, q_eps = qkv_norm_spec
                q_heads, kv_heads = q_out // self.head_dim, k_out // self.head_dim
                target_layout = _resolve_qkv_target_layout(
                    self,
                    is_flex_sliding,
                    input_shape[0],
                    input_shape[1],
                    q_heads,
                    kv_heads,
                    hidden_states.dtype,
                    hidden_states.device,
                    attention_mask,
                    dropout,
                    kwargs,
                )
                query_states, key_states, value_states = _qkv_norm_rotary_sep_with_replay(
                    self,
                    "gemma4_qkv_nr_replay",
                    q_raw,
                    k_raw,
                    v_raw,
                    q_weight,
                    k_weight,
                    cos,
                    sin,
                    q_eps,
                    q_heads,
                    kv_heads,
                    self.head_dim,
                    layout=target_layout,
                    shared_kv=False,
                    scope=active_recompute_scope(),
                    margin_bytes=_GEMMA4_TIER3_REPLAY_MARGIN_BYTES,
                )
                rotary_done = True
            else:
                query_states = self.q_norm(q_raw.view(hidden_shape))
                key_normed = self.k_norm(k_raw.view(hidden_shape))
                value_states = self.v_norm(v_raw.view(hidden_shape)).transpose(1, 2)
        elif (
            self.v_proj is None
            and fused_layer
            and (qk_lora := _extract_multi_proj_lora_args(hidden_states, self.q_proj, self.k_proj)) is not None
        ):
            q_raw, k_raw = _multi_proj_lora_with_replay(
                self,
                "gemma4_qk_lora_replay",
                hidden_states,
                qk_lora,
                scope=active_recompute_scope(),
                margin_bytes=_GEMMA4_TIER3_REPLAY_MARGIN_BYTES,
            )
            q_out, k_out = qk_lora[0][0].shape[0], qk_lora[1][0].shape[0]
            qk_norm_spec = (
                _can_use_fused_qkv_norm_rotary(self, hidden_states, cos, sin)
                if (uses_gemma4_fused_qkv_sep() and q_out % self.head_dim == 0 and k_out % self.head_dim == 0)
                else None
            )
            if qk_norm_spec is not None:
                q_weight, k_weight, q_eps = qk_norm_spec
                q_heads, kv_heads = q_out // self.head_dim, k_out // self.head_dim
                target_layout = _resolve_qkv_target_layout(
                    self,
                    is_flex_sliding,
                    input_shape[0],
                    input_shape[1],
                    q_heads,
                    kv_heads,
                    hidden_states.dtype,
                    hidden_states.device,
                    attention_mask,
                    dropout,
                    kwargs,
                )
                query_states, key_states, value_states = _qkv_norm_rotary_sep_with_replay(
                    self,
                    "gemma4_qk_nr_replay",
                    q_raw,
                    k_raw,
                    None,
                    q_weight,
                    k_weight,
                    cos,
                    sin,
                    q_eps,
                    q_heads,
                    kv_heads,
                    self.head_dim,
                    layout=target_layout,
                    shared_kv=True,
                    scope=active_recompute_scope(),
                    margin_bytes=_GEMMA4_TIER3_REPLAY_MARGIN_BYTES,
                )
                rotary_done = True
            else:
                query_states = self.q_norm(q_raw.view(hidden_shape))
                key_states = k_raw.view(hidden_shape)
                k_weight = getattr(self.k_norm, "weight", None)
                k_eps = getattr(self.k_norm, "eps", getattr(self.k_norm, "variance_epsilon", None))
                v_eps = getattr(self.v_norm, "eps", getattr(self.v_norm, "variance_epsilon", None))
                if (
                    key_states.is_cuda
                    and k_weight is not None
                    and k_weight.dtype == key_states.dtype
                    and type(k_weight.data) is torch.Tensor
                    and not _has_module_hooks(self.k_norm)
                    and not _has_module_hooks(self.v_norm)
                    and "forward" not in vars(self.k_norm)
                    and "forward" not in vars(self.v_norm)
                    and getattr(self.k_norm, "with_scale", True)
                    and not getattr(self.v_norm, "with_scale", True)
                    and getattr(self.v_norm, "weight", None) is None
                    and k_eps is not None
                    and k_eps == v_eps
                ):
                    key_normed, value_states = fused_kv_shared_rmsnorm_bhsd(key_states, k_weight, k_eps)
                else:
                    key_normed = self.k_norm(key_states)
                    value_states = self.v_norm(key_states).transpose(1, 2)
        else:
            qk_norm_spec = None
            qk_order = None
            attn_scope = active_recompute_scope()
            if (
                self.v_proj is None
                and fused_layer
                and (precomp is not None or _can_use_fused_projs(hidden_states, self.q_proj, self.k_proj))
                and self.q_proj.weight.shape[0] % self.head_dim == 0
                and self.k_proj.weight.shape[0] % self.head_dim == 0
            ):
                if precomp is not None and precomp[1] == "qk_packed":
                    qk_norm_spec = _can_use_fused_qkv_norm_rotary(self, hidden_states, cos, sin)
                elif precomp is not None and precomp[1] == "multi":
                    if uses_gemma4_fused_qkv_sep():
                        qk_norm_spec = _can_use_fused_qkv_norm_rotary(self, hidden_states, cos, sin)
                else:
                    qk_order = _find_contiguous_weight_order(self.q_proj.weight, self.k_proj.weight)
                    if (
                        qk_order == (0, 1)
                        or (qk_order == (1, 0) and attn_scope is None)
                        or uses_gemma4_fused_qkv_sep()
                    ):
                        qk_norm_spec = _can_use_fused_qkv_norm_rotary(self, hidden_states, cos, sin)
            if qk_norm_spec is not None:
                q_weight, k_weight, q_eps = qk_norm_spec
                q_heads = self.q_proj.weight.shape[0] // self.head_dim
                kv_heads = self.k_proj.weight.shape[0] // self.head_dim
                target_layout = _resolve_qkv_target_layout(
                    self,
                    is_flex_sliding,
                    input_shape[0],
                    input_shape[1],
                    q_heads,
                    kv_heads,
                    hidden_states.dtype,
                    hidden_states.device,
                    attention_mask,
                    dropout,
                    kwargs,
                )
                if precomp is not None and precomp[1] == "qk_packed":
                    qk_packed, p_order = precomp[2], precomp[3]
                    q_in_off = 0 if p_order == (0, 1) else kv_heads * self.head_dim
                    k_in_off = q_heads * self.head_dim if p_order == (0, 1) else 0
                    query_states, key_states, value_states = fused_qk_shared_rmsnorm_rotary(
                        qk_packed,
                        q_weight,
                        k_weight,
                        cos,
                        sin,
                        q_eps,
                        q_heads,
                        kv_heads,
                        self.head_dim,
                        layout=target_layout,
                        q_in_off=q_in_off,
                        k_in_off=k_in_off,
                    )
                elif precomp is not None and precomp[1] == "multi":
                    q_raw, k_raw = precomp[2]
                    query_states, key_states, value_states = fused_qk_shared_rmsnorm_rotary_sep(
                        q_raw,
                        k_raw,
                        q_weight,
                        k_weight,
                        cos,
                        sin,
                        q_eps,
                        q_heads,
                        kv_heads,
                        self.head_dim,
                        layout=target_layout,
                    )
                elif qk_order == (0, 1):
                    qk_packed = _stacked_linear_with_replay(
                        self,
                        "gemma4_qk_replay",
                        hidden_states,
                        (self.q_proj.weight, self.k_proj.weight),
                        scope=attn_scope,
                        margin_bytes=_GEMMA4_TIER3_REPLAY_MARGIN_BYTES,
                    )
                    query_states, key_states, value_states = _qkv_norm_rotary_packed_with_replay(
                        self,
                        "gemma4_qk_nr_replay",
                        qk_packed,
                        q_weight,
                        k_weight,
                        cos,
                        sin,
                        q_eps,
                        q_heads,
                        kv_heads,
                        self.head_dim,
                        layout=target_layout,
                        shared_kv=True,
                        scope=attn_scope,
                        margin_bytes=_GEMMA4_TIER3_REPLAY_MARGIN_BYTES,
                    )
                elif qk_order == (1, 0) and attn_scope is None:
                    qk_packed = _FusedStackedLinear.apply(hidden_states, self.k_proj.weight, self.q_proj.weight)
                    query_states, key_states, value_states = fused_qk_shared_rmsnorm_rotary(
                        qk_packed,
                        q_weight,
                        k_weight,
                        cos,
                        sin,
                        q_eps,
                        q_heads,
                        kv_heads,
                        self.head_dim,
                        layout=target_layout,
                        q_in_off=kv_heads * self.head_dim,
                        k_in_off=0,
                    )
                else:
                    q_raw, k_raw = _multi_proj_with_replay(
                        self,
                        "gemma4_qk_replay",
                        hidden_states,
                        (self.q_proj.weight, self.k_proj.weight),
                        scope=attn_scope,
                        margin_bytes=_GEMMA4_TIER3_REPLAY_MARGIN_BYTES,
                    )
                    query_states, key_states, value_states = _qkv_norm_rotary_sep_with_replay(
                        self,
                        "gemma4_qk_nr_replay",
                        q_raw,
                        k_raw,
                        None,
                        q_weight,
                        k_weight,
                        cos,
                        sin,
                        q_eps,
                        q_heads,
                        kv_heads,
                        self.head_dim,
                        layout=target_layout,
                        shared_kv=True,
                        scope=attn_scope,
                        margin_bytes=_GEMMA4_TIER3_REPLAY_MARGIN_BYTES,
                    )
                rotary_done = True
            else:
                if precomp is not None and precomp[1] == "multi":
                    q_raw, k_raw = precomp[2]
                    query_states = self.q_norm(q_raw.view(hidden_shape))
                    key_states = k_raw.view(hidden_shape)
                elif (
                    self.v_proj is None
                    and fused_layer
                    and _can_use_fused_projs(hidden_states, self.q_proj, self.k_proj)
                ):
                    q_raw, k_raw = _FusedMultiProjLinear.apply(hidden_states, self.q_proj.weight, self.k_proj.weight)
                    query_states = self.q_norm(q_raw.view(hidden_shape))
                    key_states = k_raw.view(hidden_shape)
                else:
                    query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape))
                    key_states = self.k_proj(hidden_states).view(hidden_shape)
                k_weight = getattr(self.k_norm, "weight", None)
                k_eps = getattr(self.k_norm, "eps", getattr(self.k_norm, "variance_epsilon", None))
                v_eps = getattr(self.v_norm, "eps", getattr(self.v_norm, "variance_epsilon", None))
                if (
                    self.v_proj is None
                    and key_states.is_cuda
                    and fused_layer
                    and k_weight is not None
                    and k_weight.dtype == key_states.dtype
                    and type(k_weight.data) is torch.Tensor
                    and not _has_module_hooks(self.k_norm)
                    and not _has_module_hooks(self.v_norm)
                    and "forward" not in vars(self.k_norm)
                    and "forward" not in vars(self.v_norm)
                    and getattr(self.k_norm, "with_scale", True)
                    and not getattr(self.v_norm, "with_scale", True)
                    and getattr(self.v_norm, "weight", None) is None
                    and k_eps is not None
                    and k_eps == v_eps
                ):
                    key_normed, value_states = fused_kv_shared_rmsnorm_bhsd(key_states, k_weight, k_eps)
                else:
                    value_states = (
                        self.v_proj(hidden_states).view(hidden_shape) if self.v_proj is not None else key_states
                    )
                    key_normed = self.k_norm(key_states)
                    value_states = self.v_norm(value_states).transpose(1, 2)

        if not rotary_done:
            if is_flex_sliding and uses_gh_tiled_wide(
                self,
                query_states.shape[0],
                query_states.shape[1],
                query_states.shape[2],
                key_normed.shape[2],
                self.head_dim,
                query_states.dtype,
                query_states.device,
                attention_mask,
                self.sliding_window,
                dropout,
                kwargs,
            ):
                query_states, key_states = fused_rotary_qk_bshd_to_gh_bhsd(query_states, key_normed, cos, sin)
            else:
                emit_bshd = is_flex_sliding and uses_bshd_sliding_flash(
                    self,
                    query_states.shape[0],
                    query_states.shape[1],
                    query_states.shape[2],
                    key_normed.shape[2],
                    self.head_dim,
                    query_states.dtype,
                    query_states.device,
                    attention_mask,
                    self.sliding_window,
                    dropout,
                    kwargs,
                )
                query_states, key_states = fused_rotary_qk_bshd_to_bhsd(
                    query_states, key_normed, cos, sin, contiguous_bshd=emit_bshd
                )

        if cache is not None:
            key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)

    if self.store_full_length_kv:
        shared_kv_states[self.layer_type] = key_states, value_states

    attn_output, attn_weights = attention_interface(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=dropout,
        scaling=self.scaling,
        sliding_window=self.sliding_window,
        **kwargs,
    )
    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    attn_output = _o_proj_with_replay(self, attn_output, active_recompute_scope())
    return attn_output, attn_weights


def _run_gemma4_mlp(
    mlp: nn.Module,
    x: torch.Tensor,
    *,
    fused_layer: bool,
    scope=None,
    scope_resolved: bool = False,
    can_replay: bool | None = None,
    mlp_norm_src: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Run ``Gemma4TextMLP`` with direct C-launched bit-exact GeGLU, ROI-ordered Pass-2 replay, and fused
    ``[gate_proj; up_proj]`` at >=4k rows."""
    if x.is_cuda and fused_layer and fused_glu_enabled() and "forward" not in vars(mlp):
        gate = getattr(mlp, "gate_proj", None)
        up = getattr(mlp, "up_proj", None)
        combine = getattr(mlp, _GLU_MUL_ATTR, None)
        if (
            type(gate) is nn.Linear
            and type(up) is nn.Linear
            and isinstance(combine, GluCombine)
            and combine.name == "gelu_tanh"
            and gate.bias is None
            and up.bias is None
            and x.dtype == gate.weight.dtype
            and gate.weight.dtype == up.weight.dtype
            and gate.weight.shape == up.weight.shape
            and not _has_module_hooks(mlp)
            and not _has_module_hooks(gate)
            and not _has_module_hooks(up)
        ):
            if not scope_resolved:
                scope = active_recompute_scope()
            if (
                uses_gemma4_fused_gate_up()
                and not (
                    torch.is_autocast_enabled(x.device.type) and x.dtype != torch.get_autocast_dtype(x.device.type)
                )
                and "forward" not in vars(gate)
                and "forward" not in vars(up)
                and type(gate.weight.data) is torch.Tensor
                and type(up.weight.data) is torch.Tensor
                and (
                    _can_alias_cat_dim0(gate.weight, up.weight)
                    or (x.numel() // x.shape[-1]) >= _FUSED_GATE_UP_MIN_ROWS
                    or (gate.weight.shape[0] % 8) == 0
                )
            ):
                unckpt_mlp = scope is None or (is_adaptive_probe_active() and scope.is_reentrant)
                if (
                    mlp_norm_src is not None
                    and torch.is_grad_enabled()
                    and unckpt_mlp
                    and not torch.compiler.is_compiling()
                    and not torch.is_anomaly_enabled()
                    and not (x.is_cuda and is_cuda_stream_capturing())
                ):
                    res_2d, norm_w, rstd_t = mlp_norm_src
                    gu_packed = _NormSourceStackedLinear.apply(x, res_2d, norm_w, rstd_t, gate.weight, up.weight)
                else:
                    gu_packed = _stacked_linear_with_replay(
                        mlp,
                        "gemma4_mlp_gu_replay",
                        x,
                        (gate.weight, up.weight),
                        scope=scope,
                        margin_bytes=_GEMMA4_TIER2_REPLAY_MARGIN_BYTES,
                    )
                skip_down = is_recompute_skip_target(mlp.down_proj)
                use_fused_geglu_down = skip_down or (
                    unckpt_mlp
                    and ((x.numel() // x.shape[-1]) >= _GEMMA4_RECOMPUTE_DROP_MIN_TOKENS or is_adaptive_probe_active())
                )
                if (
                    torch.is_grad_enabled()
                    and use_fused_geglu_down
                    and not torch.compiler.is_compiling()
                    and not torch.is_anomaly_enabled()
                    and is_plain_replay_linear(mlp.down_proj, x)
                    and mlp.down_proj.weight.shape[1] == gate.weight.shape[0]
                ):
                    return _FusedGeGLUDownProjFull.apply(gu_packed, mlp.down_proj.weight, skip_down)
                act = fused_geglu_packed(gu_packed)
                return _plain_linear_with_replay(
                    mlp,
                    "gemma4_mlp_down_replay",
                    mlp.down_proj,
                    act,
                    scope=scope,
                    margin_bytes=_GEMMA4_TIER3_REPLAY_MARGIN_BYTES,
                    can_replay=can_replay,
                )
            if _can_use_fused_projs(x, gate, up):
                can_dual_rep = (
                    can_replay
                    if can_replay is not None
                    else (
                        scope is not None
                        and scope.is_reentrant
                        and scope.grad_enabled
                        and uses_direct_flash_replay()
                        and not torch.compiler.is_compiling()
                        and not torch.is_inference_mode_enabled()
                        and not is_cuda_stream_capturing()
                    )
                )
                g_out = u_out = None
                if can_dual_rep and scope is not None:
                    slot = scope.slot(mlp, "gemma4_mlp_dual_replay")
                    if not scope.is_recompute:
                        g_out, u_out = _FusedMultiProjLinear.apply(x, gate.weight, up.weight)
                        if not torch.is_grad_enabled():
                            lease = reserve_recompute_replay_bytes(
                                x.device,
                                g_out.nbytes + u_out.nbytes,
                                reserve_margin_bytes=_GEMMA4_TIER2_REPLAY_MARGIN_BYTES,
                            )
                            if lease is not None:
                                slot["gu"] = (g_out.detach(), u_out.detach(), lease)
                    else:
                        entry = slot.pop("gu", None)
                        if entry is not None:
                            sg, su, lease = entry
                            lease.release()
                            if (
                                torch.is_grad_enabled()
                                and (x.requires_grad or gate.weight.requires_grad or up.weight.requires_grad)
                                and sg.shape == (*x.shape[:-1], gate.weight.shape[0])
                                and su.shape == (*x.shape[:-1], up.weight.shape[0])
                                and sg.dtype == x.dtype
                                and sg.device == x.device
                            ):
                                g_out, u_out = ReplayDualLinear.apply(x, gate.weight, up.weight, sg, su)
                if g_out is None or u_out is None:
                    g_out, u_out = _FusedMultiProjLinear.apply(x, gate.weight, up.weight)
                act = fused_geglu(g_out, u_out)
                return _plain_linear_with_replay(
                    mlp,
                    "gemma4_mlp_down_replay",
                    mlp.down_proj,
                    act,
                    scope=scope,
                    margin_bytes=_GEMMA4_TIER3_REPLAY_MARGIN_BYTES,
                    can_replay=can_replay,
                )
            act = fused_geglu(gate(x), up(x))
            return _plain_linear_with_replay(
                mlp,
                "gemma4_mlp_down_replay",
                mlp.down_proj,
                act,
                scope=scope,
                margin_bytes=_GEMMA4_TIER3_REPLAY_MARGIN_BYTES,
                can_replay=can_replay,
            )
    return mlp(x)


def _router_project_and_select(
    router,
    scaled_hidden: torch.Tensor,
    *,
    fused_layer: bool,
    scope=None,
    can_replay_runtime: bool | None = None,
    router_norm_src: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | float] | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]:
    """Exact upstream ``Gemma4TextRouter`` projection and top-k selection with zero-probs-save fused backward and
    Pass-1->Pass-2 zero-alloc ``router.proj`` replay under reentrant gradient checkpointing."""
    top_k = router.config.top_k_experts
    per_scale = router.per_expert_scale
    runtime_ok = (
        can_replay_runtime
        if can_replay_runtime is not None
        else (
            scope is not None
            and scope.is_reentrant
            and scope.grad_enabled
            and uses_direct_flash_replay()
            and not torch.compiler.is_compiling()
            and not torch.is_inference_mode_enabled()
            and not torch.is_anomaly_enabled()
        )
    )
    can_replay = (
        fused_layer and runtime_ok and scope is not None and is_plain_replay_linear(router.proj, scaled_hidden)
    )
    if can_replay:
        slot = scope.slot(router, "gemma4_router_replay")
        r_sig = (
            scaled_hidden.shape,
            scaled_hidden.dtype,
            scaled_hidden.device,
            router.proj.weight.shape,
            router.proj.weight.dtype,
            router.proj.weight._version,
            per_scale.shape,
            per_scale.dtype,
            per_scale._version,
            top_k,
        )
        if not scope.is_recompute and not torch.is_grad_enabled():
            prev = slot.pop("router", None)
            if prev is not None and prev[-1] is not None:
                prev[-1].release()
            expert_scores = F.linear(scaled_hidden, router.proj.weight)
            if supports_fused_router_post_proj(expert_scores, per_scale, top_k):
                raw_w, top_k_index, top_k_weights = fused_router_post_proj_with_raw(expert_scores, per_scale, top_k)
                stash_bytes = raw_w.nbytes + top_k_index.nbytes + top_k_weights.nbytes
                lease = reserve_recompute_replay_bytes(scaled_hidden.device, stash_bytes, reserve_margin_bytes=0)
                if lease is not None:
                    slot["router"] = (raw_w.detach(), top_k_index.detach(), top_k_weights.detach(), r_sig, lease)
                return None, top_k_weights, top_k_index
            router_probabilities = F.softmax(expert_scores, dim=-1, dtype=torch.float32)
            top_k_weights, top_k_index = torch.topk(router_probabilities, k=top_k, dim=-1)
            top_k_weights = fused_router_renorm_scale(top_k_weights, top_k_index, per_scale)
            return router_probabilities, top_k_weights, top_k_index
        if scope.is_recompute and torch.is_grad_enabled():
            entry = slot.pop("router", None)
            if entry is not None:
                saved_raw_w, saved_idx, saved_out_w, saved_sig, lease = entry
                if lease is not None:
                    lease.release()
                if saved_sig == r_sig and (
                    scaled_hidden.requires_grad or router.proj.weight.requires_grad or per_scale.requires_grad
                ):
                    scores_stub = SkipFwdLinearZeroAlloc.apply(scaled_hidden, router.proj.weight)
                    if supports_fused_router_post_proj(scores_stub, per_scale, top_k):
                        top_k_weights, top_k_index = replay_fused_router_post_proj(
                            scores_stub, per_scale, saved_raw_w, saved_idx, saved_out_w
                        )
                        return None, top_k_weights, top_k_index
    if router_norm_src is not None and torch.is_grad_enabled() and is_plain_replay_linear(router.proj, scaled_hidden):
        res_2d, rstd_1d, r_scale, r_root = router_norm_src
        expert_scores = _RouterNormSourceLinear.apply(
            scaled_hidden, router.proj.weight, res_2d, rstd_1d, r_scale, r_root
        )
    else:
        expert_scores = router.proj(scaled_hidden)
    if fused_layer and supports_fused_router_post_proj(expert_scores, per_scale, top_k):
        top_k_weights, top_k_index = fused_router_post_proj(expert_scores, per_scale, top_k)
        return None, top_k_weights, top_k_index
    router_probabilities = F.softmax(expert_scores, dim=-1, dtype=torch.float32)
    top_k_weights, top_k_index = torch.topk(router_probabilities, k=top_k, dim=-1)
    if fused_layer:
        top_k_weights = fused_router_renorm_scale(top_k_weights, top_k_index, per_scale)
    else:
        top_k_weights = top_k_weights / top_k_weights.sum(dim=-1, keepdim=True)
        top_k_weights = top_k_weights * per_scale[top_k_index]
    return router_probabilities, top_k_weights, top_k_index


def _run_post_ffn_norm_res_scale_with_replay(
    layer,
    mlp_out: torch.Tensor,
    moe_out: torch.Tensor,
    residual: torch.Tensor,
    post_ffn_eps: tuple[float, float, float],
    *,
    scope,
    skip_terminal: bool,
    can_replay_runtime: bool | None = None,
) -> torch.Tensor:
    w1 = layer.post_feedforward_layernorm_1.weight
    w2 = layer.post_feedforward_layernorm_2.weight
    w3 = layer.post_feedforward_layernorm.weight
    scale = layer.layer_scalar
    eps1, eps2, eps3 = post_ffn_eps
    can_replay = (
        can_replay_runtime
        if can_replay_runtime is not None
        else (
            scope is not None
            and scope.is_reentrant
            and scope.grad_enabled
            and uses_direct_flash_replay()
            and not torch.compiler.is_compiling()
            and not torch.is_inference_mode_enabled()
            and not torch.is_anomaly_enabled()
            and not (residual.is_cuda and is_cuda_stream_capturing())
        )
    )
    if can_replay and scope is not None:
        slot = scope.slot(layer, "gemma4_post_ffn_rstd")
        p_sig = (
            mlp_out.shape,
            mlp_out.dtype,
            mlp_out.device,
            w1.shape,
            w1.dtype,
            w1._version,
            w2.shape,
            w2.dtype,
            w2._version,
            w3.shape,
            w3.dtype,
            w3._version,
            eps1,
            eps2,
            eps3,
        )
        if not scope.is_recompute and not torch.is_grad_enabled():
            prev = slot.pop("rstd", None)
            if prev is not None and prev[-1] is not None:
                prev[-1].release()
            out, rstd_all = fused_post_ffn_norm_res_scale_with_rstd(
                mlp_out, moe_out, residual, w1, w2, w3, scale, eps1, eps2, eps3
            )
            lease = reserve_recompute_replay_bytes(residual.device, rstd_all.nbytes, reserve_margin_bytes=0)
            if lease is not None:
                slot["rstd"] = (rstd_all.detach(), p_sig, lease)
            return out
        if scope.is_recompute and torch.is_grad_enabled():
            entry = slot.pop("rstd", None)
            if entry is not None:
                saved_rstd, saved_sig, lease = entry
                if lease is not None:
                    lease.release()
                if (
                    skip_terminal
                    and saved_sig == p_sig
                    and saved_rstd.device == residual.device
                    and saved_rstd.dtype == torch.float32
                    and (
                        mlp_out.requires_grad
                        or moe_out.requires_grad
                        or residual.requires_grad
                        or w1.requires_grad
                        or w2.requires_grad
                        or w3.requires_grad
                    )
                ):
                    return replay_fused_post_ffn_norm_res_scale(
                        mlp_out, moe_out, residual, w1, w2, w3, scale, saved_rstd
                    )
    return fused_post_ffn_norm_res_scale(
        mlp_out, moe_out, residual, w1, w2, w3, scale, eps1, eps2, eps3, skip_terminal=skip_terminal
    )


def _can_fuse_triple_rmsnorm(layer, residual: torch.Tensor, *, fused_layer: bool, min_rows: int | None = None) -> bool:
    if not fused_layer or not layer.enable_moe_block or not supports_triple_rmsnorm_input(residual, min_rows=min_rows):
        return False
    ln1, router, ln2 = layer.pre_feedforward_layernorm, layer.router, layer.pre_feedforward_layernorm_2
    if (
        _has_module_hooks(ln1)
        or _has_module_hooks(router)
        or _has_module_hooks(ln2)
        or "forward" in vars(ln1)
        or "forward" in vars(router)
        or "forward" in vars(ln2)
        or type(router).forward is not modeling_gemma4.Gemma4TextRouter.forward
        or not getattr(ln1, "with_scale", True)
        or not getattr(ln2, "with_scale", True)
    ):
        return False
    eps1 = getattr(ln1, "eps", getattr(ln1, "variance_epsilon", None))
    eps2 = getattr(ln2, "eps", getattr(ln2, "variance_epsilon", None))
    if eps1 is None or eps1 != router.eps or eps1 != eps2:
        return False
    return supports_triple_rmsnorm(
        residual,
        getattr(ln1, "weight", None),
        getattr(ln2, "weight", None),
        getattr(router, "scale", None),
        getattr(router, "scalar_root_size", None),
        min_rows=min_rows,
    )


def _run_gemma4_experts(
    layer: nn.Module,
    moe_in: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    *,
    scope=None,
    scope_resolved: bool = False,
    can_replay_runtime: bool | None = None,
) -> torch.Tensor:
    """Run ``layer.experts``, wrapping Pass-1/Pass-2 ``grouped_mm_output_replay`` under reentrant EP>1 GC."""
    if not scope_resolved:
        scope = active_recompute_scope() if getattr(layer, "gradient_checkpointing", False) else None
    experts = layer.experts
    runtime_ok = (
        can_replay_runtime
        if can_replay_runtime is not None
        else (
            scope is not None
            and scope.is_reentrant
            and scope.grad_enabled
            and uses_direct_flash_replay()
            and not torch.compiler.is_compiling()
            and not torch.is_inference_mode_enabled()
            and not (moe_in.is_cuda and is_cuda_stream_capturing())
        )
    )
    if (
        runtime_ok
        and scope is not None
        and getattr(experts, "ep_size", 1) > 1
        and getattr(experts, "_use_grouped_mm", False)
        and getattr(getattr(experts, "expert_lora_dropout", None), "p", 0.0) == 0.0
    ):
        with grouped_mm_output_replay(
            scope.slot(layer, "gmm_replay"),
            is_recompute=scope.is_recompute,
            call_reserve_fn=_reserve_gemma4_gmm_replay_call,
        ):
            return experts(moe_in, top_k_index, top_k_weights)
    return experts(moe_in, top_k_index, top_k_weights)


def _rmsnorm_eps(mod: nn.Module) -> float | None:
    if (
        _has_module_hooks(mod)
        or "forward" in vars(mod)
        or not getattr(mod, "with_scale", True)
        or getattr(mod, "offset", 0.0) != 0.0
    ):
        return None
    eps = getattr(mod, "eps", getattr(mod, "variance_epsilon", None))
    return float(eps) if eps is not None else None


def _resolve_post_ffn_fusion_eps(
    layer: nn.Module, residual: torch.Tensor, *, fused_layer: bool, min_rows: int | None = None
) -> tuple[float, float, float] | None:
    if not fused_layer or not layer.enable_moe_block or layer.hidden_size_per_layer_input:
        return None
    eps1 = _rmsnorm_eps(layer.post_feedforward_layernorm_1)
    eps2 = _rmsnorm_eps(layer.post_feedforward_layernorm_2)
    eps3 = _rmsnorm_eps(layer.post_feedforward_layernorm)
    if eps1 is None or eps2 is None or eps3 is None:
        return None
    if not supports_fused_post_ffn_norm_res_scale(
        residual,
        residual,
        residual,
        getattr(layer.post_feedforward_layernorm_1, "weight", None),
        getattr(layer.post_feedforward_layernorm_2, "weight", None),
        getattr(layer.post_feedforward_layernorm, "weight", None),
        getattr(layer, "layer_scalar", None),
        min_rows=min_rows,
    ):
        return None
    return eps1, eps2, eps3


def _stash_triple_replay_slot(
    layer,
    scope,
    residual: torch.Tensor,
    mlp_in: torch.Tensor,
    moe_in: torch.Tensor,
    router_scaled: torch.Tensor,
    rstd_triple: torch.Tensor,
    triple_sig: tuple,
) -> None:
    """Reserve and stash Pass-1 triple-RMSNorm rstd (and optional Tier-2 outputs) for Pass-2 replay."""
    t_slot = scope.slot(layer, "gemma4_triple_replay")
    prev_t = t_slot.pop("triple", None)
    if prev_t is not None:
        for lg in prev_t[-1]:
            if lg is not None:
                lg.release()
    lease_rstd = reserve_recompute_replay_bytes(residual.device, rstd_triple.nbytes, reserve_margin_bytes=0)
    if lease_rstd is None:
        return
    leases = [lease_rstd]
    stashed_y1 = stashed_y2 = stashed_y3 = None
    mlp_gate = getattr(layer.mlp, "gate_proj", None)
    mlp_up = getattr(layer.mlp, "up_proj", None)
    w_mlp_trainable = (
        type(mlp_gate) is not nn.Linear
        or type(mlp_up) is not nn.Linear
        or mlp_gate.weight.requires_grad
        or mlp_up.weight.requires_grad
    )
    w_router_trainable = (
        getattr(layer.router.proj, "weight", None) is not None and layer.router.proj.weight.requires_grad
    )
    is_ep_gt1 = hasattr(layer.experts, "dispatcher") and not getattr(layer.experts.dispatcher, "_noop", True)
    want_t2_y1 = w_mlp_trainable
    want_t2_y2 = not is_ep_gt1
    want_t2_y3 = w_router_trainable
    t2_bytes = (
        (mlp_in.nbytes if want_t2_y1 else 0)
        + (moe_in.nbytes if want_t2_y2 else 0)
        + (router_scaled.nbytes if want_t2_y3 else 0)
    )
    if t2_bytes > 0:
        lease_t2 = reserve_recompute_replay_bytes(
            residual.device, t2_bytes, reserve_margin_bytes=_GEMMA4_MOE_DOWN_REPLAY_MARGIN_BYTES
        )
        if lease_t2 is not None:
            leases.append(lease_t2)
            if want_t2_y1:
                stashed_y1 = mlp_in.detach()
            if want_t2_y2:
                stashed_y2 = moe_in.detach()
            if want_t2_y3:
                stashed_y3 = router_scaled.detach()
    t_slot["triple"] = (
        rstd_triple.detach(),
        stashed_y1,
        stashed_y2,
        stashed_y3,
        triple_sig,
        tuple(leases),
    )


def _try_fuse_gemma4_input_norm_qkv(
    layer,
    hidden_states: torch.Tensor,
    in_w: torch.Tensor,
    in_eps: float,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None,
    cache,
    use_cache: bool,
) -> tuple[torch.Tensor, tuple] | None:
    """Fuse ``input_layernorm`` into QKV projection on uncheckpointed Gemma 4 layers, dropping ``norm_out``."""
    if (
        cache is not None
        or use_cache
        or position_embeddings is None
        or hidden_states.ndim != 3
        or (
            hidden_states.shape[0] * hidden_states.shape[1] < _GEMMA4_RECOMPUTE_DROP_MIN_TOKENS
            and not is_adaptive_probe_active()
        )
        or torch.compiler.is_compiling()
        or torch.is_inference_mode_enabled()
        or torch.is_anomaly_enabled()
        or (hidden_states.is_cuda and is_cuda_stream_capturing())
        or _has_global_hooks()
    ):
        return None
    attn = layer.self_attn
    if (
        type(attn) is not modeling_gemma4.Gemma4TextAttention
        or not getattr(type(attn).forward, _PATCHED_ATTR, False)
        or "forward" in vars(attn)
        or _has_module_hooks(attn)
    ):
        return None
    hidden_dim = hidden_states.shape[-1]
    if attn.is_kv_shared_layer:
        projs = (attn.q_proj,)
    elif attn.v_proj is not None:
        projs = (attn.q_proj, attn.k_proj, attn.v_proj)
    else:
        projs = (attn.q_proj, attn.k_proj)
    if not _can_use_fused_projs(hidden_states, *projs):
        return None
    for p in projs:
        w = p.weight
        if hasattr(w, "_local_tensor") or w.shape[1] != hidden_dim or w.device != hidden_states.device:
            return None
    if not (hidden_states.requires_grad or in_w.requires_grad or any(p.weight.requires_grad for p in projs)):
        return None
    cos, sin = position_embeddings
    if attn.is_kv_shared_layer:
        res, q_raw = fused_rms_norm_stacked_linear(
            hidden_states, in_w, in_eps, (attn.q_proj.weight,), casting_mode="gemma"
        )
        return res, (attn, "q_only", q_raw)
    if attn.v_proj is not None:
        w_q, w_k, w_v = attn.q_proj.weight, attn.k_proj.weight, attn.v_proj.weight
        q_out, k_out, v_out = w_q.shape[0], w_k.shape[0], w_v.shape[0]
        qkv_ws = (w_q, w_k, w_v)
        qkv_order = _find_contiguous_weight_order(*qkv_ws)
        qk_order = _find_contiguous_weight_order(w_q, w_k)
        kv_order = _find_contiguous_weight_order(w_k, w_v) if (qkv_order is None and qk_order is None) else None
        can_qkv_nr = (
            k_out == v_out
            and q_out % attn.head_dim == 0
            and k_out % attn.head_dim == 0
            and _can_use_fused_qkv_norm_rotary(attn, hidden_states, cos, sin) is not None
        )
        if can_qkv_nr and qk_order is not None:
            # Separate v_raw from packed [Q;K] so _FusedQKVNormRotaryQKAndV drops v_raw immediately via v_out
            # (-32/-64/-128 MiB/L across all 25 sliding layers) while keeping zero-copy [Q;K] weight aliasing.
            k_first = qk_order == (1, 0)
            w_qk0, w_qk1 = (w_k, w_q) if k_first else (w_q, w_k)
            res, v_raw, qk_packed = fused_rms_norm_q_and_stacked_kv_linear(
                hidden_states, in_w, in_eps, w_v, w_qk0, w_qk1, casting_mode="gemma"
            )
            return res, (attn, "qk_and_v_packed", qk_packed, v_raw, k_first)
        if can_qkv_nr and qkv_order is not None:
            ordered_ws = tuple(qkv_ws[idx_p] for idx_p in qkv_order)
            res, qkv_packed = fused_rms_norm_stacked_linear(
                hidden_states, in_w, in_eps, ordered_ws, casting_mode="gemma"
            )
            return res, (attn, "qkv_packed", qkv_packed, qkv_order)
        if can_qkv_nr and kv_order is not None:
            v_first = kv_order == (1, 0)
            w_kv0, w_kv1 = (w_v, w_k) if v_first else (w_k, w_v)
            res, q_raw, kv_packed = fused_rms_norm_q_and_stacked_kv_linear(
                hidden_states, in_w, in_eps, w_q, w_kv0, w_kv1, casting_mode="gemma"
            )
            return res, (attn, "q_and_kv_packed", q_raw, kv_packed, v_first)
        if not can_qkv_nr and kv_order == (0, 1):
            k_weight = getattr(attn.k_norm, "weight", None)
            k_eps = getattr(attn.k_norm, "eps", getattr(attn.k_norm, "variance_epsilon", None))
            v_eps = getattr(attn.v_norm, "eps", getattr(attn.v_norm, "variance_epsilon", None))
            if (
                k_out == v_out
                and k_out % attn.head_dim == 0
                and 1 <= attn.head_dim <= _KV_PACKED_MAX_HEAD_DIM
                and (attn.head_dim & (attn.head_dim - 1)) == 0
                and k_weight is not None
                and k_weight.dtype == hidden_states.dtype
                and type(k_weight.data) is torch.Tensor
                and not _has_module_hooks(attn.k_norm)
                and not _has_module_hooks(attn.v_norm)
                and "forward" not in vars(attn.k_norm)
                and "forward" not in vars(attn.v_norm)
                and getattr(attn.k_norm, "with_scale", True)
                and not getattr(attn.v_norm, "with_scale", True)
                and getattr(attn.v_norm, "weight", None) is None
                and k_eps is not None
                and k_eps == v_eps
            ):
                res, q_raw, kv_packed = fused_rms_norm_q_and_stacked_kv_linear(
                    hidden_states, in_w, in_eps, w_q, w_k, w_v, casting_mode="gemma"
                )
                return res, (attn, "q_and_kv_packed_fallback", q_raw, kv_packed)
        res, outs = fused_rms_norm_multi_proj_linear(hidden_states, in_w, in_eps, qkv_ws, casting_mode="gemma")
        return res, (attn, "multi", outs)
    w_q, w_k = attn.q_proj.weight, attn.k_proj.weight
    q_out, k_out = w_q.shape[0], w_k.shape[0]
    qk_order = _find_contiguous_weight_order(w_q, w_k)
    can_qk_nr = (
        q_out % attn.head_dim == 0
        and k_out % attn.head_dim == 0
        and _can_use_fused_qkv_norm_rotary(attn, hidden_states, cos, sin) is not None
    )
    if can_qk_nr and qk_order is not None:
        ordered_ws = (w_q, w_k) if qk_order == (0, 1) else (w_k, w_q)
        res, qk_packed = fused_rms_norm_stacked_linear(hidden_states, in_w, in_eps, ordered_ws, casting_mode="gemma")
        return res, (attn, "qk_packed", qk_packed, qk_order)
    res, outs = fused_rms_norm_multi_proj_linear(hidden_states, in_w, in_eps, (w_q, w_k), casting_mode="gemma")
    return res, (attn, "multi", outs)


def _gemma4_decoder_layer_forward_impl(
    self,
    hidden_states: torch.Tensor,
    per_layer_input: torch.Tensor | None = None,
    shared_kv_states=None,
    position_embeddings: torch.Tensor | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    cache=None,
    **kwargs,
) -> torch.Tensor:
    """Upstream ``Gemma4TextDecoderLayer.forward`` with 0-ULP triple-RMSNorm, FSDP2-safe fused ``gate_up`` MLP,
    fused post-attention/post-FFN norm-residual tails, and vectorized residual-add-scale."""
    if self.training and getattr(self, "gradient_checkpointing", False):
        install_rng_free_ckpt(self)
    layer_in = hidden_states
    fused_layer = uses_gemma4_fused_layer()
    scope = active_recompute_scope() if getattr(self, "gradient_checkpointing", False) else None
    in_norm = self.input_layernorm
    in_eps = _rmsnorm_eps(in_norm) if fused_layer else None
    in_w = getattr(in_norm, "weight", None)
    n_tok_in = (
        hidden_states.numel() // hidden_states.shape[-1]
        if hidden_states.ndim >= 2 and hidden_states.shape[-1] > 0
        else 0
    )
    can_replay_runtime = (
        scope is not None
        and scope.is_reentrant
        and scope.grad_enabled
        and uses_direct_flash_replay()
        and not torch.compiler.is_compiling()
        and not torch.is_inference_mode_enabled()
        and not torch.is_anomaly_enabled()
        and not (hidden_states.is_cuda and is_cuda_stream_capturing())
    )
    layer_chaining_safe = has_only_chaining_safe_hooks(self) if can_replay_runtime else False
    can_replay_in_norm = (
        fused_layer
        and can_replay_runtime
        and in_eps is not None
        and in_w is not None
        and in_w.shape == (hidden_states.shape[-1],)
        and hidden_states.dtype == in_w.dtype
        and supports_fused_rms_norm(hidden_states, in_w)
        and cache is None
        and not kwargs.get("use_cache")
        and layer_chaining_safe
    )
    in_slot = scope.slot(self, "gemma4_input_ln_replay") if (can_replay_in_norm and scope is not None) else None
    replayed_in = False
    if in_slot is not None and scope is not None and scope.is_recompute and torch.is_grad_enabled():
        in_entry = in_slot.pop("in_rstd", None)
        if in_entry is not None:
            saved_in_rstd, in_lease = in_entry
            if in_lease is not None:
                in_lease.release()
            if (
                saved_in_rstd.shape == (n_tok_in,)
                and saved_in_rstd.dtype == torch.float32
                and saved_in_rstd.device == hidden_states.device
                and (hidden_states.requires_grad or in_w.requires_grad)
            ):
                hidden_states, residual = replay_fused_rms_norm_with_residual(
                    hidden_states, in_w, saved_in_rstd, casting_mode="gemma"
                )
                replayed_in = True
    precomp_qkv: tuple | None = None
    if not replayed_in:
        can_basic_in_norm = (
            fused_layer
            and in_eps is not None
            and in_w is not None
            and in_w.shape == (hidden_states.shape[-1],)
            and hidden_states.dtype == in_w.dtype
            and supports_fused_rms_norm(hidden_states, in_w)
            and not _has_module_hooks(in_norm)
            and not (torch.is_autocast_enabled("cuda") and hidden_states.dtype != torch.get_autocast_dtype("cuda"))
        )
        unckpt_for_bwd = torch.is_grad_enabled() and (scope is None or is_adaptive_probe_active())
        if in_slot is not None and scope is not None and not scope.is_recompute and not torch.is_grad_enabled():
            prev_in = in_slot.pop("in_rstd", None)
            if prev_in is not None and prev_in[-1] is not None:
                prev_in[-1].release()
            residual = hidden_states
            hidden_states, in_rstd = fused_rms_norm_with_rstd(hidden_states, in_w, in_eps, casting_mode="gemma")
            in_lease = reserve_recompute_replay_bytes(hidden_states.device, in_rstd.nbytes, reserve_margin_bytes=0)
            if in_lease is not None:
                in_slot["in_rstd"] = (in_rstd.detach(), in_lease)
        elif can_basic_in_norm and unckpt_for_bwd and in_slot is None and not is_subblock_checkpointed(self, "attn"):
            fused_qkv_res = _try_fuse_gemma4_input_norm_qkv(
                self, hidden_states, in_w, in_eps, position_embeddings, cache, bool(kwargs.get("use_cache"))
            )
            if fused_qkv_res is not None:
                residual, precomp_qkv = fused_qkv_res
                hidden_states = residual
            else:
                hidden_states, residual = fused_rms_norm_with_residual(
                    hidden_states, in_w, in_eps, casting_mode="gemma"
                )
        elif can_basic_in_norm:
            hidden_states, residual = fused_rms_norm_with_residual(hidden_states, in_w, in_eps, casting_mode="gemma")
        else:
            residual = hidden_states
            hidden_states = in_norm(hidden_states)

    post_attn_norm = self.post_attention_layernorm
    post_attn_eps = _rmsnorm_eps(post_attn_norm) if fused_layer else None
    post_attn_w = getattr(post_attn_norm, "weight", None)
    can_replay_post_attn = (
        fused_layer
        and can_replay_runtime
        and post_attn_eps is not None
        and post_attn_w is not None
        and residual.is_cuda
        and residual.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and post_attn_w.device == residual.device
        and post_attn_w.dtype == residual.dtype
        and _is_plain_tensor(post_attn_w)
        and post_attn_w.shape == (residual.shape[-1],)
        and 0 < residual.shape[-1] <= 8192
        and cache is None
        and not kwargs.get("use_cache")
        and layer_chaining_safe
        and not _has_module_hooks(self.self_attn)
        and not (torch.is_autocast_enabled("cuda") and residual.dtype != torch.get_autocast_dtype("cuda"))
    )
    post_pass1 = can_replay_post_attn and not scope.is_recompute and not torch.is_grad_enabled()
    post_entry = None
    post_pass2 = False
    if can_replay_post_attn and scope.is_recompute and torch.is_grad_enabled():
        post_slot = scope.slot(self, "gemma4_post_attn_replay")
        cand = post_slot.pop("post_attn", None)
        if cand is not None:
            saved_o, saved_r_mid, saved_rstd_post, saved_post_sig, post_lease = cand
            post_lease.release()
            live_post_sig = (
                residual.shape,
                residual.dtype,
                residual.device,
                post_attn_w.shape,
                post_attn_w.dtype,
                post_attn_w._version,
                post_attn_eps,
            )
            o_proj_mod = getattr(self.self_attn, "o_proj", None)
            if type(o_proj_mod) is nn.Linear and o_proj_mod.bias is None:
                o_proj_trainable = o_proj_mod.weight.requires_grad
            else:
                o_proj_trainable = o_proj_mod is not None and any(p.requires_grad for p in o_proj_mod.parameters())
            if (
                saved_post_sig == live_post_sig
                and saved_o.shape == residual.shape
                and saved_o.dtype == residual.dtype
                and saved_o.device == residual.device
                and saved_r_mid.shape == residual.shape
                and saved_r_mid.dtype == residual.dtype
                and saved_r_mid.device == residual.device
                and (residual.requires_grad or post_attn_w.requires_grad or o_proj_trainable)
            ):
                post_entry = (saved_o, saved_r_mid, saved_rstd_post)
                post_pass2 = True

    prev_post_ctx = getattr(_post_attn_tls, "ctx", None)
    prev_precomp_qkv = getattr(_post_attn_tls, "precomp_qkv", None)
    if can_replay_post_attn:
        _post_attn_tls.ctx = (self.self_attn, True, post_pass1, post_pass2, can_replay_runtime)
    if precomp_qkv is not None:
        _post_attn_tls.precomp_qkv = precomp_qkv
    try:
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            shared_kv_states=shared_kv_states,
            position_ids=position_ids,
            cache=cache,
            **kwargs,
        )
    finally:
        if can_replay_post_attn:
            _post_attn_tls.ctx = prev_post_ctx
        if precomp_qkv is not None:
            _post_attn_tls.precomp_qkv = prev_precomp_qkv

    triple_min_rows = TRIPLE_NORM_REPLAY_MIN_ROWS if can_replay_runtime else None
    fused_pass1_triple = (
        post_pass1
        and hidden_states.dtype == post_attn_w.dtype
        and hidden_states.shape == residual.shape
        and _can_fuse_triple_rmsnorm(self, residual, fused_layer=fused_layer, min_rows=triple_min_rows)
    )
    fused_mlp_in = fused_moe_in = fused_router_scaled = None
    triple_rstd_live: torch.Tensor | None = None
    unckpt_post_attn = torch.is_grad_enabled() and (
        scope is None or (is_adaptive_probe_active() and scope.is_reentrant)
    )
    if fused_pass1_triple:
        w_pre1 = self.pre_feedforward_layernorm.weight
        w_pre2 = self.pre_feedforward_layernorm_2.weight
        r_scale = self.router.scale
        r_root = self.router.scalar_root_size
        r_eps = self.router.eps
        r_mid, fused_mlp_in, fused_moe_in, fused_router_scaled, rstd_post, rstd_triple = (
            fused_post_attn_triple_rmsnorm_with_rstd(
                hidden_states,
                residual,
                post_attn_w,
                post_attn_eps,
                w_pre1,
                w_pre2,
                r_eps,
                router_scale=r_scale,
                router_root_size=r_root,
            )
        )
        post_slot = scope.slot(self, "gemma4_post_attn_replay")
        prev_p = post_slot.pop("post_attn", None)
        if prev_p is not None and prev_p[-1] is not None:
            prev_p[-1].release()
        post_bytes = hidden_states.nbytes + r_mid.nbytes + rstd_post.nbytes
        post_lease = reserve_recompute_replay_bytes(residual.device, post_bytes, reserve_margin_bytes=0)
        if post_lease is not None:
            post_sig = (
                residual.shape,
                residual.dtype,
                residual.device,
                post_attn_w.shape,
                post_attn_w.dtype,
                post_attn_w._version,
                post_attn_eps,
            )
            post_slot["post_attn"] = (
                hidden_states.detach(),
                r_mid.detach(),
                rstd_post.detach(),
                post_sig,
                post_lease,
            )
        else:
            o_slot = _peek_scope_slot(scope, self.self_attn, "gemma4_o_proj_replay", last=True)
            if o_slot is not None:
                stale_o = o_slot.pop("lora", None)
                if stale_o is not None and stale_o[-1] is not None:
                    stale_o[-1].release()
        triple_sig = (
            r_mid.shape,
            r_mid.dtype,
            r_mid.device,
            w_pre1._version,
            w_pre2._version,
            r_scale._version,
            r_eps,
        )
        _stash_triple_replay_slot(
            self, scope, r_mid, fused_mlp_in, fused_moe_in, fused_router_scaled, rstd_triple, triple_sig
        )
        hidden_states = r_mid
    elif post_pass1 and hidden_states.dtype == post_attn_w.dtype and hidden_states.shape == residual.shape:
        r_mid, rstd_post = post_attn_norm_res_add_with_rstd(hidden_states, residual, post_attn_w, post_attn_eps)
        post_slot = scope.slot(self, "gemma4_post_attn_replay")
        prev_p = post_slot.pop("post_attn", None)
        if prev_p is not None and prev_p[-1] is not None:
            prev_p[-1].release()
        post_bytes = hidden_states.nbytes + r_mid.nbytes + rstd_post.nbytes
        post_lease = reserve_recompute_replay_bytes(residual.device, post_bytes, reserve_margin_bytes=0)
        if post_lease is not None:
            post_sig = (
                residual.shape,
                residual.dtype,
                residual.device,
                post_attn_w.shape,
                post_attn_w.dtype,
                post_attn_w._version,
                post_attn_eps,
            )
            post_slot["post_attn"] = (
                hidden_states.detach(),
                r_mid.detach(),
                rstd_post.detach(),
                post_sig,
                post_lease,
            )
        else:
            o_slot = _peek_scope_slot(scope, self.self_attn, "gemma4_o_proj_replay", last=True)
            if o_slot is not None:
                stale_o = o_slot.pop("lora", None)
                if stale_o is not None and stale_o[-1] is not None:
                    stale_o[-1].release()
        hidden_states = r_mid
    elif post_pass2 and post_entry is not None:
        saved_o, saved_r_mid, saved_rstd_post = post_entry
        hidden_states = replay_post_attn_norm_res_add(
            hidden_states, residual, post_attn_w, saved_o, saved_r_mid, saved_rstd_post
        )
    else:
        if post_pass1:
            o_slot = _peek_scope_slot(scope, self.self_attn, "gemma4_o_proj_replay", last=True)
            if o_slot is not None:
                stale_o = o_slot.pop("lora", None)
                if stale_o is not None and stale_o[-1] is not None:
                    stale_o[-1].release()
        can_fused_direct_triple = (
            not post_pass1
            and not (
                can_replay_runtime
                and scope.is_recompute
                and (_peek_scope_slot(scope, self, "gemma4_triple_replay") or {}).get("triple") is not None
            )
            and fused_layer
            and post_attn_eps is not None
            and post_attn_w is not None
            and residual.is_cuda
            and hidden_states.is_cuda
            and residual.dtype in (torch.bfloat16, torch.float16, torch.float32)
            and hidden_states.dtype == residual.dtype
            and post_attn_w.device == residual.device
            and post_attn_w.dtype == residual.dtype
            and _is_plain_tensor(post_attn_w)
            and post_attn_w.shape == (residual.shape[-1],)
            and hidden_states.shape == residual.shape
            and 0 < residual.shape[-1] <= 8192
            and not (torch.is_autocast_enabled("cuda") and residual.dtype != torch.get_autocast_dtype("cuda"))
            and not _has_module_hooks(post_attn_norm)
            and _can_fuse_triple_rmsnorm(self, residual, fused_layer=fused_layer, min_rows=triple_min_rows)
        )
        if can_fused_direct_triple:
            triple_rstd_box: dict[str, torch.Tensor] | None = {} if unckpt_post_attn else None
            hidden_states, fused_mlp_in, fused_moe_in, fused_router_scaled = fused_post_attn_triple_rmsnorm(
                hidden_states,
                residual,
                post_attn_w,
                post_attn_eps,
                self.pre_feedforward_layernorm.weight,
                self.pre_feedforward_layernorm_2.weight,
                self.router.eps,
                router_scale=self.router.scale,
                router_root_size=self.router.scalar_root_size,
                rstd_slot=triple_rstd_box,
            )
            if triple_rstd_box is not None:
                triple_rstd_live = triple_rstd_box.get("rstd")
        else:
            hidden_states = self.post_attention_layernorm(hidden_states)
            hidden_states = residual + hidden_states

    residual = hidden_states
    if scope is None:
        skip_terminal = False
    else:
        skip_terminal = (
            scope.is_recompute
            and scope.is_reentrant
            and self.training
            and torch.is_grad_enabled()
            and getattr(getattr(self, "_gradient_checkpointing_func", None), "_ep_scoped", False)
            and cache is None
            and not kwargs.get("use_cache")
            and not kwargs.get("output_hidden_states")
            and not kwargs.get("output_attentions")
            and not kwargs.get("output_router_logits")
            and not getattr(getattr(self, "config", None), "output_hidden_states", False)
            and not getattr(getattr(self, "config", None), "output_attentions", False)
            and not getattr(getattr(self, "config", None), "output_router_logits", False)
            and not torch.compiler.is_compiling()
            and not torch.is_anomaly_enabled()
            and (layer_chaining_safe if can_replay_runtime else has_only_chaining_safe_hooks(self))
        )
    can_triple_replay = can_replay_runtime
    post_ffn_min_rows = POST_FFN_REPLAY_MIN_ROWS if can_triple_replay else None
    post_ffn_eps = _resolve_post_ffn_fusion_eps(self, residual, fused_layer=fused_layer, min_rows=post_ffn_min_rows)
    if fused_mlp_in is not None or _can_fuse_triple_rmsnorm(
        self, residual, fused_layer=fused_layer, min_rows=triple_min_rows
    ):
        if fused_mlp_in is not None:
            assert fused_moe_in is not None and fused_router_scaled is not None
            mlp_in, moe_in, router_scaled = fused_mlp_in, fused_moe_in, fused_router_scaled
        else:
            w_pre1 = self.pre_feedforward_layernorm.weight
            w_pre2 = self.pre_feedforward_layernorm_2.weight
            r_scale = self.router.scale
            r_root = self.router.scalar_root_size
            r_eps = self.router.eps
            triple_sig = (
                residual.shape,
                residual.dtype,
                residual.device,
                w_pre1._version,
                w_pre2._version,
                r_scale._version,
                r_eps,
            )
            if can_triple_replay and not scope.is_recompute and not torch.is_grad_enabled():
                mlp_in, moe_in, router_scaled, rstd_triple = triple_rmsnorm_with_rstd(
                    residual,
                    w_pre1,
                    w_pre2,
                    r_eps,
                    router_scale=r_scale,
                    router_root_size=r_root,
                )
                _stash_triple_replay_slot(
                    self, scope, residual, mlp_in, moe_in, router_scaled, rstd_triple, triple_sig
                )
            elif can_triple_replay and scope.is_recompute and torch.is_grad_enabled():
                t_slot = scope.slot(self, "gemma4_triple_replay")
                t_entry = t_slot.pop("triple", None)
                replayed_triple = False
                if t_entry is not None:
                    saved_rstd_t, sy1, sy2, sy3, saved_t_sig, t_leases = t_entry
                    for lg in t_leases:
                        if lg is not None:
                            lg.release()
                    if (
                        saved_t_sig == triple_sig
                        and saved_rstd_t.device == residual.device
                        and saved_rstd_t.dtype == torch.float32
                        and (
                            residual.requires_grad
                            or w_pre1.requires_grad
                            or w_pre2.requires_grad
                            or r_scale.requires_grad
                        )
                    ):
                        mlp_gate = getattr(self.mlp, "gate_proj", None)
                        mlp_up = getattr(self.mlp, "up_proj", None)
                        w_mlp_trainable = (
                            type(mlp_gate) is not nn.Linear
                            or type(mlp_up) is not nn.Linear
                            or mlp_gate.weight.requires_grad
                            or mlp_up.weight.requires_grad
                        )
                        mlp_gu_slot = _peek_scope_slot(scope, self.mlp, "gemma4_mlp_gu_replay")
                        mlp_dual_slot = _peek_scope_slot(scope, self.mlp, "gemma4_mlp_dual_replay")
                        gu_entry = mlp_gu_slot.get("out") if mlp_gu_slot is not None else None
                        dual_entry = mlp_dual_slot.get("gu") if mlp_dual_slot is not None else None
                        has_mlp_replay = not w_mlp_trainable and (
                            (
                                gu_entry is not None
                                and gu_entry[0].shape
                                == (*residual.shape[:-1], mlp_gate.weight.shape[0] + mlp_up.weight.shape[0])
                                and gu_entry[0].dtype == residual.dtype
                                and gu_entry[0].device == residual.device
                            )
                            or (
                                dual_entry is not None
                                and dual_entry[0].shape == (*residual.shape[:-1], mlp_gate.weight.shape[0])
                                and dual_entry[1].shape == (*residual.shape[:-1], mlp_up.weight.shape[0])
                                and dual_entry[0].dtype == residual.dtype
                                and dual_entry[0].device == residual.device
                            )
                        )
                        need_y1 = not has_mlp_replay

                        disp_slot = _peek_scope_slot(scope, self.experts, "dispatch")
                        is_ep_replay = (
                            hasattr(self.experts, "dispatcher")
                            and not getattr(self.experts.dispatcher, "_noop", True)
                            and disp_slot is not None
                            and "recv_x" in disp_slot
                        )
                        need_y2 = not is_ep_replay

                        router_proj = self.router.proj
                        has_router_replay = False
                        if type(router_proj) is nn.Linear and not router_proj.weight.requires_grad:
                            router_slot = _peek_scope_slot(scope, self.router, "gemma4_router_replay")
                            router_entry = router_slot.get("router") if router_slot is not None else None
                            if router_entry is not None and is_plain_replay_linear(router_proj, residual):
                                flat_shape = (residual.numel() // residual.shape[-1], residual.shape[-1])
                                per_scale_r = self.router.per_expert_scale
                                top_k_r = self.router.config.top_k_experts
                                has_router_replay = router_entry[3] == (
                                    flat_shape,
                                    residual.dtype,
                                    residual.device,
                                    router_proj.weight.shape,
                                    router_proj.weight.dtype,
                                    router_proj.weight._version,
                                    per_scale_r.shape,
                                    per_scale_r.dtype,
                                    per_scale_r._version,
                                    top_k_r,
                                )
                        need_y3 = not has_router_replay

                        mlp_in, moe_in, router_scaled, residual = replay_triple_rmsnorm(
                            residual,
                            w_pre1,
                            w_pre2,
                            saved_rstd_t,
                            router_scale=r_scale,
                            router_root_size=r_root,
                            saved_y1=sy1,
                            saved_y2=sy2,
                            saved_y3=sy3,
                            need_y1=need_y1,
                            need_y2=need_y2,
                            need_y3=need_y3,
                            return_residual=True,
                        )
                        replayed_triple = True
                if not replayed_triple:
                    t_rstd_box: dict[str, torch.Tensor] | None = {} if unckpt_post_attn else None
                    mlp_in, moe_in, router_scaled, residual = triple_rmsnorm(
                        residual,
                        w_pre1,
                        w_pre2,
                        r_eps,
                        router_scale=r_scale,
                        router_root_size=r_root,
                        return_residual=True,
                        rstd_slot=t_rstd_box,
                    )
                    if t_rstd_box is not None:
                        triple_rstd_live = t_rstd_box.get("rstd")
            else:
                t_rstd_box2: dict[str, torch.Tensor] | None = {} if unckpt_post_attn else None
                mlp_in, moe_in, router_scaled, residual = triple_rmsnorm(
                    residual,
                    w_pre1,
                    w_pre2,
                    r_eps,
                    router_scale=r_scale,
                    router_root_size=r_root,
                    return_residual=True,
                    rstd_slot=t_rstd_box2,
                )
                if t_rstd_box2 is not None:
                    triple_rstd_live = t_rstd_box2.get("rstd")
        mlp_norm_src: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        router_norm_src: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | float] | None = None
        if (
            unckpt_post_attn
            and triple_rstd_live is not None
            and residual.is_cuda
            and residual.is_contiguous()
            and (
                (residual.numel() // residual.shape[-1]) >= _GEMMA4_RECOMPUTE_DROP_MIN_TOKENS
                or is_adaptive_probe_active()
            )
            and not torch.compiler.is_compiling()
            and not torch.is_anomaly_enabled()
            and not is_cuda_stream_capturing()
        ):
            res_2d_src = residual.detach().view(-1, residual.shape[-1])
            rstd_src = triple_rstd_live.detach()
            w_pre1_src = self.pre_feedforward_layernorm.weight
            if (
                w_pre1_src.is_contiguous()
                and w_pre1_src.device == residual.device
                and _is_plain_tensor(w_pre1_src)
                and not _has_module_hooks(self.pre_feedforward_layernorm)
            ):
                mlp_norm_src = (res_2d_src, w_pre1_src, rstd_src)
            r_scale_src = self.router.scale
            r_root_src = self.router.scalar_root_size
            if (
                residual.dtype != torch.float16
                and r_scale_src is not None
                and r_root_src is not None
                and (not isinstance(r_root_src, torch.Tensor) or r_root_src.numel() == 1)
                and r_scale_src.is_contiguous()
                and r_scale_src.device == residual.device
                and _is_plain_tensor(r_scale_src)
                and not _has_module_hooks(self.router)
            ):
                router_norm_src = (res_2d_src, rstd_src, r_scale_src, r_root_src)
        sync_hook_tensor = layer_in if layer_in.requires_grad else residual
        can_overlap_mlp = (
            residual.is_cuda
            and getattr(self.experts, "ep_size", 1) > 1
            and uses_ep_async_dw()
            and mlp_in.numel() > 0
            and (mlp_in.numel() // mlp_in.shape[-1]) <= SHARED_OVERLAP_MAX_TOKENS
            and not (scope is not None and not scope.is_reentrant)
            and not is_adaptive_probe_active()
            and not torch.compiler.is_compiling()
            and not is_cuda_stream_capturing()
            and not torch.are_deterministic_algorithms_enabled()
            and not torch.is_anomaly_enabled()
            and not any(_has_module_hooks(m) for m in self.mlp.modules())
            and (not torch.is_grad_enabled() or sync_hook_tensor.requires_grad)
            and all(
                p.dtype == mlp_in.dtype
                and type(p.data) is torch.Tensor
                and not hasattr(p, "_local_tensor")
                and not p._backward_hooks
                and not getattr(p, "_post_accumulate_grad_hooks", None)
                and (p.grad is None or type(p.grad) is torch.Tensor)
                for p in self.mlp.parameters()
            )
        )
        if can_overlap_mlp:
            side = _get_mlp_overlap_stream(mlp_in.device)
            current = torch.cuda.current_stream(mlp_in.device)
            ev_in = _next_mlp_event(mlp_in.device)
            ev_in.record(current)
            side.wait_event(ev_in)
            mlp_in.record_stream(side)
            if mlp_norm_src is not None:
                mlp_norm_src[0].record_stream(side)
                mlp_norm_src[1].record_stream(side)
                mlp_norm_src[2].record_stream(side)
            for p in self.mlp.parameters():
                p.record_stream(side)
                if p.grad is not None:
                    p.grad.record_stream(side)
            # Launch dense MLP on its dedicated overlap stream BEFORE router+experts so it overlaps DeepEP host sync
            # and NVLink dispatch/combine in forward, and DeepEPCombineBackward + Attention backward in backward
            # without ever stalling grouped_mm's ep_overlap_stream mid-layer.
            try:
                with torch.cuda.stream(side):
                    mlp_out = _run_gemma4_mlp(
                        self.mlp,
                        mlp_in,
                        fused_layer=fused_layer,
                        scope=scope,
                        scope_resolved=True,
                        can_replay=can_replay_runtime,
                        mlp_norm_src=mlp_norm_src,
                    )
                _, top_k_weights, top_k_index = _router_project_and_select(
                    self.router,
                    router_scaled.reshape(-1, router_scaled.shape[-1]),
                    fused_layer=fused_layer,
                    scope=scope,
                    can_replay_runtime=can_replay_runtime,
                    router_norm_src=router_norm_src,
                )
                moe_out = _run_gemma4_experts(
                    self,
                    moe_in.reshape(-1, moe_in.shape[-1]),
                    top_k_index,
                    top_k_weights,
                    scope=scope,
                    scope_resolved=True,
                    can_replay_runtime=can_replay_runtime,
                ).reshape(residual.shape)
            finally:
                ev_out = _next_mlp_event(mlp_in.device)
                ev_out.record(side)
                current.wait_event(ev_out)
            mlp_out.record_stream(current)
            if torch.is_grad_enabled() and sync_hook_tensor.requires_grad:
                dev = sync_hook_tensor.device
                mlp_params = tuple(self.mlp.parameters())

                def _sync_mlp_bwd(_grad: torch.Tensor) -> None:
                    cur = torch.cuda.current_stream(dev)
                    ev_bwd = _next_mlp_event(dev)
                    ev_bwd.record(side)
                    cur.wait_event(ev_bwd)
                    for p in mlp_params:
                        if p.grad is not None:
                            p.grad.record_stream(cur)
                    _sync_mlp_overlap_stream_on_backward_exit(dev, mlp_params)

                sync_hook_tensor.register_hook(_sync_mlp_bwd)
        else:
            mlp_out = _run_gemma4_mlp(
                self.mlp,
                mlp_in,
                fused_layer=fused_layer,
                scope=scope,
                scope_resolved=True,
                can_replay=can_replay_runtime,
                mlp_norm_src=mlp_norm_src,
            )
            _, top_k_weights, top_k_index = _router_project_and_select(
                self.router,
                router_scaled.reshape(-1, router_scaled.shape[-1]),
                fused_layer=fused_layer,
                scope=scope,
                can_replay_runtime=can_replay_runtime,
                router_norm_src=router_norm_src,
            )
            moe_out = _run_gemma4_experts(
                self,
                moe_in.reshape(-1, moe_in.shape[-1]),
                top_k_index,
                top_k_weights,
                scope=scope,
                scope_resolved=True,
                can_replay_runtime=can_replay_runtime,
            ).reshape(residual.shape)
        if (
            post_ffn_eps is not None
            and type(mlp_out) is torch.Tensor
            and type(moe_out) is torch.Tensor
            and mlp_out.shape == residual.shape
            and moe_out.shape == residual.shape
            and mlp_out.dtype == residual.dtype
            and moe_out.dtype == residual.dtype
            and mlp_out.device == residual.device
            and moe_out.device == residual.device
        ):
            return _run_post_ffn_norm_res_scale_with_replay(
                self,
                mlp_out,
                moe_out,
                residual,
                post_ffn_eps,
                scope=scope,
                skip_terminal=skip_terminal,
                can_replay_runtime=can_replay_runtime,
            )
        hidden_states = self.post_feedforward_layernorm_1(mlp_out) + self.post_feedforward_layernorm_2(moe_out)
    else:
        hidden_states = self.pre_feedforward_layernorm(hidden_states)
        hidden_states = _run_gemma4_mlp(
            self.mlp,
            hidden_states,
            fused_layer=fused_layer,
            scope=scope,
            scope_resolved=True,
            can_replay=can_replay_runtime,
        )

        if self.enable_moe_block:
            mlp_out = hidden_states
            hidden_states_flat = residual.reshape(-1, residual.shape[-1])
            if (
                hidden_states_flat.is_cuda
                and fused_layer
                and not _has_module_hooks(self.router)
                and "forward" not in vars(self.router)
                and type(self.router).forward is modeling_gemma4.Gemma4TextRouter.forward
            ):
                router_scaled = fused_router_norm_scale(
                    hidden_states_flat, self.router.scale, self.router.scalar_root_size, self.router.eps
                )
                _, top_k_weights, top_k_index = _router_project_and_select(
                    self.router,
                    router_scaled,
                    fused_layer=fused_layer,
                    scope=scope,
                    can_replay_runtime=can_replay_runtime,
                )
            else:
                _, top_k_weights, top_k_index = self.router(hidden_states_flat)
            hidden_states_2 = self.pre_feedforward_layernorm_2(hidden_states_flat)
            moe_out = _run_gemma4_experts(
                self,
                hidden_states_2,
                top_k_index,
                top_k_weights,
                scope=scope,
                scope_resolved=True,
                can_replay_runtime=can_replay_runtime,
            ).reshape(residual.shape)
            if (
                post_ffn_eps is not None
                and type(mlp_out) is torch.Tensor
                and type(moe_out) is torch.Tensor
                and mlp_out.shape == residual.shape
                and moe_out.shape == residual.shape
                and mlp_out.dtype == residual.dtype
                and moe_out.dtype == residual.dtype
                and mlp_out.device == residual.device
                and moe_out.device == residual.device
            ):
                return _run_post_ffn_norm_res_scale_with_replay(
                    self,
                    mlp_out,
                    moe_out,
                    residual,
                    post_ffn_eps,
                    scope=scope,
                    skip_terminal=skip_terminal,
                    can_replay_runtime=can_replay_runtime,
                )
            hidden_states = self.post_feedforward_layernorm_1(mlp_out) + self.post_feedforward_layernorm_2(moe_out)

    hidden_states = self.post_feedforward_layernorm(hidden_states)
    if self.hidden_size_per_layer_input:
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.per_layer_input_gate(hidden_states)
        hidden_states = self.act_fn(hidden_states)
        hidden_states = hidden_states * per_layer_input
        hidden_states = self.per_layer_projection(hidden_states)
        hidden_states = self.post_per_layer_input_norm(hidden_states)
    return fused_residual_add_scale(residual, hidden_states, self.layer_scalar, skip_terminal=skip_terminal)


@takes_legacy_cache_names
def _gemma4_decoder_layer_forward(
    self,
    hidden_states: torch.Tensor,
    per_layer_input: torch.Tensor | None = None,
    shared_kv_states=None,
    position_embeddings: torch.Tensor | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    cache=None,
    **kwargs,
) -> torch.Tensor:
    """Upstream ``Gemma4TextDecoderLayer.forward`` with per-layer CUDA capture snapshot and fused Pass-1/Pass-2 paths."""
    cap_owned = begin_cuda_capture_scope(hidden_states.is_cuda)
    try:
        return _gemma4_decoder_layer_forward_impl(
            self,
            hidden_states,
            per_layer_input=per_layer_input,
            shared_kv_states=shared_kv_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            **kwargs,
        )
    finally:
        end_cuda_capture_scope(cap_owned)


def _rotary_inv_specs(
    rotary_emb: nn.Module, layer_types: tuple[str, ...]
) -> tuple[tuple[torch.Tensor, ...], tuple] | None:
    invs: list[torch.Tensor] = []
    key_parts: list[tuple] = []
    for lt in layer_types:
        inv = getattr(rotary_emb, f"{lt}_inv_freq", None)
        if (
            not isinstance(inv, torch.Tensor)
            or type(inv.data) is not torch.Tensor
            or inv.requires_grad
            or inv.is_inference()
        ):
            return None
        invs.append(inv)
        key_parts.append((lt, inv.data_ptr(), inv._version, getattr(rotary_emb, f"{lt}_attention_scaling", None)))
    return tuple(invs), tuple(key_parts)


def _lookup_cached_synthesized_rotary(
    text_model: nn.Module, inputs_embeds: torch.Tensor, position_ids: torch.Tensor | None
) -> tuple[torch.Tensor, dict[str, tuple[torch.Tensor, torch.Tensor]]] | None:
    """Return cached ``(pos_ids, dict(position_embeddings))`` when ``position_ids`` is ``None`` or matches the cached
    synthesized tensor, and every per-layer-type ``inv_freq`` and output buffer is still unmodified."""
    rotary_emb = getattr(text_model, "rotary_emb", None)
    if (
        type(rotary_emb) is not modeling_gemma4.Gemma4TextRotaryEmbedding
        or "forward" in vars(rotary_emb)
        or _has_module_hooks(rotary_emb)
        or _has_global_hooks()
        or torch.compiler.is_compiling()
    ):
        return None
    device = inputs_embeds.device
    if device.type == "cuda" and is_cuda_stream_capturing():
        return None
    layer_types = tuple(sorted(text_model.unique_layer_types))
    specs = _rotary_inv_specs(rotary_emb, layer_types)
    if specs is None:
        return None
    invs, inv_key = specs
    seq_len = int(inputs_embeds.shape[1])
    key = (seq_len, device, inputs_embeds.dtype, inv_key)
    cached = getattr(text_model, _ROTARY_CACHE_ATTR, None)
    if cached is None or cached[0] != key:
        return None
    _, cached_rotary, cached_invs, pos_ids, pos_ver, cached_pe, pe_vers = cached
    if position_ids is not None and position_ids is not pos_ids:
        return None
    if (
        cached_rotary is not rotary_emb
        or len(cached_invs) != len(invs)
        or any(a is not b for a, b in zip(cached_invs, invs, strict=True))
        or pos_ids._version != pos_ver
    ):
        return None
    for lt, (cos_ver, sin_ver) in pe_vers.items():
        cos, sin = cached_pe[lt]
        if cos._version != cos_ver or sin._version != sin_ver:
            return None
    mark_unpacked_position_ids(pos_ids)
    return pos_ids, dict(cached_pe)


def _resolve_synthesized_rotary(
    text_model: nn.Module, inputs_embeds: torch.Tensor
) -> tuple[torch.Tensor, dict[str, tuple[torch.Tensor, torch.Tensor]]]:
    """Synthesize ``[1, S]`` sequential ``position_ids`` and per-layer-type ``(cos, sin)`` with a 1-entry cache."""
    hit = _lookup_cached_synthesized_rotary(text_model, inputs_embeds, None)
    if hit is not None:
        return hit

    device = inputs_embeds.device
    seq_len = int(inputs_embeds.shape[1])
    position_ids = torch.arange(seq_len, device=device).unsqueeze(0)
    mark_unpacked_position_ids(position_ids)
    rotary_emb = text_model.rotary_emb
    layer_types = tuple(sorted(text_model.unique_layer_types))
    position_embeddings = {lt: rotary_emb(inputs_embeds, position_ids, lt) for lt in layer_types}

    can_cache = (
        type(rotary_emb) is modeling_gemma4.Gemma4TextRotaryEmbedding
        and "forward" not in vars(rotary_emb)
        and not _has_module_hooks(rotary_emb)
        and not _has_global_hooks()
        and not torch.compiler.is_compiling()
        and (device.type != "cuda" or not is_cuda_stream_capturing())
        and not position_ids.is_inference()
    )
    if can_cache:
        post_specs = _rotary_inv_specs(rotary_emb, layer_types)
        if post_specs is not None and all(
            isinstance(pe, tuple)
            and len(pe) == 2
            and isinstance(pe[0], torch.Tensor)
            and isinstance(pe[1], torch.Tensor)
            and not pe[0].requires_grad
            and not pe[1].requires_grad
            and not pe[0].is_inference()
            and not pe[1].is_inference()
            for pe in position_embeddings.values()
        ):
            post_invs, post_inv_key = post_specs
            key = (seq_len, device, inputs_embeds.dtype, post_inv_key)
            pe_vers = {lt: (pe[0]._version, pe[1]._version) for lt, pe in position_embeddings.items()}
            setattr(
                text_model,
                _ROTARY_CACHE_ATTR,
                (key, rotary_emb, post_invs, position_ids, position_ids._version, dict(position_embeddings), pe_vers),
            )
    return position_ids, position_embeddings


def _try_bypass_gemma4_masks(
    text_config,
    inputs_embeds: torch.Tensor,
    attention_mask: torch.Tensor | None,
    cache,
    kwargs: dict,
    *,
    logits_to_keep: int | torch.Tensor = 0,
) -> dict[str, object] | None:
    """Zero-sync ``causal_mask_mapping`` for pure causal / sliding unpadded batches on ``sdpa_flex_sliding``."""
    seq_len = int(inputs_embeds.shape[1])
    window = getattr(text_config, "sliding_window", None)
    if (
        cache is not None
        or isinstance(attention_mask, dict)
        or not inputs_embeds.is_cuda
        or seq_len <= 1
        or not isinstance(window, int)
        or window < 1
        or (seq_len > window and seq_len <= FLEX_BLOCK_TILE)
        or getattr(text_config, "_attn_implementation", None) != SDPA_FLEX_SLIDING
        or getattr(text_config, "use_bidirectional_attention", None) == "all"
        or getattr(text_config, "output_attentions", False)
        or kwargs.get("output_attentions", False)
        or getattr(text_config, "attention_dropout", 0.0)
        or (
            getattr(text_config, "num_kv_shared_layers", 0)
            and (isinstance(logits_to_keep, torch.Tensor) or bool(logits_to_keep))
        )
        or not (set(getattr(text_config, "layer_types", ())) <= {"full_attention", "sliding_attention"})
    ):
        return None
    if attention_mask is not None and not (
        isinstance(attention_mask, torch.Tensor)
        and attention_mask.ndim == 2
        and not attention_mask.is_floating_point()
        and attention_mask.shape == (inputs_embeds.shape[0], seq_len)
        and (is_memoized_all_ones_mask(attention_mask) or consume_mask_probe(attention_mask) is True)
    ):
        return None
    sliding_mask = None if seq_len <= window else cached_sliding_block_mask(seq_len, window, inputs_embeds.device)
    return {"full_attention": None, "sliding_attention": sliding_mask}


def _patch_gemma4_text_model() -> None:
    model_cls = modeling_gemma4.Gemma4TextModel
    if getattr(model_cls.forward, _PATCHED_ATTR, False):
        return
    original_forward = model_cls.forward
    verify_upstream_parameters(original_forward, _TEXT_MODEL_PARAMS, "_patch_gemma4_text_model")
    unwrapped_original = inspect.unwrap(original_forward)

    @modeling_gemma4.merge_with_config_defaults
    @modeling_gemma4.capture_outputs
    @takes_legacy_cache_names
    @functools.wraps(unwrapped_original)
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        inputs_embeds: torch.Tensor | None = None,
        per_layer_inputs: torch.Tensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        **kwargs,
    ):
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        if input_ids is not None and per_layer_inputs is not None:
            raise ValueError("You cannot specify per_layer_inputs if input_ids is provided")
        if input_ids is not None:
            inputs_embeds = self.embed_tokens(input_ids)
        if self.hidden_size_per_layer_input:
            if per_layer_inputs is None:
                per_layer_inputs = self.get_per_layer_inputs(input_ids, inputs_embeds)
            per_layer_inputs = self.project_per_layer_inputs(inputs_embeds, per_layer_inputs)
        if use_cache and cache is None:
            cache = modeling_gemma4.DynamicCache(config=self.config)

        synthesized_rotary: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None
        caller_omitted_pos = position_ids is None
        if caller_omitted_pos:
            if cache is None:
                position_ids, synthesized_rotary = _resolve_synthesized_rotary(self, inputs_embeds)
            else:
                past_seen_tokens = cache.get_seq_length()
                position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen_tokens
                position_ids = position_ids.unsqueeze(0)
                mark_unpacked_position_ids(position_ids)
        elif cache is None:
            hit = _lookup_cached_synthesized_rotary(self, inputs_embeds, position_ids)
            if hit is not None:
                position_ids, synthesized_rotary = hit

        if not isinstance(causal_mask_mapping := attention_mask, dict):
            bypassed = (
                _try_bypass_gemma4_masks(
                    self.config, inputs_embeds, attention_mask, cache, kwargs, logits_to_keep=logits_to_keep
                )
                if caller_omitted_pos
                else None
            )
            if bypassed is not None:
                causal_mask_mapping = bypassed
            else:
                mask_kwargs = {
                    "config": self.config,
                    "inputs_embeds": inputs_embeds,
                    "attention_mask": attention_mask,
                    "cache": cache,
                    "position_ids": position_ids,
                }
                causal_mask_mapping = {
                    "full_attention": modeling_gemma4.create_causal_mask(**mask_kwargs),
                    "sliding_attention": modeling_gemma4.create_sliding_window_causal_mask(**mask_kwargs),
                }

        hidden_states = inputs_embeds
        if synthesized_rotary is not None:
            position_embeddings = synthesized_rotary
        else:
            position_embeddings = {}
            for layer_type in self.unique_layer_types:
                position_embeddings[layer_type] = self.rotary_emb(hidden_states, position_ids, layer_type)

        shared_kv_states = kwargs.pop("shared_kv_states", None)
        if not isinstance(shared_kv_states, modeling_gemma4.KVSharingDict):
            shared_kv_states = modeling_gemma4.KVSharingDict(shared_kv_states)

        cap_owned = begin_cuda_capture_scope(hidden_states.is_cuda)
        try:
            for i, decoder_layer in enumerate(self.layers[: self.config.num_hidden_layers]):
                if i == self.first_kv_shared_layer_idx:
                    hidden_states, per_layer_inputs, position_embeddings, causal_mask_mapping = (
                        self._maybe_slice_kv_shared_inputs(
                            hidden_states,
                            per_layer_inputs,
                            position_embeddings,
                            causal_mask_mapping,
                            logits_to_keep,
                            cache=cache,
                            **kwargs,
                        )
                    )
                per_layer_input = per_layer_inputs[:, :, i, :] if per_layer_inputs is not None else None
                hidden_states = decoder_layer(
                    hidden_states,
                    per_layer_input,
                    shared_kv_states=shared_kv_states,
                    position_embeddings=position_embeddings[self.config.layer_types[i]],
                    attention_mask=causal_mask_mapping[self.config.layer_types[i]],
                    position_ids=position_ids,
                    cache=cache,
                    **kwargs,
                )

            hidden_states = self.norm(hidden_states)
        finally:
            end_cuda_capture_scope(cap_owned)
        return modeling_gemma4.Gemma4TextModelOutputWithPast(
            last_hidden_state=hidden_states,
            cache=cache,
            shared_kv_states=shared_kv_states if kwargs.get("return_shared_kv_states", False) else None,
        )

    setattr(forward, _PATCHED_ATTR, True)
    patch_layer_forward(model_cls, forward)


def _patch_gemma4_model() -> None:
    model_cls = modeling_gemma4.Gemma4Model
    if getattr(model_cls.forward, _PATCHED_ATTR, False):
        return
    original_forward = model_cls.forward
    verify_upstream_parameters(original_forward, _MODEL_PARAMS, "_patch_gemma4_model")
    unwrapped_original = inspect.unwrap(original_forward)

    @modeling_gemma4.merge_with_config_defaults
    @modeling_gemma4.can_return_tuple
    @takes_legacy_cache_names
    @functools.wraps(unwrapped_original)
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        pixel_values: torch.Tensor | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        input_features: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        input_features_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        mm_token_type_ids: torch.LongTensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool | None = None,
        image_position_ids: torch.LongTensor | None = None,
        video_position_ids: torch.LongTensor | None = None,
        num_frames_per_video: torch.LongTensor | None = None,
        per_layer_inputs: torch.Tensor | None = None,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        if (
            pixel_values is not None
            or pixel_values_videos is not None
            or input_features is not None
            or mm_encoder_outputs is not None
            or mm_token_type_ids is not None
            or cache is not None
            or use_cache
            or position_ids is not None
            or isinstance(attention_mask, dict)
        ):
            return unwrapped_original(
                self,
                input_ids=input_ids,
                pixel_values=pixel_values,
                pixel_values_videos=pixel_values_videos,
                input_features=input_features,
                attention_mask=attention_mask,
                input_features_mask=input_features_mask,
                position_ids=position_ids,
                cache=cache,
                mm_token_type_ids=mm_token_type_ids,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                image_position_ids=image_position_ids,
                video_position_ids=video_position_ids,
                num_frames_per_video=num_frames_per_video,
                per_layer_inputs=per_layer_inputs,
                mm_encoder_outputs=mm_encoder_outputs,
                **kwargs,
            )

        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        if input_ids is not None and per_layer_inputs is not None:
            raise ValueError("You cannot specify per_layer_inputs if input_ids is provided")

        image_mask, video_mask, audio_mask = self.get_placeholder_mask(input_ids, inputs_embeds)
        multimodal_mask = image_mask | video_mask | audio_mask

        llm_input_ids = None
        if inputs_embeds is None:
            llm_input_ids = input_ids.clone()
            llm_input_ids = torch.where(multimodal_mask, self.config.text_config.pad_token_id, llm_input_ids)
            inputs_embeds = self.get_input_embeddings()(llm_input_ids)

        text_config = self.config.get_text_config()
        if per_layer_inputs is None and text_config.hidden_size_per_layer_input:
            pad_embedding = self.language_model.embed_tokens.weight[self.config.text_config.pad_token_id, :]
            multimodal_mask = multimodal_mask.to(inputs_embeds.device)
            llm_inputs_embeds = torch.where(multimodal_mask[..., None], pad_embedding.view(1, 1, -1), inputs_embeds)
            per_layer_inputs = self.language_model.get_per_layer_inputs(llm_input_ids, llm_inputs_embeds)

        bypassed_masks = _try_bypass_gemma4_masks(
            text_config,
            inputs_embeds,
            attention_mask,
            cache,
            kwargs,
            logits_to_keep=kwargs.get("logits_to_keep", 0),
        )
        if bypassed_masks is not None:
            causal_mask_mapping = bypassed_masks
            lm_position_ids = None
        else:
            if (
                isinstance(self.language_model, modeling_gemma4.Gemma4TextModel)
                and getattr(type(self.language_model).forward, _PATCHED_ATTR, False)
                and not _has_module_hooks(self.language_model)
            ):
                lm_position_ids, _ = _resolve_synthesized_rotary(self.language_model, inputs_embeds)
            else:
                lm_position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device).unsqueeze(0)
                mark_unpacked_position_ids(lm_position_ids)
            causal_mask_mapping = modeling_gemma4.create_masks_for_generate(
                config=text_config,
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                cache=cache,
                position_ids=lm_position_ids,
            )

        kwargs.pop("return_dict", None)
        outputs = self.language_model(
            per_layer_inputs=per_layer_inputs,
            attention_mask=causal_mask_mapping,
            position_ids=lm_position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            return_dict=True,
            **kwargs,
        )
        return modeling_gemma4.Gemma4ModelOutputWithPast(**outputs, image_outputs=None, audio_outputs=None)

    setattr(forward, _PATCHED_ATTR, True)
    patch_layer_forward(model_cls, forward)


def _warm_gemma4_kernels(model: torch.nn.Module) -> None:
    if not torch.cuda.is_available():
        return
    attn_cls = modeling_gemma4.Gemma4TextAttention
    layer_cls = modeling_gemma4.Gemma4TextDecoderLayer
    head_dims: set[int] = set()
    hidden_sizes: set[int] = set()
    mlp_width: int | None = None
    router_top_k: int | None = None
    router_num_experts: int | None = None
    kv_shared_head_dims: set[int] = set()
    kv_packed_head_dims: set[int] = set()
    dtype: torch.dtype | None = None
    device: torch.device | None = None
    for module in model.modules():
        if isinstance(module, attn_cls):
            head_dims.add(int(module.head_dim))
            if module.v_proj is None:
                kv_shared_head_dims.add(int(module.head_dim))
            else:
                kv_packed_head_dims.add(int(module.head_dim))
            weight = getattr(module.q_norm, "weight", None)
            if dtype is None and weight is not None and weight.is_cuda:
                dtype, device = weight.dtype, weight.device
        elif isinstance(module, layer_cls):
            hidden_sizes.add(int(module.hidden_size))
            if mlp_width is None:
                gate = getattr(getattr(module, "mlp", None), "gate_proj", None)
                if isinstance(gate, nn.Linear):
                    mlp_width = int(gate.out_features)
            if router_top_k is None and getattr(module, "enable_moe_block", False):
                router = getattr(module, "router", None)
                scale = getattr(router, "per_expert_scale", None)
                cfg = getattr(router, "config", None)
                if scale is not None and cfg is not None:
                    router_top_k = int(cfg.top_k_experts)
                    router_num_experts = int(scale.shape[0])
    if device is not None and dtype is not None:
        if head_dims:
            warm_fused_rotary_kernels(tuple(head_dims), dtype=dtype, device=device)
        sorted_shared = sorted(kv_shared_head_dims)
        sorted_packed = sorted(kv_packed_head_dims)
        for hidden_size in sorted(hidden_sizes):
            warm_gemma4_norm_kernels(
                hidden_size,
                dtype=dtype,
                device=device,
                mlp_width=mlp_width,
                router_top_k=router_top_k,
                router_num_experts=router_num_experts,
                kv_shared_head_dim=sorted_shared[0] if sorted_shared else None,
                kv_packed_head_dim=sorted_packed[0] if sorted_packed else None,
            )
            for extra_d in sorted_shared[1:]:
                warm_gemma4_norm_kernels(hidden_size, dtype=dtype, device=device, kv_shared_head_dim=extra_d)
            for extra_d in sorted_packed[1:]:
                warm_gemma4_norm_kernels(hidden_size, dtype=dtype, device=device, kv_packed_head_dim=extra_d)
            x_w = torch.zeros((32, hidden_size), device=device, dtype=dtype, requires_grad=True)
            w_w = torch.ones((hidden_size,), device=device, dtype=dtype, requires_grad=True)
            if supports_fused_rms_norm(x_w, w_w):
                with torch.no_grad():
                    _, rstd_w = fused_rms_norm_with_rstd(x_w, w_w, 1e-6, casting_mode="gemma")
                y_w, r_w = replay_fused_rms_norm_with_residual(x_w, w_w, rstd_w, casting_mode="gemma")
                torch.autograd.grad(y_w.sum() + r_w.sum(), (x_w, w_w))
                wp_w = torch.ones((32, hidden_size), device=device, dtype=dtype, requires_grad=True)
                r_s, o_s = fused_rms_norm_stacked_linear(x_w, w_w, 1e-6, (wp_w,), casting_mode="gemma")
                torch.autograd.grad(r_s.sum() + o_s.sum(), (x_w, w_w, wp_w))


def apply_gemma4_patches() -> None:
    """Install Gemma 4's bit-exact fused RoPE attention, decoder-layer, and rotary/mask-cache model forwards."""
    attn_cls = modeling_gemma4.Gemma4TextAttention
    if not getattr(attn_cls.forward, _PATCHED_ATTR, False):
        verify_upstream_parameters(
            attn_cls.forward,
            ("self", "hidden_states", "position_embeddings", "attention_mask", "shared_kv_states", "cache", "kwargs"),
            "_gemma4_attention_forward",
        )
        setattr(_gemma4_attention_forward, _PATCHED_ATTR, True)
        patch_layer_forward(attn_cls, _gemma4_attention_forward)
    layer_cls = modeling_gemma4.Gemma4TextDecoderLayer
    if not getattr(layer_cls.forward, _PATCHED_ATTR, False):
        verify_upstream_parameters(
            layer_cls.forward,
            (
                "self",
                "hidden_states",
                "per_layer_input",
                "shared_kv_states",
                "position_embeddings",
                "attention_mask",
                "position_ids",
                "cache",
                "kwargs",
            ),
            "_gemma4_decoder_layer_forward",
        )
        setattr(_gemma4_decoder_layer_forward, _PATCHED_ATTR, True)
        patch_layer_forward(layer_cls, _gemma4_decoder_layer_forward)
    _patch_gemma4_text_model()
    _patch_gemma4_model()
    register_kernel_warmup(_warm_gemma4_kernels)
