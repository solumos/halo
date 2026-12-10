"""Muse Glimmer family patches behind ``HALO_MUSE_GLIMMER_KERNELS``: native weightless RMSNorm, fused ``(1 + w)``
centered sandwich norms + residual-add blocks, fused BTHD QK-norm + ``qk_scale_factor`` + RoPE/NoPE with direct Flash
dispatch, fused sigmoid output gate, fused MLP SwiGLU + FSDP2-safe stacked ``gate_up``, and fused multi-projection
LoRA. Unsupported calls fall back cleanly to upstream's forwards."""

from __future__ import annotations

import contextlib
import functools
import inspect
import logging
import threading
import weakref
from collections.abc import Callable

import torch
import torch.nn.functional as F
import torch.utils.checkpoint as torch_checkpoint
from torch import nn
from torch.autograd.function import once_differentiable
from transformers import modeling_flash_attention_utils as flash_utils
from transformers.integrations import flash_attention
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.env import env_flag, uses_direct_flash_replay
from halo.hardware import (
    begin_cuda_capture_scope,
    end_cuda_capture_scope,
    is_cuda_stream_capturing,
    supports_flash_attention,
)
from halo.kernels.fused_glu import GluCombine, fused_glu_enabled
from halo.kernels.muse_glimmer import (
    MAX_SINGLE_PASS_NORM,
    MAX_SWIGLU_LORA_RANK,
    SWIGLU_LORA_K_ALIGN,
    build_muse_glimmer_warmup_units,
    centered_rms_norm_residual_add,
    centered_rms_norm_residual_add_centered_rms_norm,
    replay_centered_rms_norm_residual_add,
    replay_centered_rms_norm_residual_add_centered_rms_norm,
    sigmoid_gate_mul_bwd_lora,
    sigmoid_gate_mul_bwd_with_gated,
    sigmoid_gate_mul_lora_a_fwd,
    silu_mul_bwd_lora,
    silu_mul_lora_a_fwd,
    silu_mul_packed_bwd_with_act,
)
from halo.kernels.muse_spark import (
    build_centered_norm_warmup_units,
    build_qk_rope_warmup_units,
    centered_rms_norm,
    centered_rms_norm_lora_da_bwd,
    centered_rms_norm_scale_with_rstd,
    qk_rms_norm_rope_bthd,
    replay_centered_rms_norm,
)
from halo.kernels.selective_log_softmax import build_true_indices_sync_free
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
from halo.models.attention.layout import TP_OUTPUT_SHARD_SIZE_ATTR
from halo.models.gradient_checkpointing import active_recompute_scope, patch_layer_forward, scoped_checkpoint_func
from halo.models.kernel_warmups import (
    current_warmup_hints,
    register_kernel_warmup_units,
    rotate_units_for_local_rank,
)
from halo.models.recompute_terminal import (
    ReplayLinear,
    SkipFwdLinear,
    has_only_chaining_safe_hooks,
    is_plain_replay_linear,
    linear_or_replay_non_reentrant,
    linear_or_skip_non_reentrant,
    linear_or_skip_recompute,
    set_recompute_skip_target_id,
)
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters
from halo.runtime.ranks import get_global_world_size, is_global_main_process

logger = logging.getLogger(__name__)

UPSTREAM_RMS_NORM_FORWARD = modeling_muse_glimmer.MuseGlimmerRMSNorm.forward
UPSTREAM_CENTERED_RMS_NORM_FORWARD = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm.forward
UPSTREAM_MLP_FORWARD = modeling_muse_glimmer.MuseGlimmerTextMLP.forward
UPSTREAM_ATTENTION_FORWARD = modeling_muse_glimmer.MuseGlimmerTextAttention.forward
UPSTREAM_DECODER_LAYER_FORWARD = modeling_muse_glimmer.MuseGlimmerTextDecoderLayer.forward
UPSTREAM_MODEL_FORWARD = modeling_muse_glimmer.MuseGlimmerTextModel.forward
UPSTREAM_VLM_MODEL_FORWARD = modeling_muse_glimmer.MuseGlimmerModel.forward

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_SILU_MUL = GluCombine.silu()
_MAX_QK_HALF_DIM = 1024
_LORA_FIRST_MIN_ROWS = 4096
# Strided-out avoids copying gate+up weights (532 MiB at H=6656, M=19968), unlocking packed SwiGLU + 1-GEMM dW from 2k.
_FUSED_MLP_STACK_MIN_ROWS = 2048
_SWIGLU_LORA_FWD_MIN_ROWS = 2048
# At >= 1024 tokens (official 1024x1 SFT/GRPO and up), Pass-2 GEMM savings outweigh replay bookkeeping overhead;
# TP rowwise projections skip a full-hidden AllReduce in addition to the GEMM, matching the same 1024-token floor.
_MIN_PROJ_REPLAY_TOKENS = 2048
_MIN_TP_ROWWISE_REPLAY_TOKENS = 1024
_glimmer_replay_tls = threading.local()
_norm_src_tls = threading.local()
# Per-thread o_proj source handoff so uncheckpointed post_attention_sandwich drops saving o_proj_out [T, 6656].
_o_proj_src_tls = threading.local()
# Per-thread marker keeping CUDA-graph warmup and capture on identical non-recompute norm/linear paths.
_glimmer_graph_tls = threading.local()


def _is_glimmer_graph_active() -> bool:
    return bool(getattr(_glimmer_graph_tls, "active", False))


def _has_subtree_hooks(module: nn.Module) -> bool:
    return any(_has_any_hooks(sub) for sub in module.modules())


def _pop_norm_src(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool] | None:
    """Consume centered-RMSNorm ``(res_2d, norm_w, rstd, add_in_weight_dtype)`` from TLS if ``x`` matches."""
    nctx = getattr(_norm_src_tls, "ctx", None)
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
    _norm_src_tls.ctx = None
    return nctx["res_2d"], nctx["w"], nctx["rstd"], nctx["add_in_weight_dtype"]


_FLASH_EXPLICIT_KEYS = frozenset(("is_causal", "sliding_window", "dropout", "softmax_scale", "layer_idx", "head_mask"))
_DIRECT_FLASH_IMPLS = frozenset({"flash_attention_4", "flash_attention_3", "flash_attention_2"})
_PATCHED_ATTR = "_halo_muse_glimmer_patched"
_MODEL_FORWARD_ATTR = "_halo_muse_glimmer_model_forward"
_VLM_MODEL_FORWARD_ATTR = "_halo_muse_glimmer_vlm_model_forward"
_VLM_CLAMP_IDS_KWARG = "_halo_vlm_clamp_token_ids"
_NO_RNG_CKPT_ATTR = "_halo_muse_glimmer_no_rng_ckpt"
_CHAIN_PEAK_BYTES_ATTR = "_halo_muse_glimmer_chain_peak_bytes"
_ROTARY_CACHE_ATTR = "_halo_muse_glimmer_rotary_cache"
_INTER_LAYER_CHAIN_STEP2_MARGIN_BYTES = 8 * 1024**3
_INTER_LAYER_CHAIN_MIN_FREE_BYTES = 16 * 1024**3
_O_PROJ_RECOMP_MIN_TOKENS = 8192
_GLIMMER_CUDAGRAPH_MAX_TOKENS = 4096
_GLIMMER_CUDAGRAPH_MIN_FREE_BYTES = 20 * (1 << 30)

_zero_1_cache: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}
_glimmer_cudagraph_state: weakref.WeakKeyDictionary[nn.Module, dict] = weakref.WeakKeyDictionary()
# Per-thread (down_proj_id, is_reentrant, skip_fwd) for chained terminal MLP down_proj Pass-2 skip.
_terminal_mlp_tls = threading.local()
# Per-thread Pass-1 stash / Pass-2 replay spec for same-arity checkpoint replay across fused linear autograd functions.
_proj_replay_tls = threading.local()


def uses_muse_glimmer_kernels() -> bool:
    """Read per call, so a test or an A/B toggles without reinstalling."""
    return env_flag("HALO_MUSE_GLIMMER_KERNELS", True)


def _cached_zero_1(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if device.type == "cuda" and is_cuda_stream_capturing():
        return torch.zeros((1, 1), device=device, dtype=dtype)
    key = (device, dtype)
    z = _zero_1_cache.get(key)
    if z is None:
        z = torch.zeros((1, 1), device=device, dtype=dtype)
        _zero_1_cache[key] = z
    return z


@contextlib.contextmanager
def _scoped_proj_replay(spec: tuple | None):
    if spec is None:
        yield
        return
    prev = getattr(_proj_replay_tls, "spec", None)
    _proj_replay_tls.spec = spec
    try:
        yield
    finally:
        _proj_replay_tls.spec = prev


def _pop_proj_replay_spec() -> tuple | None:
    if torch.compiler.is_compiling():
        return None
    spec = getattr(_proj_replay_tls, "spec", None)
    if spec is not None:
        _proj_replay_tls.spec = None
    return spec


def _detach_replay_view(saved: torch.Tensor) -> torch.Tensor:
    out = saved.detach()
    if out.is_cuda:
        out.record_stream(torch.cuda.current_stream(out.device))
    return out.view_as(out)


def _resolved_out_dtype(x: torch.Tensor) -> torch.dtype:
    if x.is_cuda and torch.is_autocast_enabled(x.device.type):
        return torch.get_autocast_dtype(x.device.type)
    return x.dtype


def _zero_stub(device: torch.device, dtype: torch.dtype, shape: tuple[int, ...]) -> torch.Tensor:
    return _cached_zero_1(device, dtype).view(1).expand(shape)


def _try_replay_multi_proj(
    spec: tuple | None,
    kind: str,
    x: torch.Tensor,
    weights: tuple[torch.Tensor, ...],
) -> tuple[torch.Tensor, ...] | None:
    if spec is None or spec[0] != "replay":
        return None
    stash = spec[1]
    saved_outs = stash.get("outs") if stash.get("kind") == kind else None
    out_dtype = _resolved_out_dtype(x)
    if (
        saved_outs is None
        or len(saved_outs) != len(weights)
        or not all(
            o is None or (o.shape == (*x.shape[:-1], w.shape[0]) and o.dtype == out_dtype and o.device == x.device)
            for o, w in zip(saved_outs, weights, strict=True)
        )
    ):
        return None
    stash["used"] = True
    return tuple(
        _zero_stub(x.device, out_dtype, (*x.shape[:-1], w.shape[0])) if o is None else _detach_replay_view(o)
        for o, w in zip(saved_outs, weights, strict=True)
    )


def _stash_nbytes(stash: dict) -> int:
    total = 0
    for key in ("out", "h", "h_all"):
        t = stash.get(key)
        if isinstance(t, torch.Tensor):
            total += t.nbytes
    outs = stash.get("outs")
    if isinstance(outs, tuple):
        for t in outs:
            if isinstance(t, torch.Tensor):
                total += t.nbytes
    return total


def _is_plain_tensor(tensor: torch.Tensor) -> bool:
    return (
        type(tensor) in (torch.Tensor, nn.Parameter)
        and not hasattr(tensor, "_local_tensor")
        and type(tensor.data) is torch.Tensor
    )


def _is_fsdp_hook(hook) -> bool:
    owner = getattr(hook, "__self__", None)
    mod = (
        getattr(owner, "__module__", None)
        or getattr(hook, "__module__", None)
        or getattr(type(hook), "__module__", "")
    )
    return isinstance(mod, str) and mod.startswith(("torch.distributed.fsdp", "halo.distributed.fsdp"))


def _has_non_fsdp_hooks(module: nn.Module) -> bool:
    if not (
        module._forward_hooks or module._forward_pre_hooks or module._backward_hooks or module._backward_pre_hooks
    ):
        return False
    for table in (
        module._forward_hooks,
        module._forward_pre_hooks,
        module._backward_hooks,
        module._backward_pre_hooks,
    ):
        if not table:
            continue
        for hook in table.values():
            if not _is_fsdp_hook(hook):
                return True
    return False


def _has_any_hooks(module: nn.Module) -> bool:
    return bool(
        module._forward_hooks or module._forward_pre_hooks or module._backward_hooks or module._backward_pre_hooks
    )


def _resolve_lora_dtype(x: torch.Tensor, adapter_dtype: torch.dtype) -> torch.dtype:
    if x.is_cuda and torch.is_autocast_enabled("cuda"):
        ac = torch.get_autocast_dtype("cuda")
        if ac in (torch.bfloat16, torch.float16):
            return ac
    return adapter_dtype


def _supports_fp32_out_mm(device: torch.device, compute_dtype: torch.dtype, target_dtype: torch.dtype) -> bool:
    return (
        device.type == "cuda"
        and getattr(torch.version, "hip", None) is None
        and target_dtype == torch.float32
        and compute_dtype in (torch.bfloat16, torch.float16)
        and supports_flash_attention()
    )


def _extract_fusable_lora_proj(
    proj: nn.Module,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor, float] | None:
    """Return ``(base_w, base_b, lora_a, lora_b, scaling)`` when ``proj`` is a plain single-adapter frozen-base PEFT
    LoRA linear without dropout, DoRA, magnitude, or non-FSDP hooks."""
    if (
        type(proj) is nn.Linear
        or _has_non_fsdp_hooks(proj)
        or getattr(proj, "merged", False)
        or getattr(proj, "disable_adapters", False)
    ):
        return None
    if getattr(proj, "use_dora", None) and any(proj.use_dora.values()):
        return None
    if getattr(proj, "lora_magnitude_vector", None):
        return None
    adapters = getattr(proj, "active_adapters", None)
    if not adapters or len(adapters) != 1:
        return None
    name = adapters[0]
    base = getattr(proj, "base_layer", None)
    lora_a_map = getattr(proj, "lora_A", None)
    lora_b_map = getattr(proj, "lora_B", None)
    scaling_map = getattr(proj, "scaling", None)
    dropout_map = getattr(proj, "lora_dropout", None)
    if (
        type(base) is not nn.Linear
        or _has_non_fsdp_hooks(base)
        or not isinstance(lora_a_map, nn.ModuleDict)
        or not isinstance(lora_b_map, nn.ModuleDict)
        or name not in lora_a_map
        or name not in lora_b_map
        or not isinstance(scaling_map, dict)
        or name not in scaling_map
    ):
        return None
    if dropout_map is not None and name in dropout_map:
        drop = dropout_map[name]
        if not isinstance(drop, nn.Identity) and getattr(drop, "p", 1.0) > 0.0:
            return None
    a_mod = lora_a_map[name]
    b_mod = lora_b_map[name]
    if (
        type(a_mod) is not nn.Linear
        or type(b_mod) is not nn.Linear
        or a_mod.bias is not None
        or b_mod.bias is not None
        or _has_non_fsdp_hooks(a_mod)
        or _has_non_fsdp_hooks(b_mod)
    ):
        return None
    w_base, b_base = base.weight, base.bias
    if w_base.requires_grad or (b_base is not None and b_base.requires_grad):
        return None
    w_a, w_b = a_mod.weight, b_mod.weight
    if not (_is_plain_tensor(w_base) and _is_plain_tensor(w_a) and _is_plain_tensor(w_b)):
        return None
    if b_base is not None and not _is_plain_tensor(b_base):
        return None
    if w_a.dtype != w_b.dtype or w_a.dtype not in _SUPPORTED_DTYPES or w_base.dtype not in _SUPPORTED_DTYPES:
        return None
    return w_base, b_base, w_a, w_b, float(scaling_map[name])


def _can_alias_cat_dim0(*weights: torch.Tensor) -> bool:
    """Whether ``>= 2`` contiguous 2-D weights sit back-to-back in one storage so dim-0 cat is a zero-copy view."""
    if len(weights) < 2 or torch.compiler.is_compiling():
        return False
    w0 = weights[0]
    if not _is_plain_tensor(w0) or w0.numel() <= 0 or not w0.is_contiguous() or w0.ndim != 2:
        return False
    storage = w0.untyped_storage()
    storage_ptr = storage.data_ptr()
    in_dim = w0.shape[1]
    dtype = w0.dtype
    device = w0.device
    total_numel = w0.numel()
    expected_ptr = w0.data_ptr() + w0.nbytes
    for w in weights[1:]:
        if (
            not _is_plain_tensor(w)
            or w.numel() <= 0
            or not w.is_contiguous()
            or w.ndim != 2
            or w.shape[1] != in_dim
            or w.dtype != dtype
            or w.device != device
            or w.untyped_storage().data_ptr() != storage_ptr
            or w.data_ptr() != expected_ptr
        ):
            return False
        total_numel += w.numel()
        expected_ptr += w.nbytes
    return storage.nbytes() >= (w0.storage_offset() + total_numel) * w0.element_size()


def _try_alias_cat_dim0_no_grad(*weights: torch.Tensor) -> torch.Tensor | None:
    """Zero-copy dim-0 concatenation view under ``no_grad`` when 2-D weights sit back-to-back in FSDP2 storage."""
    if torch.is_grad_enabled() or not _can_alias_cat_dim0(*weights):
        return None
    w0 = weights[0]
    total_rows = sum(w.shape[0] for w in weights)
    out = torch.empty((0,), dtype=w0.dtype, device=w0.device)
    out.set_(w0.untyped_storage(), w0.storage_offset(), (total_rows, w0.shape[1]), (w0.shape[1], 1))
    return out


class _FusedStackedLinear(torch.autograd.Function):
    """Fused multi-output linear saving original weights rather than the concatenated buffer (FSDP2-reshard safe).
    Uses a zero-copy ``set_()`` view whenever weights sit back-to-back in FSDP2 storage."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, *weights: torch.Tensor) -> torch.Tensor:
        spec = _pop_proj_replay_spec()
        norm_src = _pop_norm_src(x) if torch.is_grad_enabled() else None
        ctx.has_norm_src = norm_src is not None
        ctx.x_shape = x.shape
        ctx.x_dtype = x.dtype
        if norm_src is not None:
            res_2d, norm_w, rstd, add_in_weight_dtype = norm_src
            ctx.add_in_weight_dtype = add_in_weight_dtype
            ctx.save_for_backward(res_2d, norm_w, rstd, *weights)
        else:
            ctx.save_for_backward(x, *weights)
        ctx.out_sizes = tuple(w.shape[0] for w in weights)
        if spec is not None and spec[0] == "replay":
            stash = spec[1]
            saved_out = stash.get("out") if stash.get("kind") == "stacked" else None
            out_dtype = _resolved_out_dtype(x)
            if (
                saved_out is not None
                and saved_out.shape == (*x.shape[:-1], sum(ctx.out_sizes))
                and saved_out.dtype == out_dtype
                and saved_out.device == x.device
            ):
                stash["used"] = True
                return _detach_replay_view(saved_out)
        w_cat = _try_alias_cat_dim0_no_grad(*weights)
        if w_cat is None:
            weights_bytes = sum(w.nbytes for w in weights)
            use_strided = (
                x.is_cuda
                and x.numel() > 0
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
                out_2d = x.new_empty((x_2d.shape[0], sum(ctx.out_sizes)))
                col = 0
                with torch.amp.autocast(x.device.type, enabled=False):
                    for w, size in zip(weights, ctx.out_sizes, strict=True):
                        torch.mm(x_2d, w.t(), out=out_2d[:, col : col + size])
                        col += size
                out = out_2d.view(*x.shape[:-1], sum(ctx.out_sizes))
            else:
                w_cat = torch.cat(weights, dim=0)
                out = F.linear(x, w_cat)
                del w_cat
        else:
            out = F.linear(x, w_cat)
            del w_cat
        if spec is not None and spec[0] == "stash":
            stash = spec[1]
            stash["kind"] = "stacked"
            stash["out"] = out.detach()
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        saved = ctx.saved_tensors
        if ctx.has_norm_src:
            res_2d, norm_w, rstd, *weights_list = saved
            weights = tuple(weights_list)
            x = None
        else:
            x, weights = saved[0], saved[1:]
            res_2d = norm_w = rstd = None
        if grad_out.dtype != ctx.x_dtype:
            grad_out = grad_out.to(ctx.x_dtype)
        dx: torch.Tensor | None = None
        go_2d = grad_out.reshape(-1, grad_out.shape[-1])
        if 0 in go_2d.stride():
            go_2d = go_2d.contiguous()
        if ctx.needs_input_grad[0] and weights:
            w_cat = _try_alias_cat_dim0_no_grad(*weights)
            if w_cat is not None:
                dx = torch.mm(go_2d, w_cat).view(ctx.x_shape)
                del w_cat
            else:
                # Compute dx via mm + in-place addmm_ over strided grad_out slices, avoiding a w_cat HBM copy.
                go_parts = go_2d.split(ctx.out_sizes, dim=-1)
                dx_2d = torch.mm(go_parts[0], weights[0])
                for go_i, w_i in zip(go_parts[1:], weights[1:], strict=True):
                    dx_2d.addmm_(go_i, w_i)
                dx = dx_2d.view(ctx.x_shape)
        needs_w = ctx.needs_input_grad[1:]
        if any(needs_w):
            if ctx.has_norm_src:
                x_2d = centered_rms_norm_scale_with_rstd(
                    res_2d, norm_w, rstd, add_in_weight_dtype=ctx.add_in_weight_dtype
                )
            else:
                assert x is not None
                x_2d = x.reshape(-1, x.shape[-1])
                if 0 in x_2d.stride():
                    x_2d = x_2d.contiguous()
            dw_cat = torch.mm(go_2d.T, x_2d)
            if ctx.has_norm_src:
                del x_2d
            dw_parts = dw_cat.split(ctx.out_sizes, dim=0)
            d_weights = tuple(part if req else None for part, req in zip(dw_parts, needs_w, strict=True))
        else:
            d_weights = (None,) * len(weights)
        return (dx, *d_weights)


class _FusedMultiProjLinear(torch.autograd.Function):
    """Multi-projection bias-free linear that zero-copy aliases any adjacent FSDP2-contiguous runs in forward and
    accumulates ``dx`` in place with ``mm`` + ``addmm_`` in backward (zero weight copies, zero ``AddBackward0``)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, *weights: torch.Tensor) -> tuple[torch.Tensor, ...]:
        spec = _pop_proj_replay_spec()
        norm_src = _pop_norm_src(x) if torch.is_grad_enabled() else None
        ctx.has_norm_src = norm_src is not None
        ctx.x_shape = x.shape
        ctx.x_dtype = x.dtype
        if norm_src is not None:
            res_2d, norm_w, rstd, add_in_weight_dtype = norm_src
            ctx.add_in_weight_dtype = add_in_weight_dtype
            ctx.save_for_backward(res_2d, norm_w, rstd, *weights)
        else:
            ctx.save_for_backward(x, *weights)
        replayed = _try_replay_multi_proj(spec, "multi", x, weights)
        if replayed is not None:
            return replayed
        outs: list[torch.Tensor] = []
        idx = 0
        n = len(weights)
        while idx < n:
            end = idx + 1
            while end < n and _can_alias_cat_dim0(*weights[idx : end + 1]):
                end += 1
            if end - idx > 1:
                run = weights[idx:end]
                w_cat = _try_alias_cat_dim0_no_grad(*run)
                if w_cat is not None:
                    packed = F.linear(x, w_cat)
                    del w_cat
                    outs.extend(packed.split(tuple(w.shape[0] for w in run), dim=-1))
                    idx = end
                    continue
            outs.append(F.linear(x, weights[idx]))
            idx += 1
        result = tuple(outs)
        if spec is not None and spec[0] == "stash":
            stash, stub_mask = spec[1], spec[2]
            stash["kind"] = "multi"
            stash["outs"] = tuple(None if m else o.detach() for m, o in zip(stub_mask, result, strict=True))
        return result

    @staticmethod
    @once_differentiable
    def backward(ctx, *grads: torch.Tensor | None):
        saved = ctx.saved_tensors
        if ctx.has_norm_src:
            res_2d, norm_w, rstd, *weights_list = saved
            weights = tuple(weights_list)
            x = None
        else:
            x, weights = saved[0], saved[1:]
            res_2d = norm_w = rstd = None
        needs_w_all = ctx.needs_input_grad[1:]
        x_2d: torch.Tensor | None = None
        if any(needs_w_all):
            if ctx.has_norm_src:
                x_2d = centered_rms_norm_scale_with_rstd(
                    res_2d, norm_w, rstd, add_in_weight_dtype=ctx.add_in_weight_dtype
                )
            else:
                assert x is not None
                x_2d = x.reshape(-1, x.shape[-1])
                if 0 in x_2d.stride():
                    x_2d = x_2d.contiguous()
        dx_2d: torch.Tensor | None = None
        needs_x = ctx.needs_input_grad[0]
        d_weights: list[torch.Tensor | None] = []
        for grad, w, needs_w in zip(grads, weights, needs_w_all, strict=True):
            if grad is None:
                d_weights.append(None)
                continue
            if grad.dtype != ctx.x_dtype:
                grad = grad.to(ctx.x_dtype)
            g_2d = grad.reshape(-1, w.shape[0])
            if 0 in g_2d.stride():
                g_2d = g_2d.contiguous()
            if needs_x:
                if dx_2d is None:
                    dx_2d = torch.mm(g_2d, w)
                else:
                    dx_2d.addmm_(g_2d, w)
            d_weights.append(torch.mm(g_2d.T, x_2d) if (needs_w and x_2d is not None) else None)
        if ctx.has_norm_src:
            del x_2d
        dx = dx_2d.view(ctx.x_shape) if dx_2d is not None else None
        return (dx, *d_weights)


# L2-spill floor before paying a non-aliased torch.cat weight copy; zero-copy FSDP2 aliasing always fuses.
_TINY_PAIR_CAT_MIN_X_BYTES = 32 * 1024 * 1024


def _try_fuse_tiny_pair_w(w0: torch.Tensor, w1: torch.Tensor, x_nbytes: int) -> torch.Tensor | None:
    """Return a contiguous ``[n0 + n1, in_dim]`` weight for adjacent tiny projections when fusing saves HBM traffic."""
    if (
        w0.ndim != 2
        or w1.ndim != 2
        or w0.shape[1] != w1.shape[1]
        or w0.dtype != w1.dtype
        or w0.device != w1.device
        or 4 * (w0.shape[0] + w1.shape[0]) > w0.shape[1]
    ):
        return None
    w_cat = _try_alias_cat_dim0_no_grad(w0, w1)
    if w_cat is not None:
        return w_cat
    if x_nbytes >= _TINY_PAIR_CAT_MIN_X_BYTES and x_nbytes >= 4 * (w0.nbytes + w1.nbytes):
        return torch.cat((w0, w1), dim=0)
    return None


def _project_contig_multi_fwd(x: torch.Tensor, weights: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
    """Run independent contiguous ``F.linear`` forwards, fusing adjacent tiny pairs (e.g. Glimmer ``k=256, v=256``)."""
    out_prefix = x.shape[:-1]
    x_2d = x.reshape(-1, x.shape[-1])
    x_nbytes = x_2d.nbytes
    outs: list[torch.Tensor] = []
    idx = 0
    n_w = len(weights)
    while idx < n_w:
        if idx + 1 < n_w:
            w0, w1 = weights[idx], weights[idx + 1]
            if w0.dtype == x_2d.dtype:
                w_cat = _try_fuse_tiny_pair_w(w0, w1, x_nbytes)
                if w_cat is not None:
                    out_pair = F.linear(x_2d, w_cat)
                    n0, n1 = w0.shape[0], w1.shape[0]
                    outs.append(out_pair[:, :n0].contiguous().view(*out_prefix, n0))
                    outs.append(out_pair[:, n0:].contiguous().view(*out_prefix, n1))
                    idx += 2
                    continue
        outs.append(F.linear(x, weights[idx]))
        idx += 1
    return tuple(outs)


class _FusedContigMultiProjLinear(torch.autograd.Function):
    """Non-stacking multi-projection linear: runs independent contiguous ``F.linear`` forwards (fusing tiny ``k/v``
    pairs while keeping every output contiguous) and fuses backward into one ``mm`` + ``addmm_`` chain + back-to-back
    ``dW`` GEMMs while ``x_2d`` stays L2-hot."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, *weights: torch.Tensor) -> tuple[torch.Tensor, ...]:
        spec = _pop_proj_replay_spec()
        norm_src = _pop_norm_src(x) if torch.is_grad_enabled() else None
        ctx.has_norm_src = norm_src is not None
        ctx.x_shape = x.shape
        ctx.x_dtype = x.dtype
        ctx.x_nbytes = x.nbytes
        if norm_src is not None:
            res_2d, norm_w, rstd, add_in_weight_dtype = norm_src
            ctx.add_in_weight_dtype = add_in_weight_dtype
            ctx.save_for_backward(res_2d, norm_w, rstd, *weights)
        else:
            ctx.save_for_backward(x, *weights)
        replayed = _try_replay_multi_proj(spec, "contig_multi", x, weights)
        if replayed is not None:
            return replayed
        result = _project_contig_multi_fwd(x, weights)
        if spec is not None and spec[0] == "stash":
            stash, stub_mask = spec[1], spec[2]
            stash["kind"] = "contig_multi"
            stash["outs"] = tuple(None if m else o.detach() for m, o in zip(stub_mask, result, strict=True))
        return result

    @staticmethod
    @once_differentiable
    def backward(ctx, *grads: torch.Tensor | None):
        saved = ctx.saved_tensors
        if ctx.has_norm_src:
            res_2d, norm_w, rstd, *weights_list = saved
            weights = tuple(weights_list)
            x = None
        else:
            x, weights = saved[0], saved[1:]
            res_2d = norm_w = rstd = None
        needs_x = ctx.needs_input_grad[0]
        needs_w_all = ctx.needs_input_grad[1:]
        n_w = len(weights)
        g_2ds: list[torch.Tensor | None] = [None] * n_w
        for idx, (grad, w) in enumerate(zip(grads, weights, strict=True)):
            if grad is None or not (needs_x or needs_w_all[idx]):
                continue
            if grad.dtype != ctx.x_dtype:
                grad = grad.to(ctx.x_dtype)
            g_2d = grad.reshape(-1, w.shape[0])
            if 0 in g_2d.stride():
                g_2d = g_2d.contiguous()
            g_2ds[idx] = g_2d

        x_2d: torch.Tensor | None = None
        if any(req and g is not None for req, g in zip(needs_w_all, g_2ds, strict=True)):
            if ctx.has_norm_src:
                x_2d = centered_rms_norm_scale_with_rstd(
                    res_2d, norm_w, rstd, add_in_weight_dtype=ctx.add_in_weight_dtype
                )
            else:
                assert x is not None
                x_2d = x.reshape(-1, x.shape[-1])
                if 0 in x_2d.stride():
                    x_2d = x_2d.contiguous()

        dx_2d: torch.Tensor | None = None
        d_weights: list[torch.Tensor | None] = [None] * n_w
        x_nbytes = ctx.x_nbytes
        idx = 0
        while idx < n_w:
            g0 = g_2ds[idx]
            if idx + 1 < n_w and g0 is not None and g_2ds[idx + 1] is not None:
                w0, w1 = weights[idx], weights[idx + 1]
                g1 = g_2ds[idx + 1]
                assert g1 is not None
                pair_small = (
                    w0.ndim == 2
                    and w1.ndim == 2
                    and w0.shape[1] == w1.shape[1]
                    and w0.dtype == w1.dtype == ctx.x_dtype
                    and 4 * (w0.shape[0] + w1.shape[0]) <= w0.shape[1]
                )
                w_cat = _try_fuse_tiny_pair_w(w0, w1, x_nbytes) if (pair_small and needs_x) else None
                fuse_dw = pair_small and needs_w_all[idx] and needs_w_all[idx + 1] and x_2d is not None
                if w_cat is not None or (fuse_dw and x_nbytes >= 2 * (g0.nbytes + g1.nbytes)):
                    g_pair = torch.cat((g0, g1), dim=1)
                    if needs_x:
                        if w_cat is not None:
                            if dx_2d is None:
                                dx_2d = torch.mm(g_pair, w_cat)
                            else:
                                dx_2d.addmm_(g_pair, w_cat)
                        else:
                            for g_i, w_i in ((g0, w0), (g1, w1)):
                                if dx_2d is None:
                                    dx_2d = torch.mm(g_i, w_i)
                                else:
                                    dx_2d.addmm_(g_i, w_i)
                    if fuse_dw:
                        assert x_2d is not None
                        dw_pair = torch.mm(g_pair.T, x_2d)
                        d_weights[idx], d_weights[idx + 1] = dw_pair.split((w0.shape[0], w1.shape[0]), dim=0)
                    else:
                        if needs_w_all[idx] and x_2d is not None:
                            d_weights[idx] = torch.mm(g0.T, x_2d)
                        if needs_w_all[idx + 1] and x_2d is not None:
                            d_weights[idx + 1] = torch.mm(g1.T, x_2d)
                    idx += 2
                    continue
            if g0 is not None:
                if needs_x:
                    if dx_2d is None:
                        dx_2d = torch.mm(g0, weights[idx])
                    else:
                        dx_2d.addmm_(g0, weights[idx])
                if needs_w_all[idx] and x_2d is not None:
                    d_weights[idx] = torch.mm(g0.T, x_2d)
            idx += 1
        if ctx.has_norm_src:
            del x_2d
        dx = dx_2d.view(ctx.x_shape) if dx_2d is not None else None
        return (dx, *d_weights)


class _FusedMultiProjLoRA(torch.autograd.Function):
    """Fused K-way linear + single-adapter LoRA (plus optional hook-free frozen sibling linears sharing ``x``) with one
    ``[sum(r), H]`` ``lora_A`` GEMM, write-only ``addmm_``, and direct FP32 Tensor-Core backward epilogues."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, scales: tuple[float, ...], n_frozen: int, *tensors: torch.Tensor):
        spec = _pop_proj_replay_spec()
        k = len(scales)
        base_w = tensors[:k]
        lora_a = tensors[k : 2 * k]
        lora_b = tensors[2 * k : 3 * k]
        frozen_w = tensors[3 * k : 3 * k + n_frozen]
        x_shape = x.shape
        x_2d = x.reshape(-1, x_shape[-1])
        a_param_dtype = lora_a[0].dtype
        compute_dtype = _resolve_lora_dtype(x, a_param_dtype)
        norm_src = _pop_norm_src(x) if (torch.is_grad_enabled() and compute_dtype == x.dtype) else None
        x_lora = x_2d if x_2d.dtype == compute_dtype else x_2d.to(compute_dtype)
        ranks = tuple(a.shape[0] for a in lora_a)
        out_prefix = x_shape[:-1]
        all_w = (*base_w, *frozen_w)
        if spec is not None and spec[0] == "replay":
            stash = spec[1]
            saved_h_all = stash.get("h_all") if stash.get("kind") == "multi_lora" else None
            saved_outs = stash.get("outs") if stash.get("kind") == "multi_lora" else None
            out_dtype = _resolved_out_dtype(x)
            if (
                saved_h_all is not None
                and saved_outs is not None
                and stash.get("k") == k
                and stash.get("n_frozen") == n_frozen
                and saved_h_all.shape == (x_2d.shape[0], sum(ranks))
                and saved_h_all.dtype == compute_dtype
                and saved_h_all.device == x.device
                and len(saved_outs) == len(all_w)
                and all(
                    o is None
                    or (o.shape == (*out_prefix, w.shape[0]) and o.dtype == out_dtype and o.device == x.device)
                    for o, w in zip(saved_outs, all_w, strict=True)
                )
            ):
                cur_stream = torch.cuda.current_stream(x.device) if x.is_cuda else None
                saved_a_cat = stash.get("a_cat")
                if (
                    saved_a_cat is not None
                    and saved_a_cat.shape == (sum(ranks), lora_a[0].shape[1])
                    and saved_a_cat.dtype == compute_dtype
                    and saved_a_cat.device == lora_a[0].device
                ):
                    a_cat = saved_a_cat.detach()
                    if cur_stream is not None:
                        a_cat.record_stream(cur_stream)
                elif a_param_dtype != compute_dtype:
                    a_cat = torch.empty((sum(ranks), lora_a[0].shape[1]), device=lora_a[0].device, dtype=compute_dtype)
                    torch.cat(lora_a, dim=0, out=a_cat)
                else:
                    a_cat = torch.cat(lora_a, dim=0)
                saved_b_cast = stash.get("b_cast")
                b_cast = []
                for idx_b, bw in enumerate(lora_b):
                    if bw.dtype == compute_dtype:
                        # Always bind live Pass-2 bw when no cast is needed (safe under FSDP2 reshard).
                        b_cast.append(bw)
                    elif (
                        saved_b_cast is not None
                        and idx_b < len(saved_b_cast)
                        and saved_b_cast[idx_b] is not None
                        and saved_b_cast[idx_b].shape == bw.shape
                        and saved_b_cast[idx_b].dtype == compute_dtype
                        and saved_b_cast[idx_b].device == bw.device
                    ):
                        bc = saved_b_cast[idx_b].detach()
                        if cur_stream is not None:
                            bc.record_stream(cur_stream)
                        b_cast.append(bc)
                    else:
                        b_cast.append(bw.to(compute_dtype))
                h_rep = saved_h_all.detach()
                if cur_stream is not None:
                    h_rep.record_stream(cur_stream)
                ctx.has_norm_src = norm_src is not None
                ctx.x_nbytes = x_lora.nbytes
                if norm_src is not None:
                    res_2d, norm_w, rstd, add_in_weight_dtype = norm_src
                    ctx.add_in_weight_dtype = add_in_weight_dtype
                    ctx.save_for_backward(res_2d, norm_w, rstd, h_rep, a_cat, *base_w, *b_cast, *frozen_w)
                else:
                    ctx.save_for_backward(x_lora, h_rep, a_cat, *base_w, *b_cast, *frozen_w)
                ctx.k = k
                ctx.n_frozen = n_frozen
                ctx.x_shape = x_shape
                ctx.x_dtype = x.dtype
                ctx.a_param_dtype = a_param_dtype
                ctx.compute_dtype = compute_dtype
                ctx.ranks = ranks
                ctx.scales = scales
                stash["used"] = True
                return tuple(
                    _zero_stub(x.device, out_dtype, (*out_prefix, w.shape[0])) if o is None else _detach_replay_view(o)
                    for o, w in zip(saved_outs, all_w, strict=True)
                )
        if a_param_dtype != compute_dtype:
            a_cat = torch.empty((sum(ranks), lora_a[0].shape[1]), device=lora_a[0].device, dtype=compute_dtype)
            torch.cat(lora_a, dim=0, out=a_cat)
        else:
            a_cat = torch.cat(lora_a, dim=0)
        h_all = F.linear(x_lora, a_cat)
        h_parts = h_all.split(ranks, dim=-1)

        outs: list[torch.Tensor] = []
        b_cast = [b_w if b_w.dtype == compute_dtype else b_w.to(compute_dtype) for b_w in lora_b]
        use_lora_first = x_2d.shape[0] >= _LORA_FIRST_MIN_ROWS
        zero_1 = _cached_zero_1(x_2d.device, x_2d.dtype) if use_lora_first else None
        x_nbytes = x_2d.nbytes
        idx = 0
        while idx < k:
            w_base, h_i, b_c, scale_i = base_w[idx], h_parts[idx], b_cast[idx], scales[idx]
            if (
                idx + 1 < k
                and use_lora_first
                and b_c.dtype == x_2d.dtype == w_base.dtype
                and b_cast[idx + 1].dtype == x_2d.dtype == base_w[idx + 1].dtype
            ):
                w_cat = _try_fuse_tiny_pair_w(w_base, base_w[idx + 1], x_nbytes)
                if w_cat is not None:
                    n0, n1 = w_base.shape[0], base_w[idx + 1].shape[0]
                    out_pair = x_2d.new_empty((x_2d.shape[0], n0 + n1))
                    if scale_i == 1.0:
                        torch.mm(h_i, b_c.t(), out=out_pair[:, :n0])
                    else:
                        torch.addmm(zero_1, h_i, b_c.t(), beta=0.0, alpha=scale_i, out=out_pair[:, :n0])
                    h_next, b_next, scale_next = h_parts[idx + 1], b_cast[idx + 1], scales[idx + 1]
                    if scale_next == 1.0:
                        torch.mm(h_next, b_next.t(), out=out_pair[:, n0:])
                    else:
                        torch.addmm(zero_1, h_next, b_next.t(), beta=0.0, alpha=scale_next, out=out_pair[:, n0:])
                    out_pair.addmm_(x_2d, w_cat.t())
                    outs.append(out_pair[:, :n0].contiguous().view(*out_prefix, n0))
                    outs.append(out_pair[:, n0:].contiguous().view(*out_prefix, n1))
                    idx += 2
                    continue
            if use_lora_first and b_c.dtype == x_2d.dtype == w_base.dtype:
                out_i = (
                    torch.mm(h_i, b_c.t())
                    if scale_i == 1.0
                    else torch.addmm(zero_1, h_i, b_c.t(), beta=0.0, alpha=scale_i)
                )
                out_i.addmm_(x_2d, w_base.t())
            else:
                out_i = F.linear(x_2d, w_base)
                if b_c.dtype == out_i.dtype:
                    out_i.addmm_(h_i, b_c.t(), beta=1.0, alpha=scale_i)
                else:
                    out_i = out_i + (F.linear(h_i, b_c) * scale_i).to(out_i.dtype)
            outs.append(out_i.view(*out_prefix, w_base.shape[0]))
            idx += 1
        f_idx = 0
        while f_idx < n_frozen:
            w_f = frozen_w[f_idx]
            if f_idx + 1 < n_frozen and w_f.dtype == x_2d.dtype == frozen_w[f_idx + 1].dtype:
                w_cat = _try_fuse_tiny_pair_w(w_f, frozen_w[f_idx + 1], x_nbytes)
                if w_cat is not None:
                    out_pair = F.linear(x_2d, w_cat)
                    n0, n1 = w_f.shape[0], frozen_w[f_idx + 1].shape[0]
                    outs.append(out_pair[:, :n0].contiguous().view(*out_prefix, n0))
                    outs.append(out_pair[:, n0:].contiguous().view(*out_prefix, n1))
                    f_idx += 2
                    continue
            x_f = x_2d if x_2d.dtype == w_f.dtype else x_2d.to(w_f.dtype)
            outs.append(F.linear(x_f, w_f).view(*out_prefix, w_f.shape[0]))
            f_idx += 1
        ctx.has_norm_src = norm_src is not None
        ctx.x_nbytes = x_lora.nbytes
        if norm_src is not None:
            res_2d, norm_w, rstd, add_in_weight_dtype = norm_src
            ctx.add_in_weight_dtype = add_in_weight_dtype
            del x_lora
            ctx.save_for_backward(res_2d, norm_w, rstd, h_all, a_cat, *base_w, *b_cast, *frozen_w)
        else:
            ctx.save_for_backward(x_lora, h_all, a_cat, *base_w, *b_cast, *frozen_w)
        ctx.k = k
        ctx.n_frozen = n_frozen
        ctx.x_shape = x_shape
        ctx.x_dtype = x.dtype
        ctx.a_param_dtype = a_param_dtype
        ctx.compute_dtype = compute_dtype
        ctx.ranks = ranks
        ctx.scales = scales
        result = tuple(outs)
        if spec is not None and spec[0] == "stash":
            stash, stub_mask = spec[1], spec[2]
            stash["kind"] = "multi_lora"
            stash["k"] = k
            stash["n_frozen"] = n_frozen
            stash["h_all"] = h_all.detach()
            stash["outs"] = tuple(None if m else o.detach() for m, o in zip(stub_mask, result, strict=True))
        return result

    @staticmethod
    @once_differentiable
    def backward(ctx, *raw_grads):
        k = ctx.k
        n_frozen = ctx.n_frozen
        saved = ctx.saved_tensors
        if ctx.has_norm_src:
            res_2d, norm_w, rstd, h_all, a_cat = saved[0], saved[1], saved[2], saved[3], saved[4]
            x_lora = None
            base_off = 5
        else:
            x_lora, h_all, a_cat = saved[0], saved[1], saved[2]
            res_2d = norm_w = rstd = None
            base_off = 3
        base_weights = saved[base_off : base_off + k]
        b_weights = saved[base_off + k : base_off + 2 * k]
        frozen_weights = saved[base_off + 2 * k : base_off + 2 * k + n_frozen]
        all_base_weights = (*base_weights, *frozen_weights)
        ranks = ctx.ranks
        scales = ctx.scales
        compute_dtype = ctx.compute_dtype
        a_param_dtype = ctx.a_param_dtype

        grads_2d = tuple(
            None if g is None else (g_2d.contiguous() if 0 in (g_2d := g.reshape(-1, w.shape[0])).stride() else g_2d)
            for g, w in zip(raw_grads, all_base_weights, strict=True)
        )
        grads_lora = tuple(
            None if g is None else (g if g.dtype == compute_dtype else g.to(compute_dtype)) for g in grads_2d[:k]
        )

        need_x = ctx.needs_input_grad[0]
        need_a = ctx.needs_input_grad[3 + k : 3 + 2 * k]
        need_b = ctx.needs_input_grad[3 + 2 * k : 3 + 3 * k]
        need_dh = need_x or any(need_a)
        h_parts = h_all.split(ranks, dim=-1)

        dh_cat = torch.empty_like(h_all) if need_dh else None
        d_bs: list[torch.Tensor | None] = [None] * k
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
                    d_b = (
                        torch.mm(g_lora.t(), h_i, out_dtype=torch.float32)
                        if scale_i == 1.0
                        else torch.addmm(zero_fp32, g_lora.t(), h_i, beta=0.0, alpha=scale_i, out_dtype=torch.float32)
                    )
                else:
                    d_b = (
                        torch.mm(g_lora.t(), h_i)
                        if scale_i == 1.0
                        else torch.addmm(zero_1, g_lora.t(), h_i, beta=0.0, alpha=scale_i)
                    )
                    if d_b.dtype != a_param_dtype:
                        d_b = d_b.to(a_param_dtype)
                d_bs[idx] = d_b

        d_as: list[torch.Tensor | None] = [None] * k
        if any(need_a) and dh_cat is not None:
            if ctx.has_norm_src:
                da_cat = centered_rms_norm_lora_da_bwd(
                    res_2d,
                    norm_w,
                    rstd,
                    dh_cat,
                    a_param_dtype=a_param_dtype,
                    add_in_weight_dtype=ctx.add_in_weight_dtype,
                )
            elif fp32_out:
                da_cat = torch.mm(dh_cat.t(), x_lora, out_dtype=torch.float32)
            else:
                da_cat = torch.mm(dh_cat.t(), x_lora)
                if da_cat.dtype != a_param_dtype:
                    da_cat = da_cat.to(a_param_dtype)
            for idx, (req, part) in enumerate(zip(need_a, da_cat.split(ranks, dim=0), strict=True)):
                if req:
                    d_as[idx] = part

        dx: torch.Tensor | None = None
        if need_x:
            x_dtype = ctx.x_dtype
            dx_2d: torch.Tensor | None = None
            x_nbytes = ctx.x_nbytes
            n_all = len(all_base_weights)
            if (
                dh_cat is not None
                and h_all.shape[0] >= _LORA_FIRST_MIN_ROWS
                and compute_dtype == x_dtype
                and all(w.dtype == compute_dtype for w in all_base_weights)
            ):
                dx_2d = torch.mm(dh_cat, a_cat)
                idx = 0
                while idx < n_all:
                    g0 = grads_2d[idx]
                    if idx + 1 < n_all and g0 is not None and grads_2d[idx + 1] is not None:
                        w_cat = _try_fuse_tiny_pair_w(all_base_weights[idx], all_base_weights[idx + 1], x_nbytes)
                        if w_cat is not None:
                            g1 = grads_2d[idx + 1]
                            assert g1 is not None
                            g0_c = g0 if g0.dtype == w_cat.dtype else g0.to(w_cat.dtype)
                            g1_c = g1 if g1.dtype == w_cat.dtype else g1.to(w_cat.dtype)
                            dx_2d.addmm_(torch.cat((g0_c, g1_c), dim=1), w_cat)
                            idx += 2
                            continue
                    if g0 is not None:
                        w_base = all_base_weights[idx]
                        g_c = g0 if g0.dtype == w_base.dtype else g0.to(w_base.dtype)
                        dx_2d.addmm_(g_c, w_base)
                    idx += 1
            else:
                idx = 0
                while idx < n_all:
                    g0 = grads_2d[idx]
                    if idx + 1 < n_all and g0 is not None and grads_2d[idx + 1] is not None:
                        w_cat = _try_fuse_tiny_pair_w(all_base_weights[idx], all_base_weights[idx + 1], x_nbytes)
                        if w_cat is not None:
                            g1 = grads_2d[idx + 1]
                            assert g1 is not None
                            g0_c = g0 if g0.dtype == w_cat.dtype else g0.to(w_cat.dtype)
                            g1_c = g1 if g1.dtype == w_cat.dtype else g1.to(w_cat.dtype)
                            g_pair = torch.cat((g0_c, g1_c), dim=1)
                            if dx_2d is None:
                                dx_2d = torch.mm(g_pair, w_cat)
                            elif w_cat.dtype == dx_2d.dtype:
                                dx_2d.addmm_(g_pair, w_cat)
                            else:
                                dx_2d = dx_2d + torch.mm(g_pair, w_cat).to(dx_2d.dtype)
                            idx += 2
                            continue
                    if g0 is not None:
                        w_base = all_base_weights[idx]
                        g_c = g0 if g0.dtype == w_base.dtype else g0.to(w_base.dtype)
                        if dx_2d is None:
                            dx_2d = torch.mm(g_c, w_base)
                        elif w_base.dtype == dx_2d.dtype:
                            dx_2d.addmm_(g_c, w_base)
                        else:
                            dx_2d = dx_2d + torch.mm(g_c, w_base).to(dx_2d.dtype)
                    idx += 1
                if dh_cat is not None:
                    if dx_2d is not None and compute_dtype == dx_2d.dtype:
                        dx_2d.addmm_(dh_cat, a_cat)
                    else:
                        dx_lora = torch.mm(dh_cat, a_cat)
                        if dx_lora.dtype != x_dtype:
                            dx_lora = dx_lora.to(x_dtype)
                        dx_2d = dx_lora if dx_2d is None else dx_2d + dx_lora
            if dx_2d is not None:
                if dx_2d.dtype != x_dtype:
                    dx_2d = dx_2d.to(x_dtype)
                dx = dx_2d.view(ctx.x_shape)
        return (dx, None, None, *((None,) * k), *d_as, *d_bs, *((None,) * n_frozen))


class _FusedSingleProjLoRA(torch.autograd.Function):
    """Fused single-projection linear + LoRA (``o_proj``, ``down_proj``) with in-place ``addmm_``, FP32 grad out, and
    optional ``skip_fwd`` to drop the discarded terminal forward GEMM during checkpoint recompute while keeping the
    exact same 5-tensor ``save_for_backward`` signature."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_base: torch.Tensor,
        w_a: torch.Tensor,
        w_b: torch.Tensor,
        scale: float,
        skip_fwd: bool = False,
    ) -> torch.Tensor:
        spec = _pop_proj_replay_spec()
        x_shape = x.shape
        x_2d = x.reshape(-1, x_shape[-1])
        a_param_dtype = w_a.dtype
        compute_dtype = _resolve_lora_dtype(x, a_param_dtype)
        x_lora = x_2d if x_2d.dtype == compute_dtype else x_2d.to(compute_dtype)
        a_c = w_a if w_a.dtype == compute_dtype else w_a.to(compute_dtype)
        b_c = w_b if w_b.dtype == compute_dtype else w_b.to(compute_dtype)
        if not skip_fwd and spec is not None and spec[0] == "replay":
            stash = spec[1]
            saved_h = stash.get("h") if stash.get("kind") == "single_lora" else None
            saved_out = stash.get("out") if stash.get("kind") == "single_lora" else None
            out_dtype = _resolved_out_dtype(x)
            if (
                saved_h is not None
                and saved_out is not None
                and saved_h.shape == (x_2d.shape[0], w_a.shape[0])
                and saved_h.dtype == compute_dtype
                and saved_h.device == x.device
                and saved_out.shape == (*x_shape[:-1], w_base.shape[0])
                and saved_out.dtype == out_dtype
                and saved_out.device == x.device
            ):
                h_rep = saved_h.detach()
                if h_rep.is_cuda:
                    h_rep.record_stream(torch.cuda.current_stream(h_rep.device))
                ctx.save_for_backward(x_lora, h_rep, a_c, w_base, b_c)
                ctx.x_shape = x_shape
                ctx.x_dtype = x.dtype
                ctx.a_param_dtype = a_param_dtype
                ctx.compute_dtype = compute_dtype
                ctx.scale = scale
                stash["used"] = True
                return _detach_replay_view(saved_out)
        h = F.linear(x_lora, a_c)
        ctx.save_for_backward(x_lora, h, a_c, w_base, b_c)
        ctx.x_shape = x_shape
        ctx.x_dtype = x.dtype
        ctx.a_param_dtype = a_param_dtype
        ctx.compute_dtype = compute_dtype
        ctx.scale = scale
        if skip_fwd:
            out_dtype = (
                torch.get_autocast_dtype(x.device.type)
                if (x.is_cuda and torch.is_autocast_enabled(x.device.type))
                else x.dtype
            )
            return torch.empty((*x_shape[:-1], w_base.shape[0]), dtype=out_dtype, device=x.device)
        if x_2d.shape[0] >= _LORA_FIRST_MIN_ROWS and b_c.dtype == x_2d.dtype == w_base.dtype:
            zero_1 = _cached_zero_1(x_2d.device, x_2d.dtype)
            out = torch.mm(h, b_c.t()) if scale == 1.0 else torch.addmm(zero_1, h, b_c.t(), beta=0.0, alpha=scale)
            out.addmm_(x_2d, w_base.t())
        else:
            out = F.linear(x_2d, w_base)
            if b_c.dtype == out.dtype:
                out.addmm_(h, b_c.t(), beta=1.0, alpha=scale)
            else:
                out = out + (F.linear(h, b_c) * scale).to(out.dtype)
        out_view = out.view(*x_shape[:-1], w_base.shape[0])
        if spec is not None and spec[0] == "stash":
            stash = spec[1]
            stash["kind"] = "single_lora"
            stash["h"] = h.detach()
            stash["out"] = out_view.detach()
        return out_view

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x_lora, h, a_c, w_base, b_c = ctx.saved_tensors
        compute_dtype = ctx.compute_dtype
        a_param_dtype = ctx.a_param_dtype
        scale = ctx.scale
        g_2d = grad_out.reshape(-1, w_base.shape[0])
        if 0 in g_2d.stride():
            g_2d = g_2d.contiguous()
        g_lora = g_2d if g_2d.dtype == compute_dtype else g_2d.to(compute_dtype)

        need_x, _, need_a, need_b = ctx.needs_input_grad[:4]
        fp32_out = _supports_fp32_out_mm(x_lora.device, compute_dtype, a_param_dtype)
        zero_1 = _cached_zero_1(x_lora.device, x_lora.dtype) if scale != 1.0 else None
        zero_fp32 = _cached_zero_1(x_lora.device, torch.float32) if (scale != 1.0 and fp32_out) else None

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
                    torch.mm(g_lora.t(), h)
                    if scale == 1.0
                    else torch.addmm(zero_1, g_lora.t(), h, beta=0.0, alpha=scale)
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

        dx = None
        if need_x:
            g_c = g_2d if g_2d.dtype == w_base.dtype else g_2d.to(w_base.dtype)
            if dh is not None and x_lora.shape[0] >= _LORA_FIRST_MIN_ROWS and compute_dtype == w_base.dtype:
                dx_2d = torch.mm(dh, a_c)
                dx_2d.addmm_(g_c, w_base)
            else:
                dx_2d = torch.mm(g_c, w_base)
                if dh is not None:
                    if compute_dtype == dx_2d.dtype:
                        dx_2d.addmm_(dh, a_c)
                    else:
                        dx_2d = dx_2d + torch.mm(dh, a_c).to(dx_2d.dtype)
            if dx_2d.dtype != ctx.x_dtype:
                dx_2d = dx_2d.to(ctx.x_dtype)
            dx = dx_2d.view(ctx.x_shape)
        if len(ctx.needs_input_grad) == 5:
            return dx, None, d_a, d_b, None
        return dx, None, d_a, d_b, None, None


class _FusedSwiGLUDownProjLoRA(torch.autograd.Function):
    """Unified ``down_proj(silu(gate) * up)`` with single-adapter frozen-base LoRA: fuses ``silu_mul + lora_A`` in
    forward at ``T >= 2048`` (and skips ``act`` allocation/writes completely when ``skip_fwd=True``), supports Pass-1->2
    replay, drops saving ``act [T, M]`` for backward, keeps ``g_c @ w_base`` as a pure ``beta=0`` cuBLAS GEMM, and
    fuses ``d_act_lora + d_a + silu_mul_bwd`` in one Triton pass."""

    @staticmethod
    def forward(
        ctx,
        gate: torch.Tensor,
        up: torch.Tensor,
        w_base: torch.Tensor,
        w_a: torch.Tensor,
        w_b: torch.Tensor,
        scale: float,
        skip_fwd: bool = False,
    ) -> torch.Tensor:
        replay_spec = _pop_proj_replay_spec()
        g_shape = gate.shape
        cols = g_shape[-1]
        a_param_dtype = w_a.dtype
        compute_dtype = _resolve_lora_dtype(gate, a_param_dtype)
        if gate.dtype != compute_dtype or up.dtype != compute_dtype:
            raise ValueError(
                f"_FusedSwiGLUDownProjLoRA requires gate/up dtype ({gate.dtype}/{up.dtype}) to match resolved "
                f"LoRA compute_dtype ({compute_dtype})"
            )
        g_2d = gate.reshape(-1, cols).contiguous()
        u_2d = up.reshape(-1, cols).contiguous()
        a_c = (w_a if w_a.dtype == compute_dtype else w_a.to(compute_dtype)).contiguous()
        b_c = w_b if w_b.dtype == compute_dtype else w_b.to(compute_dtype)
        ctx.g_shape = g_shape
        ctx.a_param_dtype = a_param_dtype
        ctx.compute_dtype = compute_dtype
        ctx.scale = scale
        if (
            not skip_fwd
            and replay_spec is not None
            and replay_spec[0] == "replay"
            and replay_spec[1].get("kind") == "swiglu_down_lora"
        ):
            stash = replay_spec[1]
            saved_h = stash.get("h")
            saved_out = stash.get("out")
            expected_out_shape = (*g_shape[:-1], w_base.shape[0])
            if (
                saved_h is not None
                and saved_out is not None
                and saved_h.shape == (g_2d.shape[0], a_c.shape[0])
                and saved_h.dtype == compute_dtype
                and saved_h.device == g_2d.device
                and saved_out.shape == expected_out_shape
                and saved_out.dtype == gate.dtype
                and saved_out.device == gate.device
            ):
                stash["used"] = True
                out_view = _detach_replay_view(saved_out)
                if g_2d.is_cuda:
                    saved_h.record_stream(torch.cuda.current_stream(g_2d.device))
                ctx.save_for_backward(g_2d, u_2d, saved_h, a_c, w_base, b_c)
                return out_view
        if skip_fwd:
            _, h = silu_mul_lora_a_fwd(g_2d, u_2d, a_c, write_act=False)
            ctx.save_for_backward(g_2d, u_2d, h, a_c, w_base, b_c)
            return torch.empty((*g_shape[:-1], w_base.shape[0]), dtype=gate.dtype, device=gate.device)
        if g_2d.shape[0] >= _SWIGLU_LORA_FWD_MIN_ROWS:
            act, h = silu_mul_lora_a_fwd(g_2d, u_2d, a_c, write_act=True)
        else:
            act = _SILU_MUL(g_2d, u_2d)
            h = F.linear(act, a_c)
            if h.dtype != compute_dtype:
                h = h.to(compute_dtype)
        if g_2d.shape[0] >= _LORA_FIRST_MIN_ROWS and b_c.dtype == act.dtype == w_base.dtype:
            zero_1 = _cached_zero_1(act.device, act.dtype)
            out = torch.mm(h, b_c.t()) if scale == 1.0 else torch.addmm(zero_1, h, b_c.t(), beta=0.0, alpha=scale)
            out.addmm_(act, w_base.t())
        else:
            out = F.linear(act, w_base)
            if b_c.dtype == out.dtype:
                out.addmm_(h, b_c.t(), beta=1.0, alpha=scale)
            else:
                out = out + (F.linear(h, b_c) * scale).to(out.dtype)
        out_view = out.view(*g_shape[:-1], w_base.shape[0])
        if replay_spec is not None and replay_spec[0] == "stash":
            stash = replay_spec[1]
            stash["kind"] = "swiglu_down_lora"
            stash["h"] = h.detach()
            stash["out"] = out_view.detach()
        ctx.save_for_backward(g_2d, u_2d, h, a_c, w_base, b_c)
        return out_view

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        g_2d, u_2d, h, a_c, w_base, b_c = ctx.saved_tensors
        compute_dtype = ctx.compute_dtype
        a_param_dtype = ctx.a_param_dtype
        scale = ctx.scale
        n_args = len(ctx.needs_input_grad)
        need_g, need_u, _, need_a, need_b = ctx.needs_input_grad[:5]
        if not (need_g or need_u or need_a or need_b):
            return (None,) * n_args

        go_2d = grad_out.reshape(-1, w_base.shape[0])
        if 0 in go_2d.stride():
            go_2d = go_2d.contiguous()
        go_lora = go_2d if go_2d.dtype == compute_dtype else go_2d.to(compute_dtype)

        fp32_out = _supports_fp32_out_mm(g_2d.device, compute_dtype, a_param_dtype)
        zero_1 = _cached_zero_1(g_2d.device, compute_dtype) if scale != 1.0 else None
        zero_fp32 = _cached_zero_1(g_2d.device, torch.float32) if (scale != 1.0 and fp32_out) else None

        d_b = None
        if need_b:
            if fp32_out:
                d_b = (
                    torch.mm(go_lora.t(), h, out_dtype=torch.float32)
                    if scale == 1.0
                    else torch.addmm(zero_fp32, go_lora.t(), h, beta=0.0, alpha=scale, out_dtype=torch.float32)
                )
            else:
                d_b = (
                    torch.mm(go_lora.t(), h)
                    if scale == 1.0
                    else torch.addmm(zero_1, go_lora.t(), h, beta=0.0, alpha=scale)
                )
                if d_b.dtype != a_param_dtype:
                    d_b = d_b.to(a_param_dtype)

        dg = du = d_a = None
        if need_g or need_u or need_a:
            dh = (
                torch.mm(go_lora, b_c) if scale == 1.0 else torch.addmm(zero_1, go_lora, b_c, beta=0.0, alpha=scale)
            ).contiguous()
            dact = None
            if need_g or need_u:
                go_c = go_2d if go_2d.dtype == w_base.dtype else go_2d.to(w_base.dtype)
                if go_c.shape[0] >= _LORA_FIRST_MIN_ROWS and compute_dtype == w_base.dtype:
                    dact = torch.mm(dh, a_c)
                    dact.addmm_(go_c, w_base)
                else:
                    dact = torch.mm(go_c, w_base)
                    if compute_dtype == dact.dtype:
                        dact.addmm_(dh, a_c)
                    else:
                        dact = dact + torch.mm(dh, a_c).to(dact.dtype)
            dg_2d, du_2d, d_a = silu_mul_bwd_lora(
                g_2d,
                u_2d,
                dact,
                dh,
                write_gate=need_g,
                write_up=need_u,
                write_a=need_a,
                a_param_dtype=a_param_dtype,
                rank=a_c.shape[0],
            )
            if dg_2d is not None:
                dg = dg_2d.view(ctx.g_shape)
            if du_2d is not None:
                du = du_2d.view(ctx.g_shape)
        if n_args == 6:
            return dg, du, None, d_a, d_b, None
        return dg, du, None, d_a, d_b, None, None


class _FusedSigmoidGateProjLoRA(torch.autograd.Function):
    """Unified ``o_proj(attn_out * sigmoid(gate_logits))`` with single-adapter frozen-base LoRA: fuses
    ``sigmoid_gate_mul + lora_A`` in forward, supports Pass-1->2 replay, drops saving both ``sig`` and ``gated``
    (``-64 MiB/layer`` at 4k), computes ``d_gated`` via cuBLAS, and fuses ``(dx, dgate, dA)`` in one Triton pass."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        gate: torch.Tensor,
        w_base: torch.Tensor,
        w_a: torch.Tensor,
        w_b: torch.Tensor,
        scale: float,
    ) -> torch.Tensor:
        replay_spec = _pop_proj_replay_spec()
        x_shape = x.shape
        cols = x_shape[-1]
        a_param_dtype = w_a.dtype
        compute_dtype = _resolve_lora_dtype(x, a_param_dtype)
        if x.dtype != compute_dtype or gate.dtype != compute_dtype:
            raise ValueError(
                f"_FusedSigmoidGateProjLoRA requires x/gate dtype ({x.dtype}/{gate.dtype}) to match resolved "
                f"LoRA compute_dtype ({compute_dtype})"
            )
        x_2d = x.reshape(-1, cols).contiguous()
        g_2d = gate.reshape(-1, cols).contiguous()
        a_c = (w_a if w_a.dtype == compute_dtype else w_a.to(compute_dtype)).contiguous()
        b_c = w_b if w_b.dtype == compute_dtype else w_b.to(compute_dtype)
        ctx.x_shape = x_shape
        ctx.a_param_dtype = a_param_dtype
        ctx.compute_dtype = compute_dtype
        ctx.scale = scale
        if (
            replay_spec is not None
            and replay_spec[0] == "replay"
            and replay_spec[1].get("kind") == "sigmoid_gate_lora"
        ):
            stash = replay_spec[1]
            saved_h = stash.get("h")
            saved_out = stash.get("out")
            expected_out_shape = (*x_shape[:-1], w_base.shape[0])
            if (
                saved_h is not None
                and saved_out is not None
                and saved_h.shape == (x_2d.shape[0], a_c.shape[0])
                and saved_h.dtype == compute_dtype
                and saved_h.device == x_2d.device
                and saved_out.shape == expected_out_shape
                and saved_out.dtype == x.dtype
                and saved_out.device == x.device
            ):
                stash["used"] = True
                out_view = _detach_replay_view(saved_out)
                if x_2d.is_cuda:
                    saved_h.record_stream(torch.cuda.current_stream(x_2d.device))
                ctx.save_for_backward(x_2d, g_2d, saved_h, a_c, w_base, b_c)
                return out_view
        if x_2d.shape[0] >= _SWIGLU_LORA_FWD_MIN_ROWS:
            gated, h = sigmoid_gate_mul_lora_a_fwd(x_2d, g_2d, a_c, write_gated=True)
        else:
            gated = x_2d * torch.sigmoid(g_2d)
            h = F.linear(gated, a_c)
            if h.dtype != compute_dtype:
                h = h.to(compute_dtype)
        if x_2d.shape[0] >= _LORA_FIRST_MIN_ROWS and b_c.dtype == gated.dtype == w_base.dtype:
            zero_1 = _cached_zero_1(gated.device, gated.dtype)
            out = torch.mm(h, b_c.t()) if scale == 1.0 else torch.addmm(zero_1, h, b_c.t(), beta=0.0, alpha=scale)
            out.addmm_(gated, w_base.t())
        else:
            out = F.linear(gated, w_base)
            if b_c.dtype == out.dtype:
                out.addmm_(h, b_c.t(), beta=1.0, alpha=scale)
            else:
                out = out + (F.linear(h, b_c) * scale).to(out.dtype)
        out_view = out.view(*x_shape[:-1], w_base.shape[0])
        if replay_spec is not None and replay_spec[0] == "stash":
            stash = replay_spec[1]
            stash["kind"] = "sigmoid_gate_lora"
            stash["h"] = h.detach()
            stash["out"] = out_view.detach()
        if (
            getattr(_o_proj_src_tls, "capture_active", False)
            and torch.is_grad_enabled()
            and (x.requires_grad or gate.requires_grad or w_a.requires_grad or w_b.requires_grad)
        ):
            _o_proj_src_tls.entry = {
                "kind": "sigmoid_gate_lora",
                "out_ptr": out_view.data_ptr(),
                "out_ver": out_view._version,
                "out_shape": out_view.shape,
                "out_dtype": out_view.dtype,
                "attn_x_2d": x_2d,
                "attn_g_2d": g_2d,
                "w_base": w_base,
                "h": h,
                "b_c": b_c,
                "scale": scale,
            }
        ctx.save_for_backward(x_2d, g_2d, h, a_c, w_base, b_c)
        return out_view

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, g_2d, h, a_c, w_base, b_c = ctx.saved_tensors
        compute_dtype = ctx.compute_dtype
        a_param_dtype = ctx.a_param_dtype
        scale = ctx.scale
        need_x, need_g, _, need_a, need_b = ctx.needs_input_grad[:5]
        if not (need_x or need_g or need_a or need_b):
            return None, None, None, None, None, None

        go_2d = grad_out.reshape(-1, w_base.shape[0])
        if 0 in go_2d.stride():
            go_2d = go_2d.contiguous()
        go_lora = go_2d if go_2d.dtype == compute_dtype else go_2d.to(compute_dtype)

        fp32_out = _supports_fp32_out_mm(x_2d.device, compute_dtype, a_param_dtype)
        zero_1 = _cached_zero_1(x_2d.device, compute_dtype) if scale != 1.0 else None
        zero_fp32 = _cached_zero_1(x_2d.device, torch.float32) if (scale != 1.0 and fp32_out) else None

        d_b = None
        if need_b:
            if fp32_out:
                d_b = (
                    torch.mm(go_lora.t(), h, out_dtype=torch.float32)
                    if scale == 1.0
                    else torch.addmm(zero_fp32, go_lora.t(), h, beta=0.0, alpha=scale, out_dtype=torch.float32)
                )
            else:
                d_b = (
                    torch.mm(go_lora.t(), h)
                    if scale == 1.0
                    else torch.addmm(zero_1, go_lora.t(), h, beta=0.0, alpha=scale)
                )
                if d_b.dtype != a_param_dtype:
                    d_b = d_b.to(a_param_dtype)

        dx = dg = d_a = None
        if need_x or need_g or need_a:
            dh = (
                torch.mm(go_lora, b_c) if scale == 1.0 else torch.addmm(zero_1, go_lora, b_c, beta=0.0, alpha=scale)
            ).contiguous()
            dgated = None
            if need_x or need_g:
                go_c = go_2d if go_2d.dtype == w_base.dtype else go_2d.to(w_base.dtype)
                if go_c.shape[0] >= _LORA_FIRST_MIN_ROWS and compute_dtype == w_base.dtype:
                    dgated = torch.mm(dh, a_c)
                    dgated.addmm_(go_c, w_base)
                else:
                    dgated = torch.mm(go_c, w_base)
                    if compute_dtype == dgated.dtype:
                        dgated.addmm_(dh, a_c)
                    else:
                        dgated = dgated + torch.mm(dh, a_c).to(dgated.dtype)
            dx_2d, dg_2d, d_a = sigmoid_gate_mul_bwd_lora(
                x_2d,
                g_2d,
                dgated,
                dh,
                write_x=need_x,
                write_gate=need_g,
                write_a=need_a,
                a_param_dtype=a_param_dtype,
                rank=a_c.shape[0],
            )
            if dx_2d is not None:
                dx = dx_2d.view(ctx.x_shape)
            if dg_2d is not None:
                dg = dg_2d.view(ctx.x_shape)
        return dx, dg, None, d_a, d_b, None


def _can_use_glimmer_replay(
    scope, module: nn.Module, n_tokens: int, *, min_tokens: int = _MIN_PROJ_REPLAY_TOKENS
) -> bool:
    return (
        n_tokens >= min_tokens
        and uses_direct_flash_replay()
        and scope is not None
        and scope.grad_enabled
        and not torch.compiler.is_compiling()
        and not torch.is_inference_mode_enabled()
        and not is_cuda_stream_capturing()
        and has_only_chaining_safe_hooks(module)
    )


def _commit_stash_to_slot(
    slot: dict, key: str, stash: dict, device: torch.device, *, reserve_margin_bytes: int = 0
) -> None:
    """Reserve exact replay bytes AFTER computing candidate tensors so failed/ineligible paths never acquire+release."""
    if "kind" not in stash:
        return
    nbytes = _stash_nbytes(stash)
    if nbytes <= 0:
        return
    lease = reserve_recompute_replay_bytes(device, nbytes, reserve_margin_bytes=reserve_margin_bytes)
    if lease is not None:
        slot[key] = (stash, lease)


def _is_tp_rowwise_linear(proj: nn.Module) -> bool:
    """O(1) symmetric check (Pass 1 & Pass 2) for a rowwise ``local_linears`` TP wrapper."""
    fn = getattr(vars(proj).get("forward"), "__func__", None)
    return (
        fn is not None
        and getattr(fn, "__module__", "") == "halo.distributed.tensor_parallel.local_linears"
        and getattr(fn, "__name__", "") == "forward"
        and getattr(proj, TP_OUTPUT_SHARD_SIZE_ATTR, 1) <= 1
    )


def _extract_tp_rowwise_probe(proj: nn.Module) -> tuple[object, object] | None:
    """Inspect a rowwise TP linear before FSDP2 unsharding (1-D ``(tp,)`` or 2-D ``(dp, tp)`` DTensor) and return
    ``(dist_mod, tp_group)`` for rank-uniform step-level replay/chain agreement."""
    if type(proj) is not nn.Linear or proj.bias is not None or _has_any_hooks(proj):
        return None
    fwd = vars(proj).get("forward")
    fn = getattr(fwd, "__func__", None)
    if (
        fn is None
        or getattr(fn, "__module__", "") != "halo.distributed.tensor_parallel.local_linears"
        or getattr(fn, "__name__", "") != "forward"
    ):
        return None
    dist_mod = fn.__globals__.get("dist")
    if dist_mod is None or not hasattr(dist_mod, "all_reduce") or not hasattr(dist_mod, "ReduceOp"):
        return None
    w = proj.weight
    w_mesh = getattr(w, "device_mesh", None)
    placements = getattr(w, "placements", None)
    if (
        not hasattr(w, "_local_tensor")
        or not hasattr(w, "to_local")
        or not w.is_cuda
        or w_mesh is None
        or placements is None
    ):
        return None
    if w_mesh.ndim == 1:
        if len(placements) != 1 or type(placements[0]).__name__ != "Shard" or getattr(placements[0], "dim", None) != 1:
            return None
        if w_mesh.size() <= 1:
            return None
        return dist_mod, w_mesh.get_group()
    dim_names = getattr(w_mesh, "mesh_dim_names", None)
    if dim_names is None or "tp" not in dim_names:
        return None
    tp_idx = dim_names.index("tp")
    if (
        tp_idx >= len(placements)
        or type(placements[tp_idx]).__name__ != "Shard"
        or getattr(placements[tp_idx], "dim", None) != 1
    ):
        return None
    tp_mesh = w_mesh["tp"]
    if tp_mesh.size() <= 1:
        return None
    return dist_mod, tp_mesh.get_group()


def _extract_tp_rowwise(x: torch.Tensor, proj: nn.Module) -> tuple[object, object, torch.Tensor] | None:
    """When ``proj`` is a bias-free, hook-free, unsplit rowwise TP linear installed by ``local_linears`` on a 1-D TP
    mesh (already FSDP2-unsharded), return ``(dist_mod, tp_group, local_weight)``."""
    if not x.is_cuda or torch.is_autocast_enabled("cuda") or torch.compiler.is_compiling():
        return None
    if type(proj) is not nn.Linear or proj.bias is not None or _has_any_hooks(proj):
        return None
    fwd = vars(proj).get("forward")
    fn = getattr(fwd, "__func__", None)
    if (
        fn is None
        or getattr(fn, "__module__", "") != "halo.distributed.tensor_parallel.local_linears"
        or getattr(fn, "__name__", "") != "forward"
    ):
        return None
    dist_mod = fn.__globals__.get("dist")
    if dist_mod is None or not hasattr(dist_mod, "all_reduce"):
        return None
    w = proj.weight
    w_mesh = getattr(w, "device_mesh", None)
    placements = getattr(w, "placements", None)
    if (
        not hasattr(w, "_local_tensor")
        or not hasattr(w, "to_local")
        or not w.is_cuda
        or w_mesh is None
        or w_mesh.ndim != 1
        or w_mesh.size() <= 1
        or placements is None
        or len(placements) != 1
        or type(placements[0]).__name__ != "Shard"
        or getattr(placements[0], "dim", None) != 1
        or w.dtype != x.dtype
    ):
        return None
    w_local = w.to_local()
    # Reject rowwise_split_input (whose input width is world * w_local.shape[1]).
    if x.shape[-1] != w_local.shape[1]:
        return None
    return dist_mod, w_mesh.get_group(), w_local


class _FusedTPRowwiseLinear(torch.autograd.Function):
    """Same-arity bias-free rowwise TP linear for non-reentrant and reentrant checkpoint recompute: Pass 1 runs local
    ``F.linear`` + TP ``all_reduce``, while Pass 2 replays Pass-1's post-AllReduce output or skips the discarded
    terminal output — saving the identical ``(x, w_local)`` pair in both passes (backward of SUM is identity)."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_local: torch.Tensor,
        dist_mod,
        tp_group,
        replay_out: torch.Tensor | None,
        skip_fwd: bool,
    ) -> torch.Tensor:
        ctx.save_for_backward(x, w_local)
        if skip_fwd:
            return torch.empty((*x.shape[:-1], w_local.shape[0]), dtype=x.dtype, device=x.device)
        if replay_out is not None:
            return _detach_replay_view(replay_out)
        with torch.amp.autocast(x.device.type, enabled=False):
            out = F.linear(x, w_local)
        dist_mod.all_reduce(out, group=tp_group)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        dx, dw = SkipFwdLinear.backward(ctx, grad_out)
        return dx, dw, None, None, None, None


def _project_single_lora(
    proj: nn.Module,
    x: torch.Tensor,
    *,
    skip_fwd: bool = False,
    replay_spec: tuple | None = None,
) -> torch.Tensor:
    if not x.is_cuda or x.numel() == 0:
        return proj(x)
    info = _extract_fusable_lora_proj(proj)
    if info is None or info[1] is not None:
        return proj(x)
    w_base, _, w_a, w_b, scale = info
    if not torch.is_grad_enabled():
        x_shape = x.shape
        x_2d = x.reshape(-1, x_shape[-1])
        compute_dtype = _resolve_lora_dtype(x, w_a.dtype)
        x_lora = x_2d if x_2d.dtype == compute_dtype else x_2d.to(compute_dtype)
        a_c = w_a if w_a.dtype == compute_dtype else w_a.to(compute_dtype)
        b_c = w_b if w_b.dtype == compute_dtype else w_b.to(compute_dtype)
        h = F.linear(x_lora, a_c)
        if x_2d.shape[0] >= _LORA_FIRST_MIN_ROWS and b_c.dtype == x_2d.dtype == w_base.dtype:
            zero_1 = _cached_zero_1(x_2d.device, x_2d.dtype)
            out = torch.mm(h, b_c.t()) if scale == 1.0 else torch.addmm(zero_1, h, b_c.t(), beta=0.0, alpha=scale)
            out.addmm_(x_2d, w_base.t())
        else:
            out = F.linear(x_2d, w_base)
            if b_c.dtype == out.dtype:
                out.addmm_(h, b_c.t(), beta=1.0, alpha=scale)
            else:
                out = out + (F.linear(h, b_c) * scale).to(out.dtype)
        out_view = out.view(*x_shape[:-1], w_base.shape[0])
        if not skip_fwd and replay_spec is not None and replay_spec[0] == "stash":
            stash = replay_spec[1]
            stash["kind"] = "single_lora"
            stash["h"] = h.detach()
            stash["out"] = out_view.detach()
        return out_view
    with _scoped_proj_replay(replay_spec):
        return _FusedSingleProjLoRA.apply(x, w_base, w_a, w_b, scale, skip_fwd)


def _project_single_with_replay(
    proj: nn.Module,
    x: torch.Tensor,
    *,
    scope,
    slot: dict | None,
    slot_key: str,
    reserve_margin_bytes: int = 0,
) -> torch.Tensor:
    """Dispatch a single projection (``o_proj`` or unchained ``down_proj``) with budgeted Pass-1->Pass-2 replay for
    PEFT LoRA, plain ``nn.Linear``, and rank-uniform rowwise TP ``nn.Linear`` (non-reentrant and reentrant GC)."""
    info = _extract_fusable_lora_proj(proj) if (x.is_cuda and x.numel() > 0) else None
    is_lora = info is not None and info[1] is None
    if slot is None or scope is None:
        if is_lora:
            return _project_single_lora(proj, x)
        return proj(x)
    tp_row = None if is_lora else _extract_tp_rowwise(x, proj)
    if tp_row is not None:
        dist_mod, tp_group, w_local = tp_row
        if not scope.is_recompute:
            out = _FusedTPRowwiseLinear.apply(x, w_local, dist_mod, tp_group, None, False)
            step_state = getattr(_glimmer_replay_tls, "state", None)
            tp_leases = step_state["tp_leases"] if step_state is not None else None
            can_stash_tp = (
                tp_leases is not None
                and len(tp_leases) > 0
                and out.shape == (*x.shape[:-1], w_local.shape[0])
                and (scope.is_reentrant or x.requires_grad or proj.weight.requires_grad)
            )
            if can_stash_tp:
                tp_lease = tp_leases.pop()
                slot[slot_key] = ({"kind": "tp_rowwise", "out": out.detach()}, tp_lease)
            return out
        entry = slot.pop(slot_key, None)
        saved_out = None
        if entry is not None:
            stash, lease = entry
            lease.release()
            if (
                stash.get("kind") == "tp_rowwise"
                and torch.is_grad_enabled()
                and (x.requires_grad or proj.weight.requires_grad)
            ):
                cand = stash.get("out")
                if (
                    cand is not None
                    and cand.shape == (*x.shape[:-1], w_local.shape[0])
                    and cand.dtype == x.dtype
                    and cand.device == x.device
                ):
                    saved_out = cand
        return _FusedTPRowwiseLinear.apply(x, w_local, dist_mod, tp_group, saved_out, False)
    if not scope.is_recompute:
        if is_lora and info is not None:
            can_stash = scope.is_reentrant or x.requires_grad or info[2].requires_grad or info[3].requires_grad
            stash: dict = {}
            out = _project_single_lora(proj, x, replay_spec=("stash", stash) if can_stash else None)
            if can_stash:
                _commit_stash_to_slot(slot, slot_key, stash, x.device, reserve_margin_bytes=reserve_margin_bytes)
            return out
        out = proj(x) if scope.is_reentrant else linear_or_replay_non_reentrant(proj, x, replay_out=None)
        can_stash_plain = (
            is_plain_replay_linear(proj, x)
            and out.shape == (*x.shape[:-1], proj.weight.shape[0])
            and (scope.is_reentrant or x.requires_grad or proj.weight.requires_grad)
        )
        if can_stash_plain:
            _commit_stash_to_slot(
                slot,
                slot_key,
                {"kind": "plain", "out": out.detach()},
                x.device,
                reserve_margin_bytes=reserve_margin_bytes,
            )
        return out
    entry = slot.pop(slot_key, None)
    stash = None
    if entry is not None:
        stash, lease = entry
        lease.release()
    if is_lora:
        spec = ("replay", stash) if (stash is not None and torch.is_grad_enabled()) else None
        return _project_single_lora(proj, x, replay_spec=spec)
    saved_out = None
    if (
        stash is not None
        and stash.get("kind") == "plain"
        and torch.is_grad_enabled()
        and is_plain_replay_linear(proj, x)
    ):
        cand = stash.get("out")
        if (
            cand is not None
            and cand.shape == (*x.shape[:-1], proj.weight.shape[0])
            and cand.dtype == _resolved_out_dtype(x)
            and cand.device == x.device
        ):
            saved_out = cand
    if not scope.is_reentrant:
        return linear_or_replay_non_reentrant(proj, x, replay_out=saved_out)
    if saved_out is not None and (x.requires_grad or proj.weight.requires_grad):
        return ReplayLinear.apply(x, proj.weight, saved_out)
    return proj(x)


def _can_fuse_gate_proj_lora(
    proj: nn.Module, x: torch.Tensor, gate: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float] | None:
    """Return ``(w_base, w_a, w_b, scale)`` when ``proj`` is a bias-free single-adapter frozen-base LoRA eligible
    for :class:`_FusedSwiGLUDownProjLoRA` or :class:`_FusedSigmoidGateProjLoRA`."""
    if (
        not x.is_cuda
        or x.numel() == 0
        or x.shape != gate.shape
        or x.dtype != gate.dtype
        or torch.is_anomaly_enabled()
        or torch.compiler.is_compiling()
    ):
        return None
    info = _extract_fusable_lora_proj(proj)
    if info is None or info[1] is not None:
        return None
    w_base, _, w_a, w_b, scale = info
    cols = x.shape[-1]
    rank = w_a.shape[0]
    if cols <= 0 or cols % SWIGLU_LORA_K_ALIGN != 0 or rank < 1 or rank > MAX_SWIGLU_LORA_RANK:
        return None
    if x.dtype != _resolve_lora_dtype(x, w_a.dtype):
        return None
    return w_base, w_a, w_b, scale


def _project_sigmoid_gate_lora(
    proj: nn.Module,
    x: torch.Tensor,
    gate: torch.Tensor,
    *,
    scope,
    slot: dict | None,
    slot_key: str,
    reserve_margin_bytes: int = 0,
) -> torch.Tensor | None:
    """Run :class:`_FusedSigmoidGateProjLoRA` with optional Pass-1->2 replay, returning ``None`` if ineligible."""
    fused = _can_fuse_gate_proj_lora(proj, x, gate)
    if fused is None:
        return None
    w_base, w_a, w_b, scale = fused
    if not torch.is_grad_enabled():
        x_shape = x.shape
        cols = x_shape[-1]
        x_2d = x.reshape(-1, cols).contiguous()
        g_2d = gate.reshape(-1, cols).contiguous()
        compute_dtype = x.dtype
        a_c = (w_a if w_a.dtype == compute_dtype else w_a.to(compute_dtype)).contiguous()
        b_c = w_b if w_b.dtype == compute_dtype else w_b.to(compute_dtype)
        if x_2d.shape[0] >= _SWIGLU_LORA_FWD_MIN_ROWS:
            gated, h = sigmoid_gate_mul_lora_a_fwd(x_2d, g_2d, a_c, write_gated=True)
        else:
            gated = x_2d * torch.sigmoid(g_2d)
            h = F.linear(gated, a_c)
        if x_2d.shape[0] >= _LORA_FIRST_MIN_ROWS and b_c.dtype == gated.dtype == w_base.dtype:
            zero_1 = _cached_zero_1(gated.device, gated.dtype)
            out = torch.mm(h, b_c.t()) if scale == 1.0 else torch.addmm(zero_1, h, b_c.t(), beta=0.0, alpha=scale)
            out.addmm_(gated, w_base.t())
        else:
            out = F.linear(gated, w_base)
            if b_c.dtype == out.dtype:
                out.addmm_(h, b_c.t(), beta=1.0, alpha=scale)
            else:
                out = out + (F.linear(h, b_c) * scale).to(out.dtype)
        out_view = out.view(*x_shape[:-1], w_base.shape[0])
        if slot is not None and scope is not None and not scope.is_recompute and scope.is_reentrant:
            _commit_stash_to_slot(
                slot,
                slot_key,
                {"kind": "sigmoid_gate_lora", "h": h.detach(), "out": out_view.detach()},
                x.device,
                reserve_margin_bytes=reserve_margin_bytes,
            )
        return out_view
    if slot is None or scope is None:
        return _FusedSigmoidGateProjLoRA.apply(x, gate, w_base, w_a, w_b, scale)
    if not scope.is_recompute:
        can_stash = (
            scope.is_reentrant or x.requires_grad or gate.requires_grad or w_a.requires_grad or w_b.requires_grad
        )
        stash: dict = {}
        with _scoped_proj_replay(("stash", stash) if can_stash else None):
            out = _FusedSigmoidGateProjLoRA.apply(x, gate, w_base, w_a, w_b, scale)
        if can_stash:
            _commit_stash_to_slot(slot, slot_key, stash, x.device, reserve_margin_bytes=reserve_margin_bytes)
        return out
    entry = slot.pop(slot_key, None)
    stash = None
    if entry is not None:
        stash, lease = entry
        lease.release()
    spec = ("replay", stash) if stash is not None else None
    with _scoped_proj_replay(spec):
        return _FusedSigmoidGateProjLoRA.apply(x, gate, w_base, w_a, w_b, scale)


_SWIGLU_FULL_BWD_CHUNK_ROWS = 16384


class _FusedSwiGLUDownProjFull(torch.autograd.Function):
    """Unified ``down_proj(silu(gate) * up)`` for Full-SFT and TP rowwise ``down_proj``: drops saving ``act [T, M]``
    (-156 MiB/layer at 4k), skips BOTH ``silu_mul`` and ``down_proj`` GEMM when ``skip_fwd=True``, keeps identical
    2-tensor ``(packed_2d, w_local)`` arity across non-reentrant Pass 1 and Pass 2, and chunks backward at >=32k rows."""

    @staticmethod
    def forward(
        ctx,
        packed_gu: torch.Tensor,
        w_local: torch.Tensor,
        dist_mod,
        tp_group,
        replay_out: torch.Tensor | None,
        skip_fwd: bool,
    ) -> torch.Tensor:
        packed_shape = packed_gu.shape
        packed_2d = packed_gu.reshape(-1, packed_shape[-1]).contiguous()
        ctx.save_for_backward(packed_2d, w_local)
        ctx.packed_shape = packed_shape
        ctx.w_dtype = w_local.dtype
        out_shape = (*packed_shape[:-1], w_local.shape[0])
        if skip_fwd:
            return torch.empty(out_shape, dtype=packed_gu.dtype, device=packed_gu.device)
        if replay_out is not None:
            return _detach_replay_view(replay_out)
        with torch.no_grad():
            act = _SILU_MUL.packed(packed_2d)
            with torch.amp.autocast(packed_2d.device.type, enabled=False):
                w_c = w_local if w_local.dtype == act.dtype else w_local.to(act.dtype)
                out = torch.mm(act, w_c.t()).view(out_shape)
            del act
            if dist_mod is not None and tp_group is not None:
                dist_mod.all_reduce(out, group=tp_group)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        packed_2d, w_local = ctx.saved_tensors
        need_p, need_w = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        if not (need_p or need_w):
            return None, None, None, None, None, None
        n_rows = packed_2d.shape[0]
        go_2d = grad_out.reshape(-1, w_local.shape[0])
        if 0 in go_2d.stride():
            go_2d = go_2d.contiguous()
        w_c = w_local if w_local.dtype == packed_2d.dtype else w_local.to(packed_2d.dtype)
        go_c = go_2d if go_2d.dtype == packed_2d.dtype else go_2d.to(packed_2d.dtype)
        fp32_out = _supports_fp32_out_mm(packed_2d.device, packed_2d.dtype, ctx.w_dtype)

        if n_rows >= 2 * _SWIGLU_FULL_BWD_CHUNK_ROWS:
            dpacked_2d = torch.empty_like(packed_2d) if need_p else None
            dw = torch.zeros(w_local.shape, device=packed_2d.device, dtype=ctx.w_dtype) if need_w else None
            with torch.amp.autocast(packed_2d.device.type, enabled=False):
                for r0 in range(0, n_rows, _SWIGLU_FULL_BWD_CHUNK_ROWS):
                    r1 = min(r0 + _SWIGLU_FULL_BWD_CHUNK_ROWS, n_rows)
                    go_sl = go_c[r0:r1]
                    dact_sl = torch.mm(go_sl, w_c) if need_p else None
                    dp_sl, act_sl = silu_mul_packed_bwd_with_act(
                        packed_2d[r0:r1], dact_sl, write_dpacked=need_p, write_act=need_w
                    )
                    del dact_sl
                    if need_p and dp_sl is not None and dpacked_2d is not None:
                        dpacked_2d[r0:r1].copy_(dp_sl)
                    del dp_sl
                    if need_w and act_sl is not None and dw is not None:
                        if fp32_out:
                            torch.addmm(dw, go_sl.t(), act_sl, out_dtype=torch.float32, out=dw)
                        elif dw.dtype == act_sl.dtype:
                            dw.addmm_(go_sl.t(), act_sl)
                        else:
                            dw.add_(torch.mm(go_sl.t(), act_sl).to(dw.dtype))
                    del act_sl
            dp = dpacked_2d.view(ctx.packed_shape) if dpacked_2d is not None else None
            return dp, dw, None, None, None, None

        with torch.amp.autocast(packed_2d.device.type, enabled=False):
            dact = torch.mm(go_c, w_c) if need_p else None
            dpacked_2d, act_tmp = silu_mul_packed_bwd_with_act(packed_2d, dact, write_dpacked=need_p, write_act=need_w)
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
        dp = dpacked_2d.view(ctx.packed_shape) if dpacked_2d is not None else None
        return dp, dw, None, None, None, None


class _FusedSigmoidGateProjFull(torch.autograd.Function):
    """Unified ``o_proj(attn_out * sigmoid(gate_logits))`` for Full-SFT and TP rowwise ``o_proj``: drops saving both
    ``sig`` and ``gated`` (-64 MiB/layer at 4k), supports Pass-1->2 replay with identical 3-tensor arity."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        gate: torch.Tensor,
        w_local: torch.Tensor,
        dist_mod,
        tp_group,
        replay_out: torch.Tensor | None,
    ) -> torch.Tensor:
        x_shape = x.shape
        cols = x_shape[-1]
        x_2d = x.reshape(-1, cols).contiguous()
        g_2d = gate.reshape(-1, cols).contiguous()
        ctx.save_for_backward(x_2d, g_2d, w_local)
        ctx.x_shape = x_shape
        ctx.w_dtype = w_local.dtype
        ctx.recomp_gated_box = None
        out_shape = (*x_shape[:-1], w_local.shape[0])
        if replay_out is not None:
            return _detach_replay_view(replay_out)
        with torch.no_grad(), torch.amp.autocast(x_2d.device.type, enabled=False):
            gated = x_2d * torch.sigmoid(g_2d)
            w_c = w_local if w_local.dtype == gated.dtype else w_local.to(gated.dtype)
            out = torch.mm(gated, w_c.t()).view(out_shape)
            del gated
            if dist_mod is not None and tp_group is not None:
                dist_mod.all_reduce(out, group=tp_group)
        if (
            dist_mod is None
            and tp_group is None
            and getattr(_o_proj_src_tls, "capture_active", False)
            and torch.is_grad_enabled()
            and (x.requires_grad or gate.requires_grad or w_local.requires_grad)
        ):
            gated_box: list[torch.Tensor | None] = [None]
            ctx.recomp_gated_box = gated_box
            _o_proj_src_tls.entry = {
                "kind": "sigmoid_gate_full",
                "out_ptr": out.data_ptr(),
                "out_ver": out._version,
                "out_shape": out.shape,
                "out_dtype": out.dtype,
                "attn_x_2d": x_2d,
                "attn_g_2d": g_2d,
                "w_local": w_local,
                "gated_box": gated_box,
                "need_o_proj_w": bool(w_local.requires_grad),
            }
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        cached_gated: torch.Tensor | None = None
        if ctx.recomp_gated_box is not None:
            cached_gated = ctx.recomp_gated_box[0]
            ctx.recomp_gated_box[0] = None
        x_2d, g_2d, w_local = ctx.saved_tensors
        need_x, need_g, need_w = ctx.needs_input_grad[0], ctx.needs_input_grad[1], ctx.needs_input_grad[2]
        if not (need_x or need_g or need_w):
            del cached_gated
            return None, None, None, None, None, None
        go_2d = grad_out.reshape(-1, w_local.shape[0])
        if 0 in go_2d.stride():
            go_2d = go_2d.contiguous()
        w_c = w_local if w_local.dtype == x_2d.dtype else w_local.to(x_2d.dtype)
        go_c = go_2d if go_2d.dtype == x_2d.dtype else go_2d.to(x_2d.dtype)
        fp32_out = _supports_fp32_out_mm(x_2d.device, x_2d.dtype, ctx.w_dtype)
        with torch.amp.autocast(x_2d.device.type, enabled=False):
            dgated = torch.mm(go_c, w_c) if (need_x or need_g) else None
            want_write_gated = need_w and cached_gated is None
            dx_2d, dg_2d, gated_tmp = sigmoid_gate_mul_bwd_with_gated(
                x_2d, g_2d, dgated, write_x=need_x, write_gate=need_g, write_gated=want_write_gated
            )
            del dgated
            gated_for_dw = cached_gated if cached_gated is not None else gated_tmp
            dw = None
            if need_w and gated_for_dw is not None:
                if fp32_out:
                    dw = torch.mm(go_c.t(), gated_for_dw, out_dtype=torch.float32)
                else:
                    dw = torch.mm(go_c.t(), gated_for_dw)
                    if dw.dtype != ctx.w_dtype:
                        dw = dw.to(ctx.w_dtype)
            del gated_tmp, cached_gated, gated_for_dw
        dx = dx_2d.view(ctx.x_shape) if dx_2d is not None else None
        dg = dg_2d.view(ctx.x_shape) if dg_2d is not None else None
        return dx, dg, dw, None, None, None


def _extract_fusable_full_rowwise(proj: nn.Module, x_probe: torch.Tensor):
    """Return ``(w_local, dist_mod, tp_group)`` for a hook-free bias-free plain or TP-rowwise ``nn.Linear``."""
    if not x_probe.is_cuda or x_probe.numel() == 0 or x_probe.dtype not in _SUPPORTED_DTYPES:
        return None
    if is_plain_replay_linear(proj, x_probe) and proj.weight.shape[1] == x_probe.shape[-1]:
        return proj.weight, None, None
    tp_row = _extract_tp_rowwise(x_probe, proj)
    if tp_row is not None:
        dist_mod, tp_group, w_local = tp_row
        return w_local, dist_mod, tp_group
    return None


def _project_swiglu_down_full(
    proj: nn.Module,
    packed: torch.Tensor,
    *,
    scope,
    is_chained_down: bool,
) -> torch.Tensor | None:
    """Run :class:`_FusedSwiGLUDownProjFull` when ``packed`` is on CUDA under grad-enabled uncheckpointed or chained
    terminal recompute (identical 2-tensor arity across non-reentrant Pass 1 and Pass 2)."""
    if (
        not torch.is_grad_enabled()
        or not (scope is None or is_chained_down)
        or not packed.is_cuda
        or packed.numel() == 0
        or packed.shape[-1] % 2 != 0
        or packed.dtype not in _SUPPORTED_DTYPES
        or torch.is_anomaly_enabled()
        or torch.compiler.is_compiling()
    ):
        return None
    cols = packed.shape[-1] // 2
    x_probe = packed[..., :cols]
    info = _extract_fusable_full_rowwise(proj, x_probe)
    if info is None:
        return None
    w_local, dist_mod, tp_group = info
    skip_fwd = False
    if is_chained_down:
        term = getattr(_terminal_mlp_tls, "state", None)
        if term is not None and term[0] == id(proj):
            skip_fwd = bool(term[2]) and (packed.requires_grad or w_local.requires_grad)
    return _FusedSwiGLUDownProjFull.apply(packed, w_local, dist_mod, tp_group, None, skip_fwd)


def _stash_sigmoid_gate_full_out(
    slot: dict,
    slot_key: str,
    out: torch.Tensor,
    expected_shape: tuple[int, ...],
    dist_mod,
    tp_group,
    device: torch.device,
    reserve_margin_bytes: int,
) -> None:
    if dist_mod is not None and tp_group is not None:
        # Rank-uniform TP replay uses pre-agreed tp_leases from model.forward so every TP rank takes the identical
        # replay-vs-all_reduce branch in Pass 2 (prevents NCCL deadlock under local allocator drift).
        step_state = getattr(_glimmer_replay_tls, "state", None)
        tp_leases = step_state["tp_leases"] if step_state is not None else None
        if tp_leases is not None and len(tp_leases) > 0 and out.shape == expected_shape:
            tp_lease = tp_leases.pop()
            slot[slot_key] = ({"kind": "sigmoid_gate_full", "out": out.detach()}, tp_lease)
        return
    _commit_stash_to_slot(
        slot,
        slot_key,
        {"kind": "sigmoid_gate_full", "out": out.detach()},
        device,
        reserve_margin_bytes=reserve_margin_bytes,
    )


def _project_sigmoid_gate_full(
    proj: nn.Module,
    x: torch.Tensor,
    gate: torch.Tensor,
    *,
    scope,
    slot: dict | None,
    slot_key: str,
    reserve_margin_bytes: int = 0,
) -> torch.Tensor | None:
    """Run :class:`_FusedSigmoidGateProjFull` with optional Pass-1->2 replay for Full-SFT and TP rowwise ``o_proj``."""
    if (
        not x.is_cuda
        or x.numel() == 0
        or x.shape != gate.shape
        or x.dtype != gate.dtype
        or x.dtype not in _SUPPORTED_DTYPES
        or torch.is_anomaly_enabled()
        or torch.compiler.is_compiling()
    ):
        return None
    info = _extract_fusable_full_rowwise(proj, x)
    if info is None:
        return None
    w_local, dist_mod, tp_group = info
    expected_shape = (*x.shape[:-1], w_local.shape[0])
    if not torch.is_grad_enabled():
        with torch.no_grad(), torch.amp.autocast(x.device.type, enabled=False):
            gated = x * torch.sigmoid(gate)
            w_c = w_local if w_local.dtype == gated.dtype else w_local.to(gated.dtype)
            out = F.linear(gated, w_c)
            del gated
            if dist_mod is not None and tp_group is not None:
                dist_mod.all_reduce(out, group=tp_group)
        if slot is not None and scope is not None and not scope.is_recompute and scope.is_reentrant:
            _stash_sigmoid_gate_full_out(
                slot, slot_key, out, expected_shape, dist_mod, tp_group, x.device, reserve_margin_bytes
            )
        return out
    if slot is None or scope is None:
        return _FusedSigmoidGateProjFull.apply(x, gate, w_local, dist_mod, tp_group, None)
    if not scope.is_recompute:
        out = _FusedSigmoidGateProjFull.apply(x, gate, w_local, dist_mod, tp_group, None)
        if scope.is_reentrant or x.requires_grad or gate.requires_grad or w_local.requires_grad:
            _stash_sigmoid_gate_full_out(
                slot, slot_key, out, expected_shape, dist_mod, tp_group, x.device, reserve_margin_bytes
            )
        return out
    entry = slot.pop(slot_key, None)
    replay_out: torch.Tensor | None = None
    if entry is not None:
        stash, lease = entry
        lease.release()
        if stash.get("kind") == "sigmoid_gate_full":
            cand = stash.get("out")
            if cand is not None and cand.shape == expected_shape and cand.dtype == x.dtype and cand.device == x.device:
                replay_out = cand
    return _FusedSigmoidGateProjFull.apply(x, gate, w_local, dist_mod, tp_group, replay_out)


def _apply_terminal_down_proj(proj: nn.Module, act: torch.Tensor) -> torch.Tensor:
    """Dispatch ``mlp.down_proj`` honoring any active chained terminal checkpoint-recompute skip (plain and TP)."""
    term = getattr(_terminal_mlp_tls, "state", None)
    if term is not None and term[0] == id(proj):
        _, is_reentrant, skip_fwd = term
        tp_row = _extract_tp_rowwise(act, proj)
        if tp_row is not None:
            dist_mod, tp_group, w_local = tp_row
            do_skip = skip_fwd and (act.requires_grad or proj.weight.requires_grad)
            return _FusedTPRowwiseLinear.apply(act, w_local, dist_mod, tp_group, None, do_skip)
        if not is_reentrant:
            return linear_or_skip_non_reentrant(proj, act, skip_fwd=skip_fwd)
        if skip_fwd:
            return linear_or_skip_recompute(proj, act)
    return proj(act)


def _extract_fusable_frozen_linear(proj: nn.Module) -> torch.Tensor | None:
    """Return ``weight`` when ``proj`` is a hook-free, bias-free, frozen plain ``nn.Linear`` safe to fold into
    :class:`_FusedMultiProjLoRA`."""
    if (
        type(proj) is not nn.Linear
        or proj.bias is not None
        or "forward" in vars(proj)
        or _has_any_hooks(proj)
        or proj.weight.requires_grad
        or not _is_plain_tensor(proj.weight)
        or proj.weight.dtype not in _SUPPORTED_DTYPES
    ):
        return None
    return proj.weight


def _project_multi_lora(
    projs: tuple[nn.Module, ...],
    x: torch.Tensor,
    *,
    frozen_projs: tuple[nn.Module, ...] = (),
    replay_spec: tuple | None = None,
) -> tuple[torch.Tensor, ...] | None:
    """Fused multi-projection LoRA when every projection in ``projs`` is a bias-free single-adapter PEFT linear (plus
    optional hook-free frozen sibling linears sharing ``x``)."""
    if not x.is_cuda or x.numel() == 0:
        return None
    infos = []
    for p in projs:
        info = _extract_fusable_lora_proj(p)
        if info is None or info[1] is not None:
            return None
        infos.append(info)
    if len({info[2].dtype for info in infos}) != 1:
        return None
    frozen_w: list[torch.Tensor] = []
    for fp in frozen_projs:
        w_f = _extract_fusable_frozen_linear(fp)
        if w_f is None:
            return None
        frozen_w.append(w_f)
    base_w = tuple(info[0] for info in infos)
    lora_a = tuple(info[2] for info in infos)
    lora_b = tuple(info[3] for info in infos)
    scales = tuple(info[4] for info in infos)
    if not torch.is_grad_enabled():
        x_shape = x.shape
        x_2d = x.reshape(-1, x_shape[-1])
        compute_dtype = _resolve_lora_dtype(x, lora_a[0].dtype)
        x_lora = x_2d if x_2d.dtype == compute_dtype else x_2d.to(compute_dtype)
        ranks = tuple(a.shape[0] for a in lora_a)
        if lora_a[0].dtype != compute_dtype:
            a_cat = torch.empty((sum(ranks), lora_a[0].shape[1]), device=lora_a[0].device, dtype=compute_dtype)
            torch.cat(lora_a, dim=0, out=a_cat)
        else:
            a_cat = torch.cat(lora_a, dim=0)
        h_all = F.linear(x_lora, a_cat)
        h_parts = h_all.split(ranks, dim=-1)
        use_lora_first = x_2d.shape[0] >= _LORA_FIRST_MIN_ROWS
        zero_1 = _cached_zero_1(x_2d.device, x_2d.dtype) if use_lora_first else None
        outs = []
        b_casts = []
        for w_base, h_i, b_w, scale_i in zip(base_w, h_parts, lora_b, scales, strict=True):
            b_c = b_w if b_w.dtype == compute_dtype else b_w.to(compute_dtype)
            b_casts.append(b_c)
            if use_lora_first and b_c.dtype == x_2d.dtype == w_base.dtype:
                out_i = (
                    torch.mm(h_i, b_c.t())
                    if scale_i == 1.0
                    else torch.addmm(zero_1, h_i, b_c.t(), beta=0.0, alpha=scale_i)
                )
                out_i.addmm_(x_2d, w_base.t())
            else:
                out_i = F.linear(x_2d, w_base)
                if b_c.dtype == out_i.dtype:
                    out_i.addmm_(h_i, b_c.t(), beta=1.0, alpha=scale_i)
                else:
                    out_i = out_i + (F.linear(h_i, b_c) * scale_i).to(out_i.dtype)
            outs.append(out_i.view(*x_shape[:-1], w_base.shape[0]))
        for w_f in frozen_w:
            x_f = x_2d if x_2d.dtype == w_f.dtype else x_2d.to(w_f.dtype)
            outs.append(F.linear(x_f, w_f).view(*x_shape[:-1], w_f.shape[0]))
        result = tuple(outs)
        if replay_spec is not None and replay_spec[0] == "stash":
            stash, stub_mask = replay_spec[1], replay_spec[2]
            stash["kind"] = "multi_lora"
            stash["k"] = len(base_w)
            stash["n_frozen"] = len(frozen_w)
            stash["h_all"] = h_all.detach()
            stash["a_cat"] = a_cat.detach()
            # Only stash freshly allocated cast copies; never alias live FSDP2 parameter storage across reshard.
            stash["b_cast"] = tuple(None if bc is bw else bc.detach() for bc, bw in zip(b_casts, lora_b, strict=True))
            stash["outs"] = tuple(None if m else o.detach() for m, o in zip(stub_mask, result, strict=True))
        return result
    with _scoped_proj_replay(replay_spec):
        return _FusedMultiProjLoRA.apply(x, scales, len(frozen_w), *base_w, *lora_a, *lora_b, *frozen_w)


def _extract_tp_colwise_group(
    x: torch.Tensor, projs: tuple[nn.Module, ...]
) -> tuple[object, object, tuple[torch.Tensor, ...]] | None:
    """When every projection in ``projs`` is a bias-free, hook-free, ungathered colwise TP linear installed by
    ``local_linears`` on the same 1-D TP mesh (already FSDP2-unsharded), return ``(sum_grad_cls, tp_group,
    local_weights)`` so the caller runs one shared backward AllReduce instead of one per projection."""
    if not x.is_cuda or torch.is_autocast_enabled("cuda") or torch.compiler.is_compiling():
        return None
    tp_group = None
    sum_grad_cls = None
    local_weights: list[torch.Tensor] = []
    for p in projs:
        shard_size = getattr(p, TP_OUTPUT_SHARD_SIZE_ATTR, 1)
        if type(p) is not nn.Linear or p.bias is not None or _has_any_hooks(p) or shard_size <= 1:
            return None
        fwd = vars(p).get("forward")
        fn = getattr(fwd, "__func__", None)
        if fn is None or getattr(fn, "__module__", "") != "halo.distributed.tensor_parallel.local_linears":
            return None
        sg = fn.__globals__.get("SumGradAcrossGroup")
        if sg is None or not hasattr(sg, "apply"):
            return None
        w = p.weight
        w_mesh = getattr(w, "device_mesh", None)
        placements = getattr(w, "placements", None)
        if (
            not hasattr(w, "_local_tensor")
            or not hasattr(w, "to_local")
            or not w.is_cuda
            or w_mesh is None
            or w_mesh.ndim != 1
            or w_mesh.size() != shard_size
            or placements is None
            or len(placements) != 1
            or type(placements[0]).__name__ != "Shard"
            or getattr(placements[0], "dim", None) != 0
            or w.dtype != x.dtype
        ):
            return None
        group = w_mesh.get_group()
        if tp_group is None:
            tp_group = group
            sum_grad_cls = sg
        elif group is not tp_group or sg is not sum_grad_cls:
            return None
        local_weights.append(w.to_local())
    if tp_group is None or sum_grad_cls is None:
        return None
    return sum_grad_cls, tp_group, tuple(local_weights)


def _can_stack_linears(x: torch.Tensor, projs: tuple[nn.Module, ...], *, min_rows: int) -> bool:
    """True when plain bias-free CUDA linears can share one stacked/fused GEMM (FSDP2-reshard safe, TP-safe)."""
    if not x.is_cuda or (x.numel() // x.shape[-1]) < min_rows:
        return False
    if torch.is_autocast_enabled("cuda") and x.dtype != torch.get_autocast_dtype("cuda"):
        return False
    for p in projs:
        if (
            type(p) is not nn.Linear
            or p.bias is not None
            or "forward" in vars(p)
            or _has_any_hooks(p)
            or not _is_plain_tensor(p.weight)
            or p.weight.dtype != x.dtype
        ):
            return False
    return True


def _is_centered_norm_fusable(norm: nn.Module, x: torch.Tensor) -> bool:
    if not uses_muse_glimmer_kernels() or not x.is_cuda or x.numel() == 0:
        return False
    if _has_non_fsdp_hooks(norm) or x.dtype not in _SUPPORTED_DTYPES:
        return False
    w = getattr(norm, "weight", None)
    return (
        w is not None
        and w.is_cuda
        and _is_plain_tensor(w)
        and w.dtype in _SUPPORTED_DTYPES
        and w.ndim == 1
        and x.shape[-1] == w.shape[0]
        and w.shape[0] <= MAX_SINGLE_PASS_NORM
    )


def _rms_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    """``MuseGlimmerRMSNorm`` (weightless ``qk_norm`` and weighted ``model.norm``) via PyTorch's native
    ``F.rms_norm`` on CUDA (helps CP=2 too)."""
    if (
        uses_muse_glimmer_kernels()
        and hidden_states.is_cuda
        and hidden_states.numel() > 0
        and hidden_states.dtype in _SUPPORTED_DTYPES
        and not _has_non_fsdp_hooks(self)
    ):
        weight = getattr(self, "weight", None)
        if weight is None:
            return F.rms_norm(hidden_states, (hidden_states.shape[-1],), None, self.eps)
        if _is_plain_tensor(weight) and weight.is_cuda and weight.dtype == hidden_states.dtype:
            return F.rms_norm(hidden_states, (hidden_states.shape[-1],), weight, self.eps)
    return UPSTREAM_RMS_NORM_FORWARD(self, hidden_states)


def _centered_rms_norm_forward(self, x: torch.Tensor) -> torch.Tensor:
    if not _is_centered_norm_fusable(self, x):
        return UPSTREAM_CENTERED_RMS_NORM_FORWARD(self, x)
    width = self.weight.numel()
    return centered_rms_norm(x.reshape(-1, width), self.weight, self.eps).view(x.shape)


def _mlp_forward(self, x: torch.Tensor) -> torch.Tensor:
    if not uses_muse_glimmer_kernels() or not x.is_cuda or x.numel() == 0 or not fused_glu_enabled():
        return UPSTREAM_MLP_FORWARD(self, x)
    if x.dtype not in _SUPPORTED_DTYPES or _has_non_fsdp_hooks(self):
        return UPSTREAM_MLP_FORWARD(self, x)
    if getattr(self.config, "hidden_activation", "silu") not in ("silu", "swiglu"):
        return UPSTREAM_MLP_FORWARD(self, x)

    scope = active_recompute_scope()
    n_tokens = x.numel() // x.shape[-1]
    step_state = getattr(_glimmer_replay_tls, "state", None)
    has_tp_replay = _is_tp_rowwise_linear(self.down_proj)
    mlp_slot = (
        scope.slot(self, "mlp_proj_replay")
        if _can_use_glimmer_replay(
            scope,
            self,
            n_tokens,
            min_tokens=_MIN_TP_ROWWISE_REPLAY_TOKENS if has_tp_replay else _MIN_PROJ_REPLAY_TOKENS,
        )
        else None
    )
    can_gu_replay = mlp_slot is not None and n_tokens >= _MIN_PROJ_REPLAY_TOKENS
    gate_up_margin = step_state["gate_up_margin"] if step_state is not None else 0
    term = getattr(_terminal_mlp_tls, "state", None)
    is_chained_down = term is not None and term[0] == id(self.down_proj)
    skip_lora_fwd = is_chained_down and term[2]

    gu_spec: tuple | None = None
    gu_stash: dict | None = None
    if can_gu_replay and mlp_slot is not None and scope is not None:
        if not scope.is_recompute:
            gu_stash = {}
            gu_spec = ("stash", gu_stash, (False, False))
        elif torch.is_grad_enabled():
            gu_entry = mlp_slot.pop("gate_up", None)
            if gu_entry is not None:
                gu_stash, lease = gu_entry
                lease.release()
                gu_spec = ("replay", gu_stash)

    lora_outs = _project_multi_lora((self.gate_proj, self.up_proj), x, replay_spec=gu_spec)
    if lora_outs is not None:
        if (
            can_gu_replay
            and mlp_slot is not None
            and gu_stash is not None
            and gu_spec is not None
            and gu_spec[0] == "stash"
            and (scope.is_reentrant or lora_outs[0].requires_grad or lora_outs[1].requires_grad)
        ):
            _commit_stash_to_slot(mlp_slot, "gate_up", gu_stash, x.device, reserve_margin_bytes=gate_up_margin)
        # Under GC=false (relaxed layers) or chained down_proj (keeps identical 6-tensor arity across non-reentrant
        # Pass 1 and Pass 2 while dropping act [T, 19968] = -156 MiB/layer at 4k), fuse SwiGLU + down_proj LoRA.
        if torch.is_grad_enabled() and (scope is None or is_chained_down):
            fused_down = _can_fuse_gate_proj_lora(self.down_proj, lora_outs[0], lora_outs[1])
            if fused_down is not None:
                w_base, w_a, w_b, scale = fused_down
                return _FusedSwiGLUDownProjLoRA.apply(
                    lora_outs[0], lora_outs[1], w_base, w_a, w_b, scale, skip_lora_fwd
                )
        act = _SILU_MUL(lora_outs[0], lora_outs[1])
        if is_chained_down:
            return _project_single_lora(self.down_proj, act, skip_fwd=skip_lora_fwd)
        return _project_single_with_replay(self.down_proj, act, scope=scope, slot=mlp_slot, slot_key="down")
    if _can_stack_linears(x, (self.gate_proj, self.up_proj), min_rows=1):
        w_gate, w_up = self.gate_proj.weight, self.up_proj.weight
        n_rows = x.numel() // x.shape[-1]
        with _scoped_proj_replay(gu_spec):
            if w_gate.shape == w_up.shape and (
                _can_alias_cat_dim0(w_gate, w_up) or n_rows >= _FUSED_MLP_STACK_MIN_ROWS
            ):
                packed = _FusedStackedLinear.apply(x, w_gate, w_up)
                out_req = packed.requires_grad
            else:
                packed = None
                gate, up = _FusedMultiProjLinear.apply(x, w_gate, w_up)
                act = _SILU_MUL(gate, up)
                out_req = gate.requires_grad or up.requires_grad
        if (
            can_gu_replay
            and mlp_slot is not None
            and gu_stash is not None
            and gu_spec is not None
            and gu_spec[0] == "stash"
            and (scope.is_reentrant or out_req)
        ):
            _commit_stash_to_slot(mlp_slot, "gate_up", gu_stash, x.device, reserve_margin_bytes=gate_up_margin)
        if packed is not None:
            fused_full = _project_swiglu_down_full(
                self.down_proj, packed, scope=scope, is_chained_down=is_chained_down
            )
            if fused_full is not None:
                return fused_full
            act = _SILU_MUL.packed(packed)
        if is_chained_down:
            return _apply_terminal_down_proj(self.down_proj, act)
        return _project_single_with_replay(self.down_proj, act, scope=scope, slot=mlp_slot, slot_key="down")
    tp_mlp = _extract_tp_colwise_group(x, (self.gate_proj, self.up_proj))
    if tp_mlp is not None:
        sum_grad_cls, tp_group, (lw_gate, lw_up) = tp_mlp
        x_tp = sum_grad_cls.apply(x, tp_group)
        n_rows = x_tp.numel() // x_tp.shape[-1]
        with _scoped_proj_replay(gu_spec):
            if lw_gate.shape == lw_up.shape and (
                _can_alias_cat_dim0(lw_gate, lw_up) or n_rows >= _FUSED_MLP_STACK_MIN_ROWS
            ):
                packed = _FusedStackedLinear.apply(x_tp, lw_gate, lw_up)
                out_req = packed.requires_grad
            else:
                packed = None
                gate, up = _FusedMultiProjLinear.apply(x_tp, lw_gate, lw_up)
                act = _SILU_MUL(gate, up)
                out_req = gate.requires_grad or up.requires_grad
        if (
            can_gu_replay
            and mlp_slot is not None
            and gu_stash is not None
            and gu_spec is not None
            and gu_spec[0] == "stash"
            and (scope.is_reentrant or out_req)
        ):
            _commit_stash_to_slot(mlp_slot, "gate_up", gu_stash, x.device, reserve_margin_bytes=gate_up_margin)
        if packed is not None:
            fused_full = _project_swiglu_down_full(
                self.down_proj, packed, scope=scope, is_chained_down=is_chained_down
            )
            if fused_full is not None:
                return fused_full
            act = _SILU_MUL.packed(packed)
        if is_chained_down:
            return _apply_terminal_down_proj(self.down_proj, act)
        return _project_single_with_replay(self.down_proj, act, scope=scope, slot=mlp_slot, slot_key="down")
    gate = self.gate_proj(x)
    up = self.up_proj(x)
    act = _SILU_MUL(gate, up) if gate.dtype in _SUPPORTED_DTYPES and up.dtype == gate.dtype else self.act_fn(gate) * up
    if is_chained_down:
        return _apply_terminal_down_proj(self.down_proj, act)
    return _project_single_with_replay(self.down_proj, act, scope=scope, slot=mlp_slot, slot_key="down")


def _can_fuse_attention(
    module: nn.Module,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None,
) -> bool:
    if not uses_muse_glimmer_kernels() or not hidden_states.is_cuda or hidden_states.numel() == 0:
        return False
    if (
        hidden_states.dtype not in _SUPPORTED_DTYPES
        or hidden_states.ndim != 3
        or module.head_dim % 2 != 0
        or module.head_dim // 2 > _MAX_QK_HALF_DIM
        or _has_non_fsdp_hooks(module.qk_norm)
        or getattr(module.qk_norm, "weight", None) is not None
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


def _project_attn_qkv_gate(
    module: nn.Module,
    hidden_states: torch.Tensor,
    *,
    replay_spec: tuple | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # Support 4-way LoRA (if gate_proj is adapted), 3-way LoRA + folded frozen gate_proj (release LoRA recipe),
    # 3-way LoRA + hooked gate_proj fallback, and stacked plain linears.
    four = _project_multi_lora(
        (module.q_proj, module.k_proj, module.v_proj, module.gate_proj), hidden_states, replay_spec=replay_spec
    )
    if four is not None:
        return four
    three_plus_gate = _project_multi_lora(
        (module.q_proj, module.k_proj, module.v_proj),
        hidden_states,
        frozen_projs=(module.gate_proj,),
        replay_spec=replay_spec,
    )
    if three_plus_gate is not None:
        return three_plus_gate
    three = _project_multi_lora((module.q_proj, module.k_proj, module.v_proj), hidden_states)
    if three is not None:
        return three[0], three[1], three[2], module.gate_proj(hidden_states)
    # Keep TP colwise AllReduce coalescing (cuts 4->1 backward AllReduces/layer) and fuse backward dx/dW across
    # q/k/v/gate without stacking forward weights (keeping v_raw and gate_logits contiguous).
    attn_projs = (module.q_proj, module.k_proj, module.v_proj, module.gate_proj)
    tp_attn = _extract_tp_colwise_group(hidden_states, attn_projs)
    if tp_attn is not None:
        sum_grad_cls, tp_group, local_weights = tp_attn
        x_tp = sum_grad_cls.apply(hidden_states, tp_group)
        if not torch.compiler.is_compiling():
            if torch.is_grad_enabled():
                with _scoped_proj_replay(replay_spec):
                    return _FusedContigMultiProjLinear.apply(x_tp, *local_weights)
            result = _project_contig_multi_fwd(x_tp, local_weights)
            if replay_spec is not None and replay_spec[0] == "stash":
                stash, stub_mask = replay_spec[1], replay_spec[2]
                stash["kind"] = "contig_multi"
                stash["outs"] = tuple(None if m else o.detach() for m, o in zip(stub_mask, result, strict=True))
            return result
        return tuple(F.linear(x_tp, lw) for lw in local_weights)
    if not torch.compiler.is_compiling() and _can_stack_linears(hidden_states, attn_projs, min_rows=1):
        weights = tuple(p.weight for p in attn_projs)
        if torch.is_grad_enabled():
            with _scoped_proj_replay(replay_spec):
                return _FusedContigMultiProjLinear.apply(hidden_states, *weights)
        result = _project_contig_multi_fwd(hidden_states, weights)
        if replay_spec is not None and replay_spec[0] == "stash":
            stash, stub_mask = replay_spec[1], replay_spec[2]
            stash["kind"] = "contig_multi"
            stash["outs"] = tuple(None if m else o.detach() for m, o in zip(stub_mask, result, strict=True))
        return result
    return (
        module.q_proj(hidden_states),
        module.k_proj(hidden_states),
        module.v_proj(hidden_states),
        module.gate_proj(hidden_states),
    )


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
    n_tokens = hidden_states.shape[0] * hidden_states.shape[1]
    step_state = getattr(_glimmer_replay_tls, "state", None)
    has_tp_replay = _is_tp_rowwise_linear(self.o_proj)
    attn_slot = (
        scope.slot(self, "attn_proj_replay")
        if (
            _can_use_glimmer_replay(
                scope,
                self,
                n_tokens,
                min_tokens=_MIN_TP_ROWWISE_REPLAY_TOKENS if has_tp_replay else _MIN_PROJ_REPLAY_TOKENS,
            )
            and cache is None
            and q_scale != 0.0
            and not (self.training and getattr(self, "attention_dropout", 0.0) != 0.0)
        )
        else None
    )
    can_qkv_replay = attn_slot is not None and n_tokens >= _MIN_PROJ_REPLAY_TOKENS
    qkv_margin = step_state["qkv_margin"] if step_state is not None else 0
    o_proj_margin = step_state["o_proj_margin"] if step_state is not None else 0
    fa_margin = step_state["fa_margin"] if step_state is not None else 0
    attention_interface = modeling_muse_glimmer.ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, modeling_muse_glimmer.eager_attention_forward
    )
    use_flash_path = (
        cache is None
        and kwargs.get("head_mask") is None
        and not kwargs.get("output_attentions", False)
        and attention_interface is flash_attention.flash_attention_forward
    )
    can_ip_dqk = use_flash_path and not torch.is_anomaly_enabled()

    if can_qkv_replay and attn_slot is not None and scope is not None and not scope.is_recompute:
        proj_stash: dict = {}
        qk_box: dict = {}
        q_raw, k_raw, v_raw, gate_logits = _project_attn_qkv_gate(
            self,
            hidden_states,
            replay_spec=("stash", proj_stash, (True, True, False, False)),
        )
        query_states, key_states = qk_rms_norm_rope_bthd(
            q_raw.view(hidden_shape),
            k_raw.view(hidden_shape),
            cos,
            sin,
            self.qk_norm.eps,
            q_scale,
            orthogonal_rope=True,
            rstd_slot=qk_box,
            in_place_dqk=can_ip_dqk,
        )
        del q_raw, k_raw
        can_commit_qkv = (
            "kind" in proj_stash
            and "qk_out" in qk_box
            and (scope.is_reentrant or query_states.requires_grad or v_raw.requires_grad or gate_logits.requires_grad)
        )
        if can_commit_qkv:
            sq, sk, sr = qk_box["qk_out"]
            qkv_bytes = _stash_nbytes(proj_stash) + sq.nbytes + sk.nbytes + sr.nbytes
            qkv_lease = (
                reserve_recompute_replay_bytes(hidden_states.device, qkv_bytes, reserve_margin_bytes=qkv_margin)
                if qkv_bytes > 0
                else None
            )
            if qkv_lease is not None:
                attn_slot["qkv"] = (proj_stash, qk_box["qk_out"], qkv_lease)
    elif (
        can_qkv_replay
        and attn_slot is not None
        and scope is not None
        and scope.is_recompute
        and torch.is_grad_enabled()
    ):
        qkv_entry = attn_slot.pop("qkv", None)
        proj_stash = None
        qk_replay = None
        if qkv_entry is not None:
            cand_proj, cand_qk, qkv_lease = qkv_entry
            qkv_lease.release()
            sq, sk, sr = cand_qk
            out_dtype = _resolved_out_dtype(hidden_states)
            if (
                sq.shape[:2] == input_shape
                and sq.shape[-1] == self.head_dim
                and sq.dtype == out_dtype
                and sq.device == hidden_states.device
                and sk.shape[:2] == input_shape
                and sk.shape[-1] == self.head_dim
                and sk.dtype == out_dtype
                and sk.device == hidden_states.device
                and sr.device == hidden_states.device
            ):
                proj_stash = cand_proj
                qk_replay = cand_qk
        q_raw, k_raw, v_raw, gate_logits = _project_attn_qkv_gate(
            self,
            hidden_states,
            replay_spec=("replay", proj_stash) if proj_stash is not None else None,
        )
        use_qk_replay = qk_replay if (proj_stash is not None and proj_stash.get("used", False)) else None
        query_states, key_states = qk_rms_norm_rope_bthd(
            q_raw.view(hidden_shape),
            k_raw.view(hidden_shape),
            cos,
            sin,
            self.qk_norm.eps,
            q_scale,
            orthogonal_rope=True,
            replay_data=use_qk_replay,
            in_place_dqk=can_ip_dqk,
        )
        del q_raw, k_raw
    else:
        q_raw, k_raw, v_raw, gate_logits = _project_attn_qkv_gate(self, hidden_states)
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
            total_tokens = batch_size * seq_length
            use_fa_replay = not query_states.is_cuda or total_tokens >= _MIN_PROJ_REPLAY_TOKENS
            if is_varlen:
                q_v = query_states.view(total_tokens, -1, self.head_dim)
                k_v = key_states.view(total_tokens, -1, self.head_dim)
                v_v = value_states.view(total_tokens, -1, self.head_dim)
                if use_fa_replay:
                    attn_output = run_replayed_direct_flash(
                        self,
                        self.config._attn_implementation,
                        flash_fn,
                        q_v,
                        k_v,
                        v_v,
                        call_kwargs,
                        reserve_margin_bytes=fa_margin,
                    )
                else:
                    attn_output = flash_fn(q_v, k_v, v_v, **call_kwargs)
                    if isinstance(attn_output, tuple):
                        attn_output = attn_output[0]
            else:
                if use_fa_replay:
                    attn_output = run_replayed_direct_flash(
                        self,
                        self.config._attn_implementation,
                        flash_fn,
                        query_states,
                        key_states,
                        value_states,
                        call_kwargs,
                        reserve_margin_bytes=fa_margin,
                    )
                else:
                    attn_output = flash_fn(query_states, key_states, value_states, **call_kwargs)
                    if isinstance(attn_output, tuple):
                        attn_output = attn_output[0]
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

    attn_output = attn_output.reshape(*input_shape, -1)
    fused_o = _project_sigmoid_gate_lora(
        self.o_proj,
        attn_output,
        gate_logits,
        scope=scope,
        slot=attn_slot,
        slot_key="o_proj",
        reserve_margin_bytes=o_proj_margin,
    )
    if fused_o is not None:
        return fused_o, attn_weights
    fused_o_full = _project_sigmoid_gate_full(
        self.o_proj,
        attn_output,
        gate_logits,
        scope=scope,
        slot=attn_slot,
        slot_key="o_proj",
        reserve_margin_bytes=o_proj_margin,
    )
    if fused_o_full is not None:
        return fused_o_full, attn_weights
    # Measured on H200 at [4096, 4096]: eager PyTorch sigmoid*mul (0.208 ms) beats Triton fused_sigmoid_gate_mul
    # (0.258 ms, -24%) because the elementwise op is small enough that eager CUDA vectorization wins.
    attn_output = attn_output * torch.sigmoid(gate_logits)
    attn_output = _project_single_with_replay(
        self.o_proj,
        attn_output,
        scope=scope,
        slot=attn_slot,
        slot_key="o_proj",
        reserve_margin_bytes=o_proj_margin,
    )
    return attn_output, attn_weights


@functools.cache
def _device_total_memory(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).total_memory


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


def _has_no_layer_hooks(module: nn.Module) -> bool:
    return not (
        nn.modules.module._global_forward_pre_hooks
        or nn.modules.module._global_forward_hooks
        or _has_any_hooks(module)
    )


def _is_rng_free_decoder_layer(layer: nn.Module) -> bool:
    if (
        nn.modules.module._global_forward_hooks
        or nn.modules.module._global_forward_pre_hooks
        or getattr(getattr(layer, "self_attn", None), "attention_dropout", 0.0) != 0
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


def _ensure_layer_recompute_scope(layer: nn.Module) -> None:
    """Wrap ``layer._gradient_checkpointing_func`` with :class:`RecomputeScope` when unscoped (e.g. 1-GPU LoRA)."""
    if torch.compiler.is_compiling() or not getattr(layer, "gradient_checkpointing", False):
        return
    ckpt = getattr(layer, "_gradient_checkpointing_func", None)
    if callable(ckpt) and not getattr(ckpt, "_ep_scoped", False):
        layer._gradient_checkpointing_func = scoped_checkpoint_func(ckpt)


def _install_rng_free_ckpt(layer: nn.Module) -> None:
    """Wrap an RNG-free decoder layer's default checkpoint callable with ``preserve_rng_state=False`` so GC skips
    per-layer CPU/CUDA RNG state save/restore without overriding explicit caller kwargs."""
    _ensure_layer_recompute_scope(layer)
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


def _resolve_inter_layer_chain_count(model: nn.Module, layers: nn.ModuleList, hidden_states: torch.Tensor) -> int:
    """Return how many checkpointed interior ``(residual, mlp_out)`` boundaries fit within the VRAM budget without
    double-counting bytes already absorbed into PyTorch's caching-allocator ``reserved`` watermark."""
    n_ckpt = (
        sum(1 for layer in layers[1:] if getattr(layer, "gradient_checkpointing", False))
        if torch.is_grad_enabled()
        else 0
    )
    if n_ckpt == 0:
        return max(0, len(layers) - 1)
    layer_bytes = hidden_states.numel() * hidden_states.element_size()
    if layer_bytes <= 0:
        return n_ckpt
    dev_idx = hidden_states.device.index or 0
    try:
        total_mem = _device_total_memory(dev_idx)
        reserved = torch.cuda.memory_reserved(dev_idx)
        allocated = torch.cuda.memory_allocated(dev_idx)
    except RuntimeError:
        return 0
    alloc_budget = total_mem - allocated - _INTER_LAYER_CHAIN_MIN_FREE_BYTES
    if alloc_budget < layer_bytes:
        return 0
    prev_peak = getattr(model, _CHAIN_PEAK_BYTES_ATTR, 0)
    if reserved < total_mem // 2:
        cap = total_mem // 24
    else:
        unreserved_budget = prev_peak + (total_mem - reserved) - _INTER_LAYER_CHAIN_STEP2_MARGIN_BYTES
        cap = min(total_mem // 16, max(0, unreserved_budget))
    safe_budget = min(alloc_budget, cap)
    n_chain = min(n_ckpt, safe_budget // layer_bytes)
    chosen_bytes = n_chain * layer_bytes
    if chosen_bytes > prev_peak:
        setattr(model, _CHAIN_PEAK_BYTES_ATTR, chosen_bytes)
    return n_chain


_layer_fwd_raw_cache: weakref.WeakKeyDictionary[type, tuple[object, object, bool]] = weakref.WeakKeyDictionary()


def _layer_type_uses_raw_forward(layer_type: type, raw_layer_fwd: object) -> bool:
    cur_fwd = layer_type.forward
    cached = _layer_fwd_raw_cache.get(layer_type)
    if cached is not None and cached[0] is cur_fwd and cached[1] is raw_layer_fwd:
        return cached[2]
    val = inspect.unwrap(cur_fwd) is raw_layer_fwd
    _layer_fwd_raw_cache[layer_type] = (cur_fwd, raw_layer_fwd, val)
    return val


def _same_fsdp_param_group(prev_layer: nn.Module, next_layer: nn.Module) -> bool:
    """True when ``prev_layer`` and ``next_layer`` belong to the exact same FSDP2 ``FSDPParamGroup`` (duck-typed via
    ``_get_fsdp_state``, zero ``torch.distributed`` imports) without inter-layer resharding, so both layers unshard
    and reduce-scatter together."""
    get_prev = getattr(prev_layer, "_get_fsdp_state", None)
    get_next = getattr(next_layer, "_get_fsdp_state", None)
    if not (callable(get_prev) and callable(get_next)):
        return False
    prev_state = get_prev()
    next_state = get_next()
    if prev_state is None or prev_state is not next_state:
        return False
    group = getattr(prev_state, "_fsdp_param_group", None)
    if group is None or getattr(group, "_reshard_after_forward", False):
        return False
    modules = getattr(group, "modules", None)
    return (
        isinstance(modules, (tuple, list))
        and any(m is prev_layer for m in modules)
        and any(m is next_layer for m in modules)
    )


def _can_chain_boundary(prev_layer: nn.Module, next_layer: nn.Module, hidden_states: torch.Tensor) -> bool:
    """True when ``prev_layer.post_feedforward_layernorm`` + residual add can fuse with ``next_layer.input_layernorm``
    inside ``next_layer`` without crossing an FSDP2 unit boundary: allowed for unhooked frozen plain norms (LoRA /
    1-GPU) or for two layers sharing one FSDP2 ``FSDPParamGroup`` (26/51 boundaries at ``LAYERS_PER_UNIT=2``)."""
    layer_cls = modeling_muse_glimmer.MuseGlimmerTextDecoderLayer
    raw_layer_fwd = _RAW_DECODER_LAYER_FORWARD
    if (
        not isinstance(prev_layer, layer_cls)
        or not isinstance(next_layer, layer_cls)
        or not _layer_type_uses_raw_forward(type(prev_layer), raw_layer_fwd)
        or not _layer_type_uses_raw_forward(type(next_layer), raw_layer_fwd)
        or "forward" in prev_layer.__dict__
        or "forward" in next_layer.__dict__
        or not getattr(layer_cls.forward, _PATCHED_ATTR, False)
        or nn.modules.module._global_forward_pre_hooks
        or nn.modules.module._global_forward_hooks
        or nn.modules.module._global_backward_pre_hooks
        or nn.modules.module._global_backward_hooks
    ):
        return False
    post_ffn = prev_layer.post_feedforward_layernorm
    next_in = next_layer.input_layernorm
    if (
        type(post_ffn) is not modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm
        or type(next_in) is not modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm
        or _has_any_hooks(post_ffn)
        or _has_any_hooks(next_in)
        or hasattr(post_ffn, "_get_fsdp_state")
        or hasattr(next_in, "_get_fsdp_state")
    ):
        return False
    pw = getattr(post_ffn, "weight", None)
    nw = getattr(next_in, "weight", None)
    if (
        pw is None
        or nw is None
        or not pw.is_cuda
        or not nw.is_cuda
        or pw.device != hidden_states.device
        or nw.device != hidden_states.device
        or pw.dtype != nw.dtype
        or pw.dtype not in _SUPPORTED_DTYPES
        or hidden_states.dtype not in _SUPPORTED_DTYPES
        or pw.ndim != 1
        or nw.ndim != 1
        or pw.shape != nw.shape
        or pw.shape[0] != hidden_states.shape[-1]
        or pw.shape[0] > MAX_SINGLE_PASS_NORM
    ):
        return False
    if _same_fsdp_param_group(prev_layer, next_layer):
        return not _has_non_fsdp_hooks(prev_layer) and not _has_non_fsdp_hooks(next_layer)
    return (
        not pw.requires_grad
        and _has_no_layer_hooks(prev_layer)
        and _has_no_layer_hooks(next_layer)
        and _is_plain_tensor(pw)
        and _is_plain_tensor(nw)
    )


def _resolve_synthesized_rotary(
    model: nn.Module, inputs_embeds: torch.Tensor, *, seq_len: int | None = None
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """Return ``(position_ids, (cos, sin))`` for ``position_ids=None``, caching the high-water ``(max_seq_len,
    device, dtype)`` entry and slicing ``[:, :seq_len]`` for shorter variable-length batches (e.g. Offline GRPO)."""
    seq_len = inputs_embeds.shape[1] if seq_len is None else seq_len
    device = inputs_embeds.device
    dtype = inputs_embeds.dtype
    rotary_emb = model.rotary_emb
    inv_freq = getattr(rotary_emb, "inv_freq", None)
    can_cache = (
        not torch.compiler.is_compiling()
        and not torch.is_inference_mode_enabled()
        and type(rotary_emb) is modeling_muse_glimmer.MuseGlimmerTextRotaryEmbedding
        and getattr(rotary_emb, "rope_type", "default") != "dynamic"
        and not _has_any_hooks(rotary_emb)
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


def _can_use_glimmer_norm_replay(layer: nn.Module, layer_scope, x: torch.Tensor, cache) -> bool:
    return (
        layer_scope is not None
        and layer_scope.grad_enabled
        and layer.training
        and bool(getattr(layer, "gradient_checkpointing", False))
        and bool(getattr(getattr(layer, "_gradient_checkpointing_func", None), "_ep_scoped", False))
        and uses_direct_flash_replay()
        and (not x.is_cuda or x.shape[0] >= _MIN_PROJ_REPLAY_TOKENS)
        and cache is None
        and not torch.compiler.is_compiling()
        and not torch.is_inference_mode_enabled()
        and has_only_chaining_safe_hooks(layer)
        and not (x.is_cuda and is_cuda_stream_capturing())
    )


def _run_sandwich_with_replay(
    layer: nn.Module,
    layer_scope,
    slot_name: str,
    residual: torch.Tensor,
    x: torch.Tensor,
    norm1: nn.Module,
    norm2: nn.Module,
    cache,
    *,
    x_recomp_spec: dict | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    width = norm1.weight.numel()
    res_2d = residual.reshape(-1, width)
    x_2d = x.reshape(-1, width)
    w1, w2 = norm1.weight, norm2.weight
    eps1, eps2 = float(norm1.eps), float(norm2.eps)
    can_replay = _can_use_glimmer_norm_replay(layer, layer_scope, x_2d, cache)
    sw_slot = layer_scope.slot(layer, slot_name) if can_replay else None
    sw_sig = (
        res_2d.shape,
        res_2d.dtype,
        res_2d.device,
        w1.shape,
        w1.dtype,
        w1._version,
        w2.shape,
        w2.dtype,
        w2._version,
        eps1,
        eps2,
    )
    has_grad = layer_scope is not None and (
        layer_scope.is_reentrant or res_2d.requires_grad or x_2d.requires_grad or w1.requires_grad or w2.requires_grad
    )
    res_out: torch.Tensor | None = None
    norm_out: torch.Tensor | None = None
    rstd2_live: torch.Tensor | None = None
    if sw_slot is not None and not layer_scope.is_recompute:
        prev_entry = sw_slot.pop("entry", None)
        if prev_entry is not None and prev_entry[-1] is not None:
            prev_entry[-1].release()
        if not torch.is_anomaly_enabled() and has_grad:
            stats_slot: list[tuple[torch.Tensor, torch.Tensor] | None] = [None]
            res_out, norm_out = centered_rms_norm_residual_add_centered_rms_norm(
                res_2d, x_2d, w1, w2, eps1, eps2, stats_slot=stats_slot
            )
            if stats_slot[0] is not None:
                rstd1, rstd2 = stats_slot[0]
                rstd2_live = rstd2
                step_state = getattr(_glimmer_replay_tls, "state", None)
                tier3_margin = int(step_state["o_proj_margin"]) if step_state is not None else 0
                stash_bytes = res_out.nbytes + norm_out.nbytes + rstd1.nbytes + rstd2.nbytes
                sw_lease = reserve_recompute_replay_bytes(
                    res_out.device,
                    stash_bytes,
                    reserve_margin_bytes=max(tier3_margin, 2 * 1024**3, 8 * res_out.nbytes),
                )
                if sw_lease is not None:
                    sw_slot["entry"] = (res_out.detach(), norm_out.detach(), rstd1, rstd2, sw_sig, sw_lease)
    elif sw_slot is not None and torch.is_grad_enabled() and layer_scope.is_recompute:
        entry = sw_slot.pop("entry", None)
        if entry is not None:
            saved_res, saved_norm, rstd1, rstd2, saved_sig, sw_lease = entry
            if sw_lease is not None:
                sw_lease.release()
            if (
                not torch.is_anomaly_enabled()
                and has_grad
                and saved_sig == sw_sig
                and saved_res.device == res_2d.device
                and saved_res.dtype == res_2d.dtype
                and saved_norm.device == res_2d.device
                and saved_norm.dtype == res_2d.dtype
            ):
                res_out, norm_out = replay_centered_rms_norm_residual_add_centered_rms_norm(
                    res_2d, x_2d, w1, w2, saved_res, saved_norm, rstd1, rstd2
                )
                rstd2_live = rstd2
    if res_out is None or norm_out is None:
        stats_slot_live: list[tuple[torch.Tensor, torch.Tensor] | None] | None = (
            [None] if torch.is_grad_enabled() else None
        )
        use_x_recomp = x_recomp_spec is not None and (
            sw_slot is None or (is_adaptive_probe_active() and layer_scope is not None and layer_scope.is_reentrant)
        )
        res_out, norm_out = centered_rms_norm_residual_add_centered_rms_norm(
            res_2d,
            x_2d,
            w1,
            w2,
            eps1,
            eps2,
            stats_slot=stats_slot_live,
            x_recomp_spec=x_recomp_spec if use_x_recomp else None,
        )
        if stats_slot_live is not None and stats_slot_live[0] is not None:
            rstd2_live = stats_slot_live[0][1]
    return res_out.view(residual.shape), norm_out.view(residual.shape), rstd2_live


def _run_centered_input_ln_with_replay(
    layer: nn.Module,
    layer_scope,
    norm: nn.Module,
    x: torch.Tensor,
    cache,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if not (
        isinstance(norm, modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm) and _is_centered_norm_fusable(norm, x)
    ):
        return norm(x), None
    width = norm.weight.numel()
    x_2d = x.reshape(-1, width)
    w = norm.weight
    eps = float(norm.eps)
    can_replay = _can_use_glimmer_norm_replay(layer, layer_scope, x_2d, cache)
    ln_slot = layer_scope.slot(layer, "input_ln_replay") if can_replay else None
    ln_sig = (x_2d.shape, x_2d.dtype, x_2d.device, w.shape, w.dtype, w._version, eps)
    has_grad = layer_scope is not None and (layer_scope.is_reentrant or x_2d.requires_grad or w.requires_grad)
    out: torch.Tensor | None = None
    rstd_live: torch.Tensor | None = None
    if ln_slot is not None and not layer_scope.is_recompute:
        prev_entry = ln_slot.pop("entry", None)
        if prev_entry is not None and prev_entry[-1] is not None:
            prev_entry[-1].release()
        if not torch.is_anomaly_enabled() and has_grad:
            rstd_box: dict[str, torch.Tensor] = {}
            out = centered_rms_norm(x_2d, w, eps, rstd_slot=rstd_box)
            rstd = rstd_box.get("rstd")
            rstd_live = rstd
            if rstd is not None:
                step_state = getattr(_glimmer_replay_tls, "state", None)
                tier3_margin = int(step_state["o_proj_margin"]) if step_state is not None else 0
                ln_lease = reserve_recompute_replay_bytes(
                    out.device,
                    out.nbytes + rstd.nbytes,
                    reserve_margin_bytes=max(tier3_margin, 2 * 1024**3, 8 * out.nbytes),
                )
                if ln_lease is not None:
                    ln_slot["entry"] = (out.detach(), rstd, ln_sig, ln_lease)
    elif ln_slot is not None and torch.is_grad_enabled() and layer_scope.is_recompute:
        entry = ln_slot.pop("entry", None)
        if entry is not None:
            saved_out, saved_rstd, saved_sig, ln_lease = entry
            if ln_lease is not None:
                ln_lease.release()
            if (
                not torch.is_anomaly_enabled()
                and has_grad
                and saved_sig == ln_sig
                and saved_out.device == x_2d.device
                and saved_out.dtype == x_2d.dtype
                and saved_rstd.device == x_2d.device
                and saved_rstd.dtype == torch.float32
            ):
                out = replay_centered_rms_norm(x_2d, w, saved_out, saved_rstd)
                rstd_live = saved_rstd
    if out is None:
        rstd_box_live: dict[str, torch.Tensor] | None = {} if torch.is_grad_enabled() else None
        out = centered_rms_norm(x_2d, w, eps, rstd_slot=rstd_box_live)
        if rstd_box_live is not None:
            rstd_live = rstd_box_live.get("rstd")
    return out.view(x.shape), rstd_live


def _decoder_layer_forward_impl(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    cache=None,
    prev_mlp_out: torch.Tensor | None = None,
    **kwargs,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    return_residual_pair = kwargs.pop("_return_residual_pair", False)
    prev_post_ffn_norm = kwargs.pop("_prev_post_ffn_norm", None)
    if not uses_muse_glimmer_kernels() or not hidden_states.is_cuda or hidden_states.numel() == 0:
        if prev_mlp_out is not None:
            hidden_states = hidden_states + (
                prev_post_ffn_norm(prev_mlp_out) if prev_post_ffn_norm is not None else prev_mlp_out
            )
        if not return_residual_pair:
            return UPSTREAM_DECODER_LAYER_FORWARD(
                self,
                hidden_states=hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                **kwargs,
            )
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            **kwargs,
        )
        hidden_states = self.post_attention_layernorm(hidden_states)
        residual = residual + hidden_states
        hidden_states = self.pre_feedforward_layernorm(residual)
        hidden_states = self.mlp(hidden_states)
        return residual, hidden_states
    layer_scope = active_recompute_scope()
    in_rstd_live: torch.Tensor | None = None
    in_add_in_w_dtype = True
    input_norm = self.input_layernorm
    if prev_mlp_out is not None and prev_post_ffn_norm is not None:
        if (
            isinstance(input_norm, modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm)
            and _is_centered_norm_fusable(prev_post_ffn_norm, prev_mlp_out)
            and _is_centered_norm_fusable(input_norm, hidden_states)
            and prev_post_ffn_norm.weight.dtype == input_norm.weight.dtype
            and hidden_states.dtype == prev_mlp_out.dtype
            and hidden_states.shape == prev_mlp_out.shape
        ):
            residual, hidden_states, in_rstd_live = _run_sandwich_with_replay(
                self,
                layer_scope,
                "chained_in_sandwich_replay",
                hidden_states,
                prev_mlp_out,
                prev_post_ffn_norm,
                input_norm,
                cache,
            )
            in_add_in_w_dtype = False
        else:
            residual = hidden_states + prev_post_ffn_norm(prev_mlp_out)
            hidden_states = input_norm(residual)
    else:
        residual = hidden_states
        hidden_states, in_rstd_live = _run_centered_input_ln_with_replay(
            self, layer_scope, input_norm, hidden_states, cache
        )
        in_add_in_w_dtype = True
    attn_sub_ckpt = is_subblock_checkpointed(self, "attn")
    in_nctx = None
    if (
        not attn_sub_ckpt
        and torch.is_grad_enabled()
        and in_rstd_live is not None
        and residual.is_contiguous()
        and _is_centered_norm_fusable(input_norm, residual)
        and input_norm.weight.is_contiguous()
        and type(self.self_attn) is modeling_muse_glimmer.MuseGlimmerTextAttention
        and not _has_any_hooks(self.self_attn)
        and not torch.compiler.is_compiling()
        and not torch.is_inference_mode_enabled()
        and not torch.is_anomaly_enabled()
        and not _is_glimmer_graph_active()
        and not (residual.is_cuda and is_cuda_stream_capturing())
    ):
        in_nctx = {
            "norm_ptr": hidden_states.data_ptr(),
            "norm_ver": hidden_states._version,
            "norm_shape": hidden_states.shape,
            "norm_dtype": hidden_states.dtype,
            "res_2d": residual.detach().view(-1, residual.shape[-1]),
            "w": input_norm.weight,
            "rstd": in_rstd_live.detach(),
            "add_in_weight_dtype": in_add_in_w_dtype,
        }
    post_attn = self.post_attention_layernorm
    pre_ffn = self.pre_feedforward_layernorm
    capture_o_proj = (
        not attn_sub_ckpt
        and torch.is_grad_enabled()
        and (layer_scope is None or (is_adaptive_probe_active() and layer_scope.is_reentrant))
        and cache is None
        and hidden_states.shape[0] * hidden_states.shape[1] >= _O_PROJ_RECOMP_MIN_TOKENS
        and isinstance(post_attn, modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm)
        and isinstance(pre_ffn, modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm)
        and not _has_any_hooks(self.self_attn)
        and not torch.compiler.is_compiling()
        and not torch.is_inference_mode_enabled()
        and not torch.is_anomaly_enabled()
        and not _is_glimmer_graph_active()
        and not (residual.is_cuda and is_cuda_stream_capturing())
    )
    prev_nctx = getattr(_norm_src_tls, "ctx", None)
    prev_o_active = getattr(_o_proj_src_tls, "capture_active", False)
    prev_o_entry = getattr(_o_proj_src_tls, "entry", None)
    _norm_src_tls.ctx = in_nctx
    _o_proj_src_tls.capture_active = capture_o_proj
    _o_proj_src_tls.entry = None
    o_proj_entry = None
    try:
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            **kwargs,
        )
        if capture_o_proj:
            o_proj_entry = getattr(_o_proj_src_tls, "entry", None)
    finally:
        _norm_src_tls.ctx = prev_nctx
        _o_proj_src_tls.capture_active = prev_o_active
        _o_proj_src_tls.entry = prev_o_entry
    o_recomp_spec: dict | None = None
    if (
        o_proj_entry is not None
        and hidden_states.data_ptr() == o_proj_entry["out_ptr"]
        and hidden_states._version == o_proj_entry["out_ver"]
        and hidden_states.shape == o_proj_entry["out_shape"]
        and hidden_states.dtype == o_proj_entry["out_dtype"]
        and hidden_states.device == o_proj_entry["attn_x_2d"].device
        and hidden_states.is_contiguous()
    ):
        o_recomp_spec = o_proj_entry
    pre_ffn_rstd_live: torch.Tensor | None = None
    if (
        isinstance(post_attn, modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm)
        and isinstance(pre_ffn, modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm)
        and _is_centered_norm_fusable(post_attn, hidden_states)
        and _is_centered_norm_fusable(pre_ffn, residual)
        and post_attn.weight.dtype == pre_ffn.weight.dtype
        and residual.dtype == hidden_states.dtype
        and residual.shape == hidden_states.shape
    ):
        residual, hidden_states, pre_ffn_rstd_live = _run_sandwich_with_replay(
            self,
            layer_scope,
            "post_attn_sandwich_replay",
            residual,
            hidden_states,
            post_attn,
            pre_ffn,
            cache,
            x_recomp_spec=o_recomp_spec,
        )
    else:
        hidden_states = post_attn(hidden_states)
        residual = residual + hidden_states
        hidden_states = pre_ffn(residual)

    mlp_nctx = None
    if (
        not is_subblock_checkpointed(self, "mlp")
        and torch.is_grad_enabled()
        and pre_ffn_rstd_live is not None
        and residual.is_contiguous()
        and _is_centered_norm_fusable(pre_ffn, residual)
        and pre_ffn.weight.is_contiguous()
        and not _has_any_hooks(self.mlp)
        and not torch.compiler.is_compiling()
        and not torch.is_inference_mode_enabled()
        and not torch.is_anomaly_enabled()
        and not _is_glimmer_graph_active()
        and not (residual.is_cuda and is_cuda_stream_capturing())
    ):
        mlp_nctx = {
            "norm_ptr": hidden_states.data_ptr(),
            "norm_ver": hidden_states._version,
            "norm_shape": hidden_states.shape,
            "norm_dtype": hidden_states.dtype,
            "res_2d": residual.detach().view(-1, residual.shape[-1]),
            "w": pre_ffn.weight,
            "rstd": pre_ffn_rstd_live.detach(),
            "add_in_weight_dtype": False,
        }
    scope = layer_scope if return_residual_pair else None
    down_proj = getattr(self.mlp, "down_proj", None) if return_residual_pair else None
    prev_mlp_nctx = getattr(_norm_src_tls, "ctx", None)
    _norm_src_tls.ctx = mlp_nctx
    try:
        if (
            return_residual_pair
            and scope is not None
            and scope.grad_enabled
            and down_proj is not None
            and not torch.compiler.is_compiling()
            and not torch.is_inference_mode_enabled()
            and has_only_chaining_safe_hooks(self)
            and has_only_chaining_safe_hooks(self.mlp)
        ):
            skip_fwd = scope.is_recompute and torch.is_grad_enabled() and not torch.is_anomaly_enabled()
            prev_term = getattr(_terminal_mlp_tls, "state", None)
            _terminal_mlp_tls.state = (id(down_proj), scope.is_reentrant, skip_fwd)
            prev_skip = set_recompute_skip_target_id(id(down_proj)) if (scope.is_reentrant and skip_fwd) else None
            try:
                hidden_states = self.mlp(hidden_states)
            finally:
                _terminal_mlp_tls.state = prev_term
                if prev_skip is not None:
                    set_recompute_skip_target_id(prev_skip)
            return residual, hidden_states
        hidden_states = self.mlp(hidden_states)
    finally:
        _norm_src_tls.ctx = prev_mlp_nctx
    if return_residual_pair:
        return residual, hidden_states
    post_ffn = self.post_feedforward_layernorm
    if (
        isinstance(post_ffn, modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm)
        and _is_centered_norm_fusable(post_ffn, hidden_states)
        and residual.dtype == hidden_states.dtype
        and residual.shape == hidden_states.shape
    ):
        width = post_ffn.weight.numel()
        res_2d = residual.reshape(-1, width)
        x_2d = hidden_states.reshape(-1, width)
        post_eps = float(post_ffn.eps)
        can_term_rstd = (
            layer_scope is not None
            and layer_scope.grad_enabled
            and self.training
            and bool(getattr(self, "gradient_checkpointing", False))
            and bool(getattr(getattr(self, "_gradient_checkpointing_func", None), "_ep_scoped", False))
            and cache is None
            and not torch.compiler.is_compiling()
            and not torch.is_inference_mode_enabled()
            and has_only_chaining_safe_hooks(self)
            and not (x_2d.is_cuda and is_cuda_stream_capturing())
        )
        term_slot = layer_scope.slot(self, "post_ffn_rstd") if can_term_rstd else None
        term_sig = (
            x_2d.shape,
            x_2d.dtype,
            x_2d.device,
            post_ffn.weight.shape,
            post_ffn.weight.dtype,
            post_ffn.weight._version,
            post_eps,
        )
        if term_slot is not None and layer_scope.is_recompute and torch.is_grad_enabled():
            saved_rstd = term_slot.pop("rstd", None)
            saved_sig = term_slot.pop("sig", None)
            if (
                not torch.is_anomaly_enabled()
                and saved_rstd is not None
                and saved_sig == term_sig
                and saved_rstd.shape == (x_2d.shape[0],)
                and saved_rstd.device == x_2d.device
                and saved_rstd.dtype == torch.float32
            ):
                hidden_states = replay_centered_rms_norm_residual_add(res_2d, x_2d, post_ffn.weight, saved_rstd).view(
                    residual.shape
                )
                return hidden_states
        elif term_slot is not None and not layer_scope.is_recompute and not torch.is_anomaly_enabled():
            term_slot.clear()
            term_slot["sig"] = term_sig
            hidden_states = centered_rms_norm_residual_add(
                res_2d, x_2d, post_ffn.weight, post_eps, rstd_slot=term_slot
            ).view(residual.shape)
            return hidden_states
        hidden_states = centered_rms_norm_residual_add(res_2d, x_2d, post_ffn.weight, post_eps).view(residual.shape)
    else:
        hidden_states = post_ffn(hidden_states)
        hidden_states = residual + hidden_states
    return hidden_states


@takes_legacy_cache_names
def _decoder_layer_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    cache=None,
    prev_mlp_out: torch.Tensor | None = None,
    **kwargs,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    cap_owned = begin_cuda_capture_scope(hidden_states.is_cuda)
    try:
        return _decoder_layer_forward_impl(
            self,
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            prev_mlp_out=prev_mlp_out,
            **kwargs,
        )
    finally:
        end_cuda_capture_scope(cap_owned)


_RAW_DECODER_LAYER_FORWARD = inspect.unwrap(_decoder_layer_forward)


def _clamp_vlm_token_ids(input_ids: torch.Tensor, clamp_ids: tuple[int | None, int | None] | None) -> torch.Tensor:
    """Replace VLM placeholder token IDs with 0 without cloning or boolean-indexed scatter."""
    if clamp_ids is None:
        return input_ids
    image_id, video_id = clamp_ids
    if image_id is None and video_id is None:
        return input_ids
    if image_id is not None and video_id is not None:
        mask = (input_ids == image_id) | (input_ids == video_id)
    elif image_id is not None:
        mask = input_ids == image_id
    else:
        mask = input_ids == video_id
    return torch.where(mask, 0, input_ids)


def _run_glimmer_uncheckpointed_trunk(
    model: nn.Module,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    return_pair_flags: tuple[bool, ...],
    layer_kwargs: dict,
) -> torch.Tensor:
    layers = model.layers[: model.config.num_hidden_layers]
    prev_mlp_out: torch.Tensor | None = None
    prev_post_ffn_norm: nn.Module | None = None
    prev_active = getattr(_glimmer_graph_tls, "active", False)
    _glimmer_graph_tls.active = True
    try:
        for i, decoder_layer in enumerate(layers):
            layer_pos_emb = position_embeddings if model.config.layer_rope_theta[i] else None
            return_pair = return_pair_flags[i]
            if prev_mlp_out is not None:
                out = decoder_layer(
                    hidden_states,
                    layer_pos_emb,
                    None,
                    None,
                    None,
                    prev_mlp_out,
                    _return_residual_pair=return_pair,
                    _prev_post_ffn_norm=prev_post_ffn_norm,
                    **layer_kwargs,
                )
            elif return_pair:
                out = decoder_layer(
                    hidden_states,
                    attention_mask=None,
                    position_embeddings=layer_pos_emb,
                    position_ids=None,
                    cache=None,
                    _return_residual_pair=True,
                    **layer_kwargs,
                )
            else:
                out = decoder_layer(
                    hidden_states,
                    attention_mask=None,
                    position_embeddings=layer_pos_emb,
                    position_ids=None,
                    cache=None,
                    **layer_kwargs,
                )
            if return_pair:
                hidden_states, prev_mlp_out = out
                prev_post_ffn_norm = decoder_layer.post_feedforward_layernorm
            else:
                hidden_states = out
                prev_mlp_out = None
                prev_post_ffn_norm = None
        return model.norm(hidden_states)
    finally:
        _glimmer_graph_tls.active = prev_active


class _GlimmerTrunkGraphModule(nn.Module):
    """Thin nn.Module view exposing the active decoder layers and final norm for ``make_graphed_callables``."""

    def __init__(
        self,
        model: nn.Module,
        layers,
        return_pair_flags: tuple[bool, ...],
        layer_kwargs: dict,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.norm = model.norm
        self._model_ref = weakref.ref(model)
        self._return_pair_flags = return_pair_flags
        self._layer_kwargs = layer_kwargs

    def forward(self, hidden_states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        model = self._model_ref()
        assert model is not None
        return _run_glimmer_uncheckpointed_trunk(
            model,
            hidden_states,
            (cos, sin),
            self._return_pair_flags,
            self._layer_kwargs,
        )


def _can_cudagraph_glimmer_trunk(
    model: nn.Module,
    layers,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None,
    position_ids: torch.Tensor | None,
    position_ids_was_none: bool,
    causal_mask_mapping: dict,
    unpad_indices: torch.Tensor | None,
    has_tp: bool,
    layer_kwargs: dict,
) -> bool:
    if (
        not env_flag("HALO_MUSE_GLIMMER_CUDAGRAPH", default=True)
        or not hidden_states.is_cuda
        or hidden_states.ndim != 3
        or not model.training
        or not torch.is_grad_enabled()
        or is_adaptive_probe_active()
        or is_cuda_stream_capturing()
        or torch.compiler.is_compiling()
        or torch.is_anomaly_enabled()
        or has_tp
        or unpad_indices is not None
        or len(layers) == 0
        or model.config._attn_implementation not in _DIRECT_FLASH_IMPLS
        or not isinstance(position_embeddings, tuple)
        or len(position_embeddings) != 2
        or not all(isinstance(t, torch.Tensor) and t.is_cuda for t in position_embeddings)
        or any(v is not None for v in causal_mask_mapping.values())
        or "cu_seq_lens_q" in layer_kwargs
        or "cu_seq_lens_k" in layer_kwargs
        or "max_length_q" in layer_kwargs
        or "max_length_k" in layer_kwargs
        or float(layer_kwargs.get("dropout", 0.0) or 0.0) != 0.0
        or any(isinstance(v, torch.Tensor) for v in layer_kwargs.values())
        or hidden_states.shape[0] * hidden_states.shape[1] > _GLIMMER_CUDAGRAPH_MAX_TOKENS
        or getattr(model, "_get_fsdp_state", None) is not None
        or torch.nn.modules.module._global_forward_hooks
        or torch.nn.modules.module._global_forward_pre_hooks
        or torch.nn.modules.module._global_backward_hooks
        or torch.nn.modules.module._global_backward_pre_hooks
        or get_global_world_size() > 1
    ):
        return False
    if _has_subtree_hooks(model.norm) or getattr(model.norm, "_get_fsdp_state", None) is not None:
        return False
    for layer in layers:
        if (
            getattr(layer, "gradient_checkpointing", False)
            or is_subblock_checkpointed(layer, "attn")
            or is_subblock_checkpointed(layer, "mlp")
            or getattr(layer, "_get_fsdp_state", None) is not None
            or type(layer.self_attn) is not modeling_muse_glimmer.MuseGlimmerTextAttention
            or float(getattr(layer.self_attn, "attention_dropout", 0.0) or 0.0) != 0.0
            or _has_subtree_hooks(layer)
        ):
            return False
        for mod in layer.modules():
            if isinstance(mod, nn.modules.dropout._DropoutNd) and mod.p > 0.0:
                return False
    return position_ids_was_none or (
        isinstance(position_ids, torch.Tensor)
        and position_ids.ndim == 2
        and not flash_utils._is_packed_sequence(position_ids, hidden_states.shape[0])
    )


class _GraphInFlightToken:
    """Weakref-able token owned by a graphed output's backward hook so abandoned forwards self-clear on GC."""


def _run_graphed_callable_guarded(
    state: dict,
    graphed: Callable,
    hidden_states: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor | None:
    """Replay ``graphed`` unless a prior replay's backward has not run yet (prevents overwriting static buffers)."""
    live_token_ref = state.get("in_flight_ref")
    if state.get("in_flight") and live_token_ref is not None and live_token_ref() is not None:
        return None
    out = graphed(hidden_states, cos, sin)
    grad_fn = out.grad_fn
    if grad_fn is not None:
        token = _GraphInFlightToken()
        state["in_flight"] = True
        state["in_flight_ref"] = weakref.ref(token)

        def _clear_in_flight(_grad_inputs, _grad_outputs, _keep=token) -> None:
            state["in_flight"] = False
            state["in_flight_ref"] = None

        grad_fn.register_hook(_clear_in_flight)
    else:
        state["in_flight"] = False
        state["in_flight_ref"] = None
    return out


def _try_run_graphed_glimmer_trunk(
    model: nn.Module,
    layers,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    return_pair_flags: list[bool],
    layer_kwargs: dict,
) -> torch.Tensor | None:
    state = _glimmer_cudagraph_state.get(model)
    if state is None:
        state = {"failed": False, "key": None, "graphed": None, "seen": {}, "in_flight": False, "in_flight_ref": None}
        _glimmer_cudagraph_state[model] = state
    if state["failed"]:
        return None
    try:
        kwargs_key = tuple(sorted(layer_kwargs.items()))
        hash(kwargs_key)
    except TypeError:
        return None
    trunk_roots = (*layers, model.norm)
    trainable = [p for root in trunk_roots for p in root.parameters() if p.requires_grad]
    if not trainable:
        return None
    cos, sin = position_embeddings
    rp_tuple = tuple(return_pair_flags)
    autocast_on = torch.is_autocast_enabled("cuda")
    autocast_dt = torch.get_autocast_dtype("cuda") if autocast_on else None
    key = (
        tuple(hidden_states.shape),
        hidden_states.dtype,
        hidden_states.device,
        hidden_states.requires_grad,
        tuple(cos.shape),
        cos.dtype,
        tuple(sin.shape),
        sin.dtype,
        rp_tuple,
        kwargs_key,
        autocast_on,
        autocast_dt,
        tuple((id(p), p.data_ptr()) for p in trainable),
    )
    if state["key"] == key and state["graphed"] is not None:
        return _run_graphed_callable_guarded(state, state["graphed"], hidden_states, cos, sin)

    # Require one eager uncheckpointed pass on this shape so Triton/cuBLAS/Flash kernels warm up before capture.
    seen = state["seen"].get(key, 0)
    if seen < 1:
        state["seen"][key] = seen + 1
        return None
    if any(p.grad is not None for p in trainable):
        return None
    live_fn_ref = state.get("in_flight_ref")
    if state.get("in_flight") and live_fn_ref is not None and live_fn_ref() is not None:
        return None
    dev = hidden_states.device
    free_bytes, _ = torch.cuda.mem_get_info(dev)
    n_tokens = hidden_states.shape[0] * hidden_states.shape[1]
    hidden_size = int(getattr(model.config, "hidden_size", hidden_states.shape[-1]) or hidden_states.shape[-1])
    inter_size = int(getattr(model.config, "intermediate_size", 0) or 0)
    est_act_bytes = len(layers) * n_tokens * (20 * hidden_size + 4 * inter_size) * hidden_states.element_size()
    if free_bytes < max(_GLIMMER_CUDAGRAPH_MIN_FREE_BYTES, est_act_bytes + 8 * (1 << 30)):
        return None

    # Release any prior graph before capturing a new shape so at most one private graph pool exists.
    state["key"] = None
    state["graphed"] = None
    wrapper = _GlimmerTrunkGraphModule(model, layers, rp_tuple, dict(layer_kwargs))
    rng_state = torch.cuda.get_rng_state(dev)
    sample_hidden = hidden_states.detach().clone().requires_grad_(hidden_states.requires_grad)
    sample_cos = cos.detach().clone()
    sample_sin = sin.detach().clone()
    try:
        with torch.autograd.graph.set_warn_on_accumulate_grad_stream_mismatch(False):
            graphed = torch.cuda.make_graphed_callables(
                wrapper,
                (sample_hidden, sample_cos, sample_sin),
                num_warmup_iters=2,
                allow_unused_input=True,
            )
    except Exception as exc:
        state["failed"] = True
        for p in trainable:
            p.grad = None
        torch.cuda.set_rng_state(rng_state, dev)
        if is_global_main_process():
            logger.info(
                f"Muse Glimmer trunk CUDA graph capture skipped for shape {tuple(hidden_states.shape)}: "
                f"{type(exc).__name__}: {exc}"
            )
        return None
    for p in trainable:
        p.grad = None
    torch.cuda.set_rng_state(rng_state, dev)
    state["key"] = key
    state["graphed"] = graphed
    if is_global_main_process():
        logger.info(
            f"Muse Glimmer trunk CUDA graph captured for shape {tuple(hidden_states.shape)} "
            f"({len(trainable)} trainable params)."
        )
    return _run_graphed_callable_guarded(state, graphed, hidden_states, cos, sin)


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
    ) -> BaseModelOutputWithPast:
        vlm_clamp_ids = kwargs.pop(_VLM_CLAMP_IDS_KWARG, None)
        use_cache_eff = bool(getattr(self.config, "use_cache", False)) if use_cache is None else bool(use_cache)
        if (
            not uses_muse_glimmer_kernels()
            or cache is not None
            or use_cache_eff
            or kwargs.get("output_hidden_states")
            or kwargs.get("output_attentions")
            or kwargs.get("return_dict") is False
            or not getattr(self.config, "use_return_dict", True)
            or getattr(self.config, "output_hidden_states", False)
            or getattr(self.config, "output_attentions", False)
            or (input_ids is None) ^ (inputs_embeds is not None)
        ):
            if input_ids is not None and vlm_clamp_ids is not None:
                input_ids = _clamp_vlm_token_ids(input_ids, vlm_clamp_ids)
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

        for key in ("return_dict", "output_hidden_states", "output_attentions"):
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

        # Pre-embed whole-backbone Flash unpadding: when input_ids arrive on CUDA and embed_tokens is a hook-free
        # nn.Embedding, resolve padding stats BEFORE embed_tokens so dead padding tokens skip embed fwd/bwd and the
        # [B, S, H] intermediate embedding tensor is never allocated.
        pre_embed_done = False
        if (
            inputs_embeds is None
            and input_ids is not None
            and input_ids.is_cuda
            and input_ids.ndim == 2
            and not isinstance(attention_mask, dict)
            and self.config._attn_implementation in _DIRECT_FLASH_IMPLS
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
            and isinstance(self.norm, (modeling_muse_glimmer.MuseGlimmerRMSNorm, nn.Identity))
            and (hooks_preverified or not _has_non_fsdp_hooks(self.norm))
            and all(
                type(layer.self_attn) is modeling_muse_glimmer.MuseGlimmerTextAttention
                and (hooks_preverified or has_only_unpad_safe_subtree_hooks(layer))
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
                inputs_embeds = self.embed_tokens(_clamp_vlm_token_ids(input_ids, vlm_clamp_ids))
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
                hidden_states = self.embed_tokens(_clamp_vlm_token_ids(packed_ids, vlm_clamp_ids))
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
                inputs_embeds = self.embed_tokens(_clamp_vlm_token_ids(input_ids, vlm_clamp_ids))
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
                    "full_attention": modeling_muse_glimmer.create_causal_mask(**mask_kwargs),
                    "sliding_attention": modeling_muse_glimmer.create_sliding_window_causal_mask(**mask_kwargs),
                }
                pre_embed_done = True

        if not pre_embed_done:
            if inputs_embeds is None:
                inputs_embeds = self.embed_tokens(_clamp_vlm_token_ids(input_ids, vlm_clamp_ids))
            if position_ids_was_none:
                position_ids, position_embeddings = _resolve_synthesized_rotary(self, inputs_embeds)
                layer_position_ids = position_ids
            hidden_states = inputs_embeds
            orig_bsz, orig_seq = hidden_states.shape[0], hidden_states.shape[1]
            unpad_candidate = (
                self.config._attn_implementation in _DIRECT_FLASH_IMPLS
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
                and isinstance(self.norm, (modeling_muse_glimmer.MuseGlimmerRMSNorm, nn.Identity))
                and (hooks_preverified or not _has_non_fsdp_hooks(self.norm))
                and all(
                    type(layer.self_attn) is modeling_muse_glimmer.MuseGlimmerTextAttention
                    and (hooks_preverified or has_only_unpad_safe_subtree_hooks(layer))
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
                # One 24-byte D2H read (pre-launched on side stream by lce_forward when available) checks all-ones
                # (dense bypass), padding ratio, left-pad safety, and active row count within the kept tail.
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
                        "full_attention": modeling_muse_glimmer.create_causal_mask(**mask_kwargs),
                        "sliding_attention": modeling_muse_glimmer.create_sliding_window_causal_mask(**mask_kwargs),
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
                    "full_attention": modeling_muse_glimmer.create_causal_mask(**mask_kwargs),
                    "sliding_attention": modeling_muse_glimmer.create_sliding_window_causal_mask(**mask_kwargs),
                }

        if position_embeddings is None:
            position_embeddings = self.rotary_emb(hidden_states, position_ids)

        can_chain_any = n_layers > 1 and hidden_states.is_cuda and hidden_states.numel() > 0
        max_ckpt_chains = _resolve_inter_layer_chain_count(self, layers, hidden_states) if can_chain_any else 0

        # Rank-uniform TP agreement for inter-layer chaining and rowwise (o_proj/down_proj) Pass-2 replay, plus
        # remaining-layers ROI margins so 312-1248 MiB gate_up stashes never starve 21.4 TFLOP/GiB unchained down_proj.
        n_tokens = hidden_states.shape[0] * hidden_states.shape[1] if hidden_states.ndim >= 2 else 0
        out_bytes = hidden_states.numel() * hidden_states.element_size()
        tp_probe = (
            _extract_tp_rowwise_probe(layers[0].mlp.down_proj)
            if (
                n_layers > 0
                and grad_enabled
                and hidden_states.is_cuda
                and hidden_states.numel() > 0
                and cache is None
                and not torch.compiler.is_compiling()
                and not torch.is_inference_mode_enabled()
                and not is_cuda_stream_capturing()
            )
            else None
        )
        tp_leases: list = []
        has_tp = tp_probe is not None
        if tp_probe is not None:
            dist_mod, tp_group = tp_probe
            n_ckpt_layers = sum(
                1 for layer in layers if getattr(layer, "gradient_checkpointing", False) and layer.training
            )
            if n_ckpt_layers > 0:
                if n_tokens >= _MIN_TP_ROWWISE_REPLAY_TOKENS and uses_direct_flash_replay():
                    for _ in range(2 * n_ckpt_layers):
                        lease = reserve_recompute_replay_bytes(hidden_states.device, out_bytes)
                        if lease is None:
                            break
                        tp_leases.append(lease)
                limits = torch.tensor(
                    [max_ckpt_chains, len(tp_leases)], device=hidden_states.device, dtype=torch.int64
                )
                dist_mod.all_reduce(limits, op=dist_mod.ReduceOp.MIN, group=tp_group)
                max_ckpt_chains, agreed_tp_slots = (int(v) for v in limits.tolist())
                while len(tp_leases) > agreed_tp_slots:
                    tp_leases.pop().release()

        # Precompute deterministic per-layer chaining flags so remaining unchained down_proj counts are exact.
        return_pair_flags = [False] * n_layers
        ckpt_chained = 0
        if can_chain_any:
            for i in range(n_layers - 1):
                if _can_chain_boundary(layers[i], layers[i + 1], hidden_states):
                    next_is_ckpt = (
                        grad_enabled
                        and getattr(layers[i + 1], "gradient_checkpointing", False)
                        and layers[i + 1].training
                    )
                    rp = (not next_is_ckpt) or (ckpt_chained < max_ckpt_chains)
                    if rp:
                        return_pair_flags[i] = True
                        if next_is_ckpt:
                            ckpt_chained += 1

        unchained_from = [0] * (n_layers + 1)
        ckpt_from = [0] * (n_layers + 1)
        full_attn_from = [0] * (n_layers + 1)
        layer_types = getattr(self.config, "layer_types", None)
        for i in range(n_layers - 1, -1, -1):
            is_ckpt_i = (
                1
                if (grad_enabled and getattr(layers[i], "gradient_checkpointing", False) and layers[i].training)
                else 0
            )
            ckpt_from[i] = ckpt_from[i + 1] + is_ckpt_i
            unchained_from[i] = unchained_from[i + 1] + (is_ckpt_i if not return_pair_flags[i] else 0)
            is_full_i = 1 if (is_ckpt_i and (layer_types is None or layer_types[i] == "full_attention")) else 0
            full_attn_from[i] = full_attn_from[i + 1] + is_full_i

        if tp_leases:
            needed_tp_slots = ckpt_from[0] + unchained_from[0]
            while len(tp_leases) > needed_tp_slots:
                tp_leases.pop().release()

        itemsize = hidden_states.element_size()
        head_dim = int(getattr(self.config, "head_dim", 128) or 128)
        n_q_heads = int(getattr(self.config, "num_attention_heads", 0) or 0)
        n_kv_heads = int(getattr(self.config, "num_key_value_heads", 0) or 0)
        tp_world = tp_probe[1].size() if (tp_probe is not None and hasattr(tp_probe[1], "size")) else 1
        local_q = max(1, n_q_heads // max(1, tp_world)) if n_q_heads > 0 else 0
        local_kv = max(1, n_kv_heads // max(1, tp_world)) if n_kv_heads > 0 else 0
        qkv_per_layer = n_tokens * (((2 * local_q + 2 * local_kv) * head_dim) * itemsize + (local_q + local_kv) * 4)
        fa_per_layer = n_tokens * (local_q * head_dim * itemsize + local_q * 4)
        inter_size = int(getattr(self.config, "intermediate_size", 0) or 0)
        local_inter = max(1, inter_size // max(1, tp_world)) if inter_size > 0 else 0
        gate_up_per_layer = n_tokens * local_inter * itemsize

        if (
            _can_cudagraph_glimmer_trunk(
                self,
                layers,
                hidden_states,
                position_embeddings,
                position_ids,
                position_ids_was_none,
                causal_mask_mapping,
                unpad_indices,
                has_tp,
                layer_kwargs,
            )
            and position_embeddings is not None
        ):
            graphed_out = _try_run_graphed_glimmer_trunk(
                self,
                layers,
                hidden_states,
                position_embeddings,
                return_pair_flags,
                layer_kwargs,
            )
            if graphed_out is not None:
                return BaseModelOutputWithPast(last_hidden_state=graphed_out)

        step_state = {
            "has_tp": has_tp,
            "tp_leases": tp_leases,
            "qkv_margin": 0,
            "fa_margin": 0,
            "gate_up_margin": 0,
            "o_proj_margin": 0,
        }
        prev_step_state = getattr(_glimmer_replay_tls, "state", None)
        _glimmer_replay_tls.state = step_state
        prev_mlp_out: torch.Tensor | None = None
        prev_post_ffn_norm: nn.Module | None = None
        try:
            for i, decoder_layer in enumerate(layers):
                if grad_enabled and getattr(decoder_layer, "gradient_checkpointing", False):
                    _install_rng_free_ckpt(decoder_layer)
                rem_ckpt_layers = ckpt_from[i + 1]
                rem_unchained = unchained_from[i]
                rem_full_attn = full_attn_from[i + 1]
                is_full_layer = layer_types is None or layer_types[i] == "full_attention"
                down_reserve = 0 if has_tp else rem_unchained * out_bytes
                # FLOP/byte priority: down_proj (unchained) > full-attn FA4 > QKV > gate_up > sliding-attn FA4 > o_proj.
                step_state["qkv_margin"] = down_reserve + full_attn_from[i] * fa_per_layer
                if is_full_layer:
                    step_state["fa_margin"] = down_reserve
                else:
                    step_state["fa_margin"] = (
                        down_reserve
                        + rem_full_attn * fa_per_layer
                        + rem_ckpt_layers * qkv_per_layer
                        + ckpt_from[i] * gate_up_per_layer
                    )
                step_state["gate_up_margin"] = (
                    down_reserve + rem_full_attn * fa_per_layer + rem_ckpt_layers * qkv_per_layer
                )
                step_state["o_proj_margin"] = (
                    down_reserve
                    + rem_full_attn * fa_per_layer
                    + rem_ckpt_layers * qkv_per_layer
                    + ckpt_from[i] * gate_up_per_layer
                )
                layer_mask = causal_mask_mapping[self.config.layer_types[i]]
                layer_pos_emb = position_embeddings if self.config.layer_rope_theta[i] else None
                return_pair = return_pair_flags[i]
                if prev_mlp_out is not None:
                    # Pass prev_mlp_out as a top-level positional tensor so reentrant CheckpointFunction saves both
                    # residual inputs and propagates gradients through both branches.
                    out = decoder_layer(
                        hidden_states,
                        layer_pos_emb,
                        layer_mask,
                        layer_position_ids,
                        cache,
                        prev_mlp_out,
                        _return_residual_pair=return_pair,
                        _prev_post_ffn_norm=prev_post_ffn_norm,
                        **layer_kwargs,
                    )
                elif return_pair:
                    out = decoder_layer(
                        hidden_states,
                        attention_mask=layer_mask,
                        position_embeddings=layer_pos_emb,
                        position_ids=layer_position_ids,
                        cache=cache,
                        _return_residual_pair=True,
                        **layer_kwargs,
                    )
                else:
                    out = decoder_layer(
                        hidden_states,
                        attention_mask=layer_mask,
                        position_embeddings=layer_pos_emb,
                        position_ids=layer_position_ids,
                        cache=cache,
                        **layer_kwargs,
                    )
                if return_pair:
                    hidden_states, prev_mlp_out = out
                    prev_post_ffn_norm = decoder_layer.post_feedforward_layernorm
                else:
                    hidden_states = out
                    prev_mlp_out = None
                    prev_post_ffn_norm = None
        finally:
            _glimmer_replay_tls.state = prev_step_state
            while tp_leases:
                tp_leases.pop().release()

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
        return BaseModelOutputWithPast(last_hidden_state=hidden_states, cache=cache)

    setattr(forward, _MODEL_FORWARD_ATTR, True)
    setattr(forward, USES_UNPAD_STATS_ATTR, True)
    return forward


def _build_vlm_model_forward(original):
    """Defer ``embed_tokens`` on text-only VLM forwards into ``MuseGlimmerTextModel`` so pre-embed unpadding skips
    dead padding tokens and avoids cloning/mask-scattering ``input_ids``."""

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
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.LongTensor | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        video_grid_thw: torch.LongTensor | None = None,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        use_cache_eff = bool(getattr(self.config, "use_cache", False)) if use_cache is None else bool(use_cache)
        if (
            uses_muse_glimmer_kernels()
            and inputs_embeds is None
            and input_ids is not None
            and pixel_values is None
            and pixel_values_videos is None
            and not mm_encoder_outputs
            and cache is None
            and not use_cache_eff
            and kwargs.get("return_dict") is not False
            and getattr(self.config, "use_return_dict", True)
            and getattr(self.language_model.config, "use_return_dict", True)
            and getattr(self.language_model, "embed_tokens", None) is self.get_input_embeddings()
            and getattr(type(self.language_model).forward, _MODEL_FORWARD_ATTR, False)
        ):
            clamp_ids = (
                getattr(self.config, "image_token_id", None),
                getattr(self.config, "video_token_id", None),
            )
            outputs = self.language_model(
                input_ids=input_ids,
                position_ids=position_ids,
                attention_mask=attention_mask,
                cache=cache,
                inputs_embeds=None,
                use_cache=use_cache,
                **{_VLM_CLAMP_IDS_KWARG: clamp_ids},
                **kwargs,
            )
            return modeling_muse_glimmer.MuseGlimmerModelOutputWithPast(
                **outputs, image_outputs=None, video_outputs=None
            )
        return original(
            self,
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            pixel_values_videos=pixel_values_videos,
            video_grid_thw=video_grid_thw,
            mm_encoder_outputs=mm_encoder_outputs,
            **kwargs,
        )

    setattr(forward, _VLM_MODEL_FORWARD_ATTR, True)
    return forward


def _collect_muse_glimmer_warmup_units(model: nn.Module) -> list[Callable[[], None]]:
    """Collect reachable Muse Glimmer Triton warm-up units so :func:`warm_registered_kernels` pools and rank-rotates
    them together with head/CE warm-ups across ranks. Rank-local, no collective."""
    if not uses_muse_glimmer_kernels() or not torch.cuda.is_available():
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
    by_device: dict[tuple[torch.device, torch.dtype], tuple[set, set, set, set, list[bool], set, set]] = {}

    def _bucket(device: torch.device, dtype: torch.dtype):
        return by_device.setdefault((device, dtype), (set(), set(), set(), set(), [False, False], set(), set()))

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

    for module in model.modules():
        if isinstance(module, modeling_muse_glimmer.MuseGlimmerTextDecoderLayer):
            post_w = getattr(module.post_attention_layernorm, "weight", None)
            pre_w = getattr(module.pre_feedforward_layernorm, "weight", None)
            if (
                post_w is not None
                and pre_w is not None
                and post_w.dtype in _SUPPORTED_DTYPES
                and post_w.dtype == pre_w.dtype
                and _is_plain_tensor(post_w)
                and _is_plain_tensor(pre_w)
                and (dev := _target_dev(post_w)) is not None
            ):
                bkt = _bucket(dev, post_w.dtype)
                bkt[0].add(
                    (
                        post_w.numel(),
                        float(module.post_attention_layernorm.eps),
                        float(module.pre_feedforward_layernorm.eps),
                    )
                )
                bkt[4][0] |= post_w.requires_grad or pre_w.requires_grad
                bkt[4][1] |= (not post_w.requires_grad) and (not pre_w.requires_grad)
            ffn_w = getattr(module.post_feedforward_layernorm, "weight", None)
            if (
                ffn_w is not None
                and ffn_w.dtype in _SUPPORTED_DTYPES
                and _is_plain_tensor(ffn_w)
                and (dev := _target_dev(ffn_w)) is not None
            ):
                bkt = _bucket(dev, ffn_w.dtype)
                bkt[1].add((ffn_w.numel(), float(module.post_feedforward_layernorm.eps)))
                bkt[4][0] |= ffn_w.requires_grad
                bkt[4][1] |= not ffn_w.requires_grad
            in_w = getattr(module.input_layernorm, "weight", None)
            if (
                in_w is not None
                and in_w.dtype in _SUPPORTED_DTYPES
                and _is_plain_tensor(in_w)
                and (dev := _target_dev(in_w)) is not None
            ):
                bkt = _bucket(dev, in_w.dtype)
                bkt[2].add((in_w.numel(), float(module.input_layernorm.eps)))
                bkt[4][0] |= in_w.requires_grad
                bkt[4][1] |= not in_w.requires_grad
            # Only warm qk_rms_norm_rope_bthd when self_attn is unwrapped MuseGlimmerTextAttention and not CP=2
            # (Ulysses CP wraps self_attn after load_whole_model and never calls our BTHD QK-norm/RoPE kernel).
            attn_mod = getattr(module, "self_attn", None)
            if hints.is_cp_mode is not True and type(attn_mod) is modeling_muse_glimmer.MuseGlimmerTextAttention:
                q_base = getattr(attn_mod.q_proj, "base_layer", attn_mod.q_proj)
                k_base = getattr(attn_mod.k_proj, "base_layer", attn_mod.k_proj)
                q_w = getattr(q_base, "weight", None)
                k_w = getattr(k_base, "weight", None)
                if (
                    q_w is not None
                    and k_w is not None
                    and q_w.dtype in _SUPPORTED_DTYPES
                    and (dev := _target_dev(q_w)) is not None
                ):
                    mesh = getattr(q_w, "device_mesh", None)
                    mesh_dims = getattr(mesh, "mesh_dim_names", None) or ()
                    tp_size = mesh["tp"].size() if "tp" in mesh_dims else 1
                    n_q = q_w.shape[0] // (attn_mod.head_dim * tp_size)
                    n_k = k_w.shape[0] // (attn_mod.head_dim * tp_size)
                    if n_q > 0 and n_k > 0:
                        _bucket(dev, q_w.dtype)[3].add((n_q, n_k, attn_mod.head_dim, float(attn_mod.qk_norm.eps)))
            o_mod = getattr(attn_mod, "o_proj", None)
            if o_mod is not None:
                o_info = _extract_fusable_lora_proj(o_mod)
                if (
                    o_info is not None
                    and o_info[1] is None
                    and o_info[0].dtype in _SUPPORTED_DTYPES
                    and (dev := _target_dev(o_info[0])) is not None
                ):
                    w_base, _, w_a, _, _ = o_info
                    cols = w_base.shape[1]
                    rank = w_a.shape[0]
                    if cols > 0 and cols % SWIGLU_LORA_K_ALIGN == 0 and 1 <= rank <= MAX_SWIGLU_LORA_RANK:
                        _bucket(dev, w_base.dtype)[6].add((cols, rank, w_a.dtype))
            mlp_mod = getattr(module, "mlp", None)
            down_mod = getattr(mlp_mod, "down_proj", None)
            if down_mod is not None:
                down_info = _extract_fusable_lora_proj(down_mod)
                if (
                    down_info is not None
                    and down_info[1] is None
                    and down_info[0].dtype in _SUPPORTED_DTYPES
                    and (dev := _target_dev(down_info[0])) is not None
                ):
                    w_base, _, w_a, _, _ = down_info
                    cols = w_base.shape[1]
                    rank = w_a.shape[0]
                    if cols > 0 and cols % SWIGLU_LORA_K_ALIGN == 0 and 1 <= rank <= MAX_SWIGLU_LORA_RANK:
                        _bucket(dev, w_base.dtype)[5].add((cols, rank, w_a.dtype))

    warm_no_grad = hints.needs_no_grad is not False
    # Under run-scoped WarmupHints, warm_softcap_ce_kernels already warms fused_scale_softcap when needed; skip the
    # duplicate compile here while keeping standalone warm_muse_glimmer calls self-contained.
    warm_softcap = hints.needs_full_logits is None
    units = []
    for (device, dtype), (sandwich, post_res, centered, attn_heads, flags, swiglu_lora, sig_gate_lora) in sorted(
        by_device.items(), key=str
    ):
        if hints.use_peft is True:
            warm_train, warm_frozen = False, True
        elif hints.use_peft is False:
            warm_train, warm_frozen = True, False
        else:
            warm_train, warm_frozen = flags[0], flags[1]
            if not (warm_train or warm_frozen):
                warm_train = warm_frozen = True
        units.extend(
            build_muse_glimmer_warmup_units(
                device,
                dtype,
                dtype,
                sandwich,
                post_res,
                warm_trainable=warm_train,
                warm_frozen=warm_frozen,
                warm_frozen_l0=hints.input_requires_grad is not True,
                warm_softcap=warm_softcap,
                warm_no_grad=warm_no_grad,
                swiglu_lora_layouts=swiglu_lora,
                sigmoid_gate_lora_layouts=sig_gate_lora,
            )
        )
        centered_single_pass = {(h, e) for (h, e) in centered if h <= MAX_SINGLE_PASS_NORM}
        units.extend(
            build_centered_norm_warmup_units(
                device,
                dtype,
                dtype,
                centered_single_pass,
                warm_trainable=warm_train,
                warm_frozen=warm_frozen,
                warm_no_grad=warm_no_grad,
            )
        )
        units.extend(
            build_qk_rope_warmup_units(
                device,
                dtype,
                attn_heads,
                warm_no_grad=warm_no_grad,
                max_batch_size=hints.max_batch_size,
                min_batch_size=hints.min_batch_size,
                per_row_position_ids=hints.per_row_position_ids,
            )
        )
        if centered:
            h_warm = max(h for h, _ in centered)
            if warm_frozen and dtype in (torch.bfloat16, torch.float16):
                r_lora = hints.lora_rank or 64
                for r_tot, add_w in ((3 * r_lora, False), (3 * r_lora, True), (2 * r_lora, False)):

                    def _warm_lora_da(dev=device, dt=dtype, h=h_warm, r=r_tot, aw=add_w):
                        x_t = torch.zeros((2048, h), device=dev, dtype=dt)
                        w_t = torch.zeros((h,), device=dev, dtype=dt)
                        rstd_t = torch.ones((2048,), device=dev, dtype=torch.float32)
                        dh_t = torch.zeros((2048, r), device=dev, dtype=dt)
                        centered_rms_norm_lora_da_bwd(x_t, w_t, rstd_t, dh_t, a_param_dtype=dt, add_in_weight_dtype=aw)

                    units.append(_warm_lora_da)
            if warm_train:
                for add_w in (False, True):

                    def _warm_scale(dev=device, dt=dtype, h=h_warm, aw=add_w):
                        x_t = torch.zeros((64, h), device=dev, dtype=dt)
                        w_t = torch.zeros((h,), device=dev, dtype=dt)
                        rstd_t = torch.ones((64,), device=dev, dtype=torch.float32)
                        centered_rms_norm_scale_with_rstd(x_t, w_t, rstd_t, add_in_weight_dtype=aw)

                    units.append(_warm_scale)
    return units


def warm_muse_glimmer(model: nn.Module) -> None:
    """Compile reachable Muse Glimmer Triton kernels on one synthetic row. Rank-local, no collective."""
    for unit in rotate_units_for_local_rank(_collect_muse_glimmer_warmup_units(model)):
        unit()


def apply_muse_glimmer_patches() -> None:
    """Idempotent."""
    rms = modeling_muse_glimmer.MuseGlimmerRMSNorm
    if not getattr(rms.forward, _PATCHED_ATTR, False):
        verify_upstream_parameters(rms.forward, ("self", "hidden_states"), "_rms_norm_forward")
        setattr(_rms_norm_forward, _PATCHED_ATTR, True)
        patch_layer_forward(rms, _rms_norm_forward)

    centered = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm
    if not getattr(centered.forward, _PATCHED_ATTR, False):
        verify_upstream_parameters(centered.forward, ("self", "x"), "_centered_rms_norm_forward")
        setattr(_centered_rms_norm_forward, _PATCHED_ATTR, True)
        patch_layer_forward(centered, _centered_rms_norm_forward)

    mlp = modeling_muse_glimmer.MuseGlimmerTextMLP
    if not getattr(mlp.forward, _PATCHED_ATTR, False):
        verify_upstream_parameters(mlp.forward, ("self", "x"), "_mlp_forward")
        setattr(_mlp_forward, _PATCHED_ATTR, True)
        patch_layer_forward(mlp, _mlp_forward)

    attn = modeling_muse_glimmer.MuseGlimmerTextAttention
    if not getattr(attn.forward, _PATCHED_ATTR, False):
        verify_upstream_parameters(
            attn.forward,
            ("self", "hidden_states", "position_embeddings", "attention_mask", "cache", "kwargs"),
            "_attention_forward",
        )
        setattr(_attention_forward, _PATCHED_ATTR, True)
        patch_layer_forward(attn, _attention_forward)

    layer = modeling_muse_glimmer.MuseGlimmerTextDecoderLayer
    if not getattr(layer.forward, _PATCHED_ATTR, False):
        verify_upstream_parameters(
            layer.forward,
            ("self", "hidden_states", "position_embeddings", "attention_mask", "position_ids", "cache", "kwargs"),
            "_decoder_layer_forward",
        )
        setattr(_decoder_layer_forward, _PATCHED_ATTR, True)
        patch_layer_forward(layer, _decoder_layer_forward)

    model_cls = modeling_muse_glimmer.MuseGlimmerTextModel
    if not getattr(model_cls.forward, _MODEL_FORWARD_ATTR, False):
        verify_upstream_parameters(
            model_cls.forward,
            ("self", "input_ids", "attention_mask", "position_ids", "cache", "inputs_embeds", "use_cache", "kwargs"),
            "_model_forward",
        )
        patch_layer_forward(model_cls, _build_model_forward(model_cls.forward))

    vlm_cls = modeling_muse_glimmer.MuseGlimmerModel
    if not getattr(vlm_cls.forward, _VLM_MODEL_FORWARD_ATTR, False):
        verify_upstream_parameters(
            vlm_cls.forward,
            (
                "self",
                "input_ids",
                "attention_mask",
                "position_ids",
                "cache",
                "inputs_embeds",
                "use_cache",
                "pixel_values",
                "image_grid_thw",
                "pixel_values_videos",
                "video_grid_thw",
                "mm_encoder_outputs",
                "kwargs",
            ),
            "_vlm_model_forward",
        )
        patch_layer_forward(vlm_cls, _build_vlm_model_forward(vlm_cls.forward))

    register_kernel_warmup_units(_collect_muse_glimmer_warmup_units)
