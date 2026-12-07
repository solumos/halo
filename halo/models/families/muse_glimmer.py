"""Muse Glimmer family patches behind ``HALO_MUSE_GLIMMER_KERNELS``: native weightless RMSNorm, fused ``(1 + w)``
centered sandwich norms + residual-add blocks, fused BTHD QK-norm + ``qk_scale_factor`` + RoPE/NoPE with direct Flash
dispatch, fused sigmoid output gate, fused MLP SwiGLU + FSDP2-safe stacked ``gate_up``, and fused multi-projection
LoRA. Unsupported calls fall back cleanly to upstream's forwards."""

from __future__ import annotations

import logging
import os

import torch
import torch.nn.functional as F
from torch import nn
from torch.autograd.function import once_differentiable
from transformers.integrations import flash_attention
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.env import env_flag
from halo.hardware import supports_flash_attention
from halo.kernels.fused_glu import GluCombine, fused_glu_enabled
from halo.kernels.inkling2_glu import (
    fused_sigmoid_gate_mul,
    supports_fused_sigmoid_gate_mul,
    warm_inkling2_glu_kernels,
)
from halo.kernels.muse_glimmer import (
    MAX_SINGLE_PASS_NORM,
    MAX_SWIGLU_LORA_RANK,
    SWIGLU_LORA_K_ALIGN,
    build_muse_glimmer_warmup_units,
    centered_rms_norm_residual_add,
    centered_rms_norm_residual_add_centered_rms_norm,
    silu_mul_bwd_lora,
    silu_mul_lora_a_fwd,
)
from halo.kernels.muse_spark import centered_rms_norm, qk_rms_norm_rope_bthd
from halo.models.attention.backend_setup import resolve_direct_flash_call
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters

logger = logging.getLogger(__name__)

UPSTREAM_RMS_NORM_FORWARD = modeling_muse_glimmer.MuseGlimmerRMSNorm.forward
UPSTREAM_CENTERED_RMS_NORM_FORWARD = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm.forward
UPSTREAM_MLP_FORWARD = modeling_muse_glimmer.MuseGlimmerTextMLP.forward
UPSTREAM_ATTENTION_FORWARD = modeling_muse_glimmer.MuseGlimmerTextAttention.forward
UPSTREAM_DECODER_LAYER_FORWARD = modeling_muse_glimmer.MuseGlimmerTextDecoderLayer.forward

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_SILU_MUL = GluCombine.silu()
_MAX_QK_HALF_DIM = 1024
_FUSED_ATTN_STACK_MIN_ROWS = 4096
# MLP gate+up weights are 532 MiB combined at H=6656, M=19968; stacking only pays off once activation traffic dominates.
_FUSED_MLP_STACK_MIN_ROWS = 16384
# Below 2048 rows, act [T, 19968] fits in L2 so cuBLAS lora_A matches fused fwd; backward still fuses at every T.
_SWIGLU_LORA_FWD_MIN_ROWS = 2048
_FLASH_EXPLICIT_KEYS = frozenset(("is_causal", "sliding_window", "dropout", "softmax_scale", "layer_idx", "head_mask"))
_PATCHED_ATTR = "_halo_muse_glimmer_patched"

_zero_1_cache: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}


def _rotated_for_local_rank(items: list) -> list:
    """Rotate warm-up units by ``LOCAL_RANK`` so ranks sharing ``TRITON_CACHE_DIR`` compile distinct kernels in
    parallel."""
    if len(items) <= 1:
        return items
    try:
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    except ValueError:
        local_rank = 0
    try:
        local_world = int(os.environ.get("LOCAL_WORLD_SIZE", "0"))
    except ValueError:
        local_world = 0
    if local_world <= 1:
        return items
    shift = ((local_rank % local_world) * len(items)) // local_world
    return items[shift:] + items[:shift]


def uses_muse_glimmer_kernels() -> bool:
    """Read per call, so a test or an A/B toggles without reinstalling."""
    return env_flag("HALO_MUSE_GLIMMER_KERNELS", True)


def _cached_zero_1(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (device, dtype)
    z = _zero_1_cache.get(key)
    if z is None:
        z = torch.zeros((1, 1), device=device, dtype=dtype)
        _zero_1_cache[key] = z
    return z


def _is_plain_tensor(tensor: torch.Tensor) -> bool:
    return (
        type(tensor) in (torch.Tensor, nn.Parameter)
        and not hasattr(tensor, "_local_tensor")
        and type(tensor.data) is torch.Tensor
    )


def _is_fsdp_hook(hook) -> bool:
    mod = getattr(hook, "__module__", None) or getattr(type(hook), "__module__", "")
    return isinstance(mod, str) and mod.startswith("torch.distributed.fsdp")


def _has_non_fsdp_hooks(module: nn.Module) -> bool:
    for table in (
        module._forward_hooks,
        module._forward_pre_hooks,
        module._backward_hooks,
        module._backward_pre_hooks,
    ):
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
    if _has_non_fsdp_hooks(proj) or getattr(proj, "merged", False) or getattr(proj, "disable_adapters", False):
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


class _FusedStackedLinear(torch.autograd.Function):
    """Fused multi-output linear saving original weights rather than the concatenated buffer (FSDP2-reshard safe)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, *weights: torch.Tensor) -> torch.Tensor:
        w_cat = torch.cat(weights, dim=0)
        ctx.save_for_backward(x, *weights)
        ctx.out_sizes = tuple(w.shape[0] for w in weights)
        return F.linear(x, w_cat)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        saved = ctx.saved_tensors
        x, weights = saved[0], saved[1:]
        if grad_out.dtype != x.dtype:
            grad_out = grad_out.to(x.dtype)
        dx: torch.Tensor | None = None
        if ctx.needs_input_grad[0]:
            w_cat = torch.cat(weights, dim=0)
            dx = torch.matmul(grad_out, w_cat)
            del w_cat
        needs_w = ctx.needs_input_grad[1:]
        if any(needs_w):
            go_2d = grad_out.reshape(-1, grad_out.shape[-1])
            if 0 in go_2d.stride():
                go_2d = go_2d.contiguous()
            x_2d = x.reshape(-1, x.shape[-1])
            if 0 in x_2d.stride():
                x_2d = x_2d.contiguous()
            dw_cat = torch.mm(go_2d.T, x_2d)
            dw_parts = dw_cat.split(ctx.out_sizes, dim=0)
            d_weights = tuple(part if req else None for part, req in zip(dw_parts, needs_w, strict=True))
        else:
            d_weights = (None,) * len(weights)
        return (dx, *d_weights)


class _FusedMultiProjLoRA(torch.autograd.Function):
    """Fused K-way linear + single-adapter LoRA (plus optional hook-free frozen sibling linears sharing ``x``) with one
    ``[sum(r), H]`` ``lora_A`` GEMM, write-only ``addmm_``, and direct FP32 Tensor-Core backward epilogues."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, scales: tuple[float, ...], n_frozen: int, *tensors: torch.Tensor):
        k = len(scales)
        base_w = tensors[:k]
        lora_a = tensors[k : 2 * k]
        lora_b = tensors[2 * k : 3 * k]
        frozen_w = tensors[3 * k : 3 * k + n_frozen]
        x_shape = x.shape
        x_2d = x.reshape(-1, x_shape[-1])
        a_param_dtype = lora_a[0].dtype
        compute_dtype = _resolve_lora_dtype(x, a_param_dtype)
        x_lora = x_2d if x_2d.dtype == compute_dtype else x_2d.to(compute_dtype)
        ranks = tuple(a.shape[0] for a in lora_a)
        if a_param_dtype != compute_dtype:
            a_cat = torch.empty((sum(ranks), lora_a[0].shape[1]), device=lora_a[0].device, dtype=compute_dtype)
            torch.cat(lora_a, dim=0, out=a_cat)
        else:
            a_cat = torch.cat(lora_a, dim=0)
        h_all = F.linear(x_lora, a_cat)
        h_parts = h_all.split(ranks, dim=-1)

        outs = []
        b_cast = []
        out_prefix = x_shape[:-1]
        use_lora_first = x_2d.shape[0] >= _FUSED_ATTN_STACK_MIN_ROWS
        zero_1 = _cached_zero_1(x_2d.device, x_2d.dtype) if use_lora_first else None
        for w_base, h_i, b_w, scale_i in zip(base_w, h_parts, lora_b, scales, strict=True):
            b_c = b_w if b_w.dtype == compute_dtype else b_w.to(compute_dtype)
            b_cast.append(b_c)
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
        for w_f in frozen_w:
            x_f = x_2d if x_2d.dtype == w_f.dtype else x_2d.to(w_f.dtype)
            outs.append(F.linear(x_f, w_f).view(*out_prefix, w_f.shape[0]))
        ctx.save_for_backward(x_lora, h_all, a_cat, *base_w, *b_cast, *frozen_w)
        ctx.k = k
        ctx.n_frozen = n_frozen
        ctx.x_shape = x_shape
        ctx.x_dtype = x.dtype
        ctx.a_param_dtype = a_param_dtype
        ctx.compute_dtype = compute_dtype
        ctx.ranks = ranks
        ctx.scales = scales
        return tuple(outs)

    @staticmethod
    @once_differentiable
    def backward(ctx, *raw_grads):
        k = ctx.k
        n_frozen = ctx.n_frozen
        saved = ctx.saved_tensors
        x_lora, h_all, a_cat = saved[0], saved[1], saved[2]
        base_weights = saved[3 : 3 + k]
        b_weights = saved[3 + k : 3 + 2 * k]
        frozen_weights = saved[3 + 2 * k : 3 + 2 * k + n_frozen]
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
        fp32_out = _supports_fp32_out_mm(x_lora.device, compute_dtype, a_param_dtype)
        zero_1 = _cached_zero_1(x_lora.device, x_lora.dtype) if any_scaled else None
        zero_fp32 = _cached_zero_1(x_lora.device, torch.float32) if (any_scaled and fp32_out) else None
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
            if fp32_out:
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
            if (
                dh_cat is not None
                and x_lora.shape[0] >= _FUSED_ATTN_STACK_MIN_ROWS
                and compute_dtype == x_dtype
                and all(w.dtype == compute_dtype for w in all_base_weights)
            ):
                dx_2d = torch.mm(dh_cat, a_cat)
                for g_2d, w_base in zip(grads_2d, all_base_weights, strict=True):
                    if g_2d is None:
                        continue
                    g_c = g_2d if g_2d.dtype == w_base.dtype else g_2d.to(w_base.dtype)
                    dx_2d.addmm_(g_c, w_base)
            else:
                for g_2d, w_base in zip(grads_2d, all_base_weights, strict=True):
                    if g_2d is None:
                        continue
                    g_c = g_2d if g_2d.dtype == w_base.dtype else g_2d.to(w_base.dtype)
                    if dx_2d is None:
                        dx_2d = torch.mm(g_c, w_base)
                    elif w_base.dtype == dx_2d.dtype:
                        dx_2d.addmm_(g_c, w_base)
                    else:
                        dx_2d = dx_2d + torch.mm(g_c, w_base).to(dx_2d.dtype)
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
    """Fused single-projection linear + LoRA (``o_proj``, ``down_proj``) with in-place ``addmm_`` and FP32 grad out."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_base: torch.Tensor,
        w_a: torch.Tensor,
        w_b: torch.Tensor,
        scale: float,
    ) -> torch.Tensor:
        x_shape = x.shape
        x_2d = x.reshape(-1, x_shape[-1])
        a_param_dtype = w_a.dtype
        compute_dtype = _resolve_lora_dtype(x, a_param_dtype)
        x_lora = x_2d if x_2d.dtype == compute_dtype else x_2d.to(compute_dtype)
        a_c = w_a if w_a.dtype == compute_dtype else w_a.to(compute_dtype)
        b_c = w_b if w_b.dtype == compute_dtype else w_b.to(compute_dtype)
        h = F.linear(x_lora, a_c)
        if x_2d.shape[0] >= _FUSED_ATTN_STACK_MIN_ROWS and b_c.dtype == x_2d.dtype == w_base.dtype:
            zero_1 = _cached_zero_1(x_2d.device, x_2d.dtype)
            out = torch.mm(h, b_c.t()) if scale == 1.0 else torch.addmm(zero_1, h, b_c.t(), beta=0.0, alpha=scale)
            out.addmm_(x_2d, w_base.t())
        else:
            out = F.linear(x_2d, w_base)
            if b_c.dtype == out.dtype:
                out.addmm_(h, b_c.t(), beta=1.0, alpha=scale)
            else:
                out = out + (F.linear(h, b_c) * scale).to(out.dtype)
        ctx.save_for_backward(x_lora, h, a_c, w_base, b_c)
        ctx.x_shape = x_shape
        ctx.x_dtype = x.dtype
        ctx.a_param_dtype = a_param_dtype
        ctx.compute_dtype = compute_dtype
        ctx.scale = scale
        return out.view(*x_shape[:-1], w_base.shape[0])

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

        need_x, _, need_a, need_b, _ = ctx.needs_input_grad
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
            if dh is not None and x_lora.shape[0] >= _FUSED_ATTN_STACK_MIN_ROWS and compute_dtype == w_base.dtype:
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
        return dx, None, d_a, d_b, None


class _FusedSwiGLUDownProjLoRA(torch.autograd.Function):
    """Unified ``down_proj(silu(gate) * up)`` with single-adapter frozen-base LoRA: fuses ``silu_mul + lora_A`` in
    forward at ``T >= 2048``, drops saving ``act [T, M]`` for backward, keeps ``g_c @ w_base`` as a pure ``beta=0``
    cuBLAS GEMM, and fuses ``d_act_lora + d_a + silu_mul_bwd`` in one Triton pass."""

    @staticmethod
    def forward(
        ctx,
        gate: torch.Tensor,
        up: torch.Tensor,
        w_base: torch.Tensor,
        w_a: torch.Tensor,
        w_b: torch.Tensor,
        scale: float,
    ) -> torch.Tensor:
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
        if g_2d.shape[0] >= _SWIGLU_LORA_FWD_MIN_ROWS:
            act, h = silu_mul_lora_a_fwd(g_2d, u_2d, a_c)
        else:
            act = _SILU_MUL(g_2d, u_2d)
            h = F.linear(act, a_c)
            if h.dtype != compute_dtype:
                h = h.to(compute_dtype)
        if g_2d.shape[0] >= _FUSED_ATTN_STACK_MIN_ROWS and b_c.dtype == act.dtype == w_base.dtype:
            zero_1 = _cached_zero_1(act.device, act.dtype)
            out = torch.mm(h, b_c.t()) if scale == 1.0 else torch.addmm(zero_1, h, b_c.t(), beta=0.0, alpha=scale)
            out.addmm_(act, w_base.t())
        else:
            out = F.linear(act, w_base)
            if b_c.dtype == out.dtype:
                out.addmm_(h, b_c.t(), beta=1.0, alpha=scale)
            else:
                out = out + (F.linear(h, b_c) * scale).to(out.dtype)
        ctx.save_for_backward(g_2d, u_2d, h, a_c, w_base, b_c)
        ctx.g_shape = g_shape
        ctx.a_param_dtype = a_param_dtype
        ctx.compute_dtype = compute_dtype
        ctx.scale = scale
        return out.view(*g_shape[:-1], w_base.shape[0])

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        g_2d, u_2d, h, a_c, w_base, b_c = ctx.saved_tensors
        compute_dtype = ctx.compute_dtype
        a_param_dtype = ctx.a_param_dtype
        scale = ctx.scale
        need_g, need_u, _, need_a, need_b, _ = ctx.needs_input_grad
        if not (need_g or need_u or need_a or need_b):
            return None, None, None, None, None, None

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
            dact_base = None
            if need_g or need_u:
                go_c = go_2d if go_2d.dtype == w_base.dtype else go_2d.to(w_base.dtype)
                dact_base = torch.mm(go_c, w_base).contiguous()
            dg_2d, du_2d, d_a = silu_mul_bwd_lora(
                g_2d,
                u_2d,
                dact_base,
                dh,
                a_c,
                write_gate=need_g,
                write_up=need_u,
                write_a=need_a,
                a_param_dtype=a_param_dtype,
            )
            if dg_2d is not None:
                dg = dg_2d.view(ctx.g_shape)
            if du_2d is not None:
                du = du_2d.view(ctx.g_shape)
        return dg, du, None, d_a, d_b, None


def _project_swiglu_down_lora(proj: nn.Module, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    if gate.is_cuda and gate.numel() > 0 and gate.shape == up.shape and gate.dtype == up.dtype:
        info = _extract_fusable_lora_proj(proj)
        if info is not None and info[1] is None:
            w_base, _, w_a, w_b, scale = info
            compute_dtype = _resolve_lora_dtype(gate, w_a.dtype)
            cols = gate.shape[-1]
            rank = w_a.shape[0]
            if (
                gate.dtype == compute_dtype
                and compute_dtype in (torch.bfloat16, torch.float16)
                and cols % SWIGLU_LORA_K_ALIGN == 0
                and 1 <= rank <= MAX_SWIGLU_LORA_RANK
            ):
                if not torch.is_grad_enabled():
                    g_2d = gate.reshape(-1, cols).contiguous()
                    u_2d = up.reshape(-1, cols).contiguous()
                    a_c = (w_a if w_a.dtype == compute_dtype else w_a.to(compute_dtype)).contiguous()
                    b_c = w_b if w_b.dtype == compute_dtype else w_b.to(compute_dtype)
                    if g_2d.shape[0] >= _SWIGLU_LORA_FWD_MIN_ROWS:
                        act, h = silu_mul_lora_a_fwd(g_2d, u_2d, a_c)
                    else:
                        act = _SILU_MUL(g_2d, u_2d)
                        h = F.linear(act, a_c)
                    out = F.linear(act, w_base)
                    if b_c.dtype == out.dtype:
                        out.addmm_(h, b_c.t(), beta=1.0, alpha=scale)
                    else:
                        out = out + (F.linear(h, b_c) * scale).to(out.dtype)
                    return out.view(*gate.shape[:-1], w_base.shape[0])
                return _FusedSwiGLUDownProjLoRA.apply(gate, up, w_base, w_a, w_b, scale)
    return _project_single_lora(proj, _SILU_MUL(gate, up))


def _project_single_lora(proj: nn.Module, x: torch.Tensor) -> torch.Tensor:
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
        out = F.linear(x_2d, w_base)
        if b_c.dtype == out.dtype:
            out.addmm_(h, b_c.t(), beta=1.0, alpha=scale)
        else:
            out = out + (F.linear(h, b_c) * scale).to(out.dtype)
        return out.view(*x_shape[:-1], w_base.shape[0])
    return _FusedSingleProjLoRA.apply(x, w_base, w_a, w_b, scale)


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
        h_parts = F.linear(x_lora, a_cat).split(ranks, dim=-1)
        outs = []
        for w_base, h_i, b_w, scale_i in zip(base_w, h_parts, lora_b, scales, strict=True):
            b_c = b_w if b_w.dtype == compute_dtype else b_w.to(compute_dtype)
            out_i = F.linear(x_2d, w_base)
            if b_c.dtype == out_i.dtype:
                out_i.addmm_(h_i, b_c.t(), beta=1.0, alpha=scale_i)
            else:
                out_i = out_i + (F.linear(h_i, b_c) * scale_i).to(out_i.dtype)
            outs.append(out_i.view(*x_shape[:-1], w_base.shape[0]))
        for w_f in frozen_w:
            x_f = x_2d if x_2d.dtype == w_f.dtype else x_2d.to(w_f.dtype)
            outs.append(F.linear(x_f, w_f).view(*x_shape[:-1], w_f.shape[0]))
        return tuple(outs)
    return _FusedMultiProjLoRA.apply(x, scales, len(frozen_w), *base_w, *lora_a, *lora_b, *frozen_w)


def _can_stack_linears(x: torch.Tensor, projs: tuple[nn.Module, ...], *, min_rows: int) -> bool:
    """True when plain bias-free CUDA linears can share one stacked GEMM (FSDP2-reshard safe, TP-safe)."""
    if not x.is_cuda or (x.numel() // x.shape[-1]) < min_rows or torch.is_autocast_enabled("cuda"):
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

    lora_outs = _project_multi_lora((self.gate_proj, self.up_proj), x)
    if lora_outs is not None:
        return _project_swiglu_down_lora(self.down_proj, lora_outs[0], lora_outs[1])
    if (
        _can_stack_linears(x, (self.gate_proj, self.up_proj), min_rows=_FUSED_MLP_STACK_MIN_ROWS)
        and self.gate_proj.weight.shape == self.up_proj.weight.shape
    ):
        packed = _FusedStackedLinear.apply(x, self.gate_proj.weight, self.up_proj.weight)
        return self.down_proj(_SILU_MUL.packed(packed))
    gate = self.gate_proj(x)
    up = self.up_proj(x)
    if gate.dtype in _SUPPORTED_DTYPES and up.dtype == gate.dtype:
        return self.down_proj(_SILU_MUL(gate, up))
    return self.down_proj(self.act_fn(gate) * up)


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
    module: nn.Module, hidden_states: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # Support 4-way LoRA (if gate_proj is adapted), 3-way LoRA + folded frozen gate_proj (release LoRA recipe),
    # 3-way LoRA + hooked gate_proj fallback, and stacked plain linears.
    four = _project_multi_lora((module.q_proj, module.k_proj, module.v_proj, module.gate_proj), hidden_states)
    if four is not None:
        return four
    three_plus_gate = _project_multi_lora(
        (module.q_proj, module.k_proj, module.v_proj), hidden_states, frozen_projs=(module.gate_proj,)
    )
    if three_plus_gate is not None:
        return three_plus_gate
    three = _project_multi_lora((module.q_proj, module.k_proj, module.v_proj), hidden_states)
    if three is not None:
        return three[0], three[1], three[2], module.gate_proj(hidden_states)
    if _can_stack_linears(
        hidden_states,
        (module.q_proj, module.k_proj, module.v_proj, module.gate_proj),
        min_rows=_FUSED_ATTN_STACK_MIN_ROWS,
    ):
        weights = (module.q_proj.weight, module.k_proj.weight, module.v_proj.weight, module.gate_proj.weight)
        packed = _FusedStackedLinear.apply(hidden_states, *weights)
        return packed.split(tuple(w.shape[0] for w in weights), dim=-1)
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

    q_raw, k_raw, v_raw, gate_logits = _project_attn_qkv_gate(self, hidden_states)
    cos, sin = position_embeddings if position_embeddings is not None else (None, None)
    query_states, key_states = qk_rms_norm_rope_bthd(
        q_raw.view(hidden_shape),
        k_raw.view(hidden_shape),
        cos,
        sin,
        self.qk_norm.eps,
        float(self.qk_scale_factor),
        orthogonal_rope=True,
    )
    del q_raw, k_raw
    value_states = v_raw.view(hidden_shape)

    attention_interface = modeling_muse_glimmer.ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, modeling_muse_glimmer.eager_attention_forward
    )
    if (
        cache is None
        and kwargs.get("head_mask") is None
        and not kwargs.get("output_attentions", False)
        and attention_interface is flash_attention.flash_attention_forward
    ):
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
            if is_varlen:
                total_tokens = batch_size * seq_length
                attn_output = flash_fn(
                    query_states.view(total_tokens, -1, self.head_dim),
                    key_states.view(total_tokens, -1, self.head_dim),
                    value_states.view(total_tokens, -1, self.head_dim),
                    **call_kwargs,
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
    if supports_fused_sigmoid_gate_mul(attn_output, gate_logits):
        attn_output = fused_sigmoid_gate_mul(attn_output, gate_logits)
    else:
        attn_output = attn_output * torch.sigmoid(gate_logits)
    attn_output = _project_single_lora(self.o_proj, attn_output)
    return attn_output, attn_weights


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
    if not uses_muse_glimmer_kernels() or not hidden_states.is_cuda or hidden_states.numel() == 0:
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
    post_attn = self.post_attention_layernorm
    pre_ffn = self.pre_feedforward_layernorm
    if (
        isinstance(post_attn, modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm)
        and isinstance(pre_ffn, modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm)
        and _is_centered_norm_fusable(post_attn, hidden_states)
        and _is_centered_norm_fusable(pre_ffn, residual)
        and post_attn.weight.dtype == pre_ffn.weight.dtype
        and residual.dtype == hidden_states.dtype
        and residual.shape == hidden_states.shape
    ):
        width = post_attn.weight.numel()
        res_out, norm_out = centered_rms_norm_residual_add_centered_rms_norm(
            residual.reshape(-1, width),
            hidden_states.reshape(-1, width),
            post_attn.weight,
            pre_ffn.weight,
            float(post_attn.eps),
            float(pre_ffn.eps),
        )
        residual = res_out.view(residual.shape)
        hidden_states = norm_out.view(residual.shape)
    else:
        hidden_states = post_attn(hidden_states)
        residual = residual + hidden_states
        hidden_states = pre_ffn(residual)

    hidden_states = self.mlp(hidden_states)
    post_ffn = self.post_feedforward_layernorm
    if (
        isinstance(post_ffn, modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm)
        and _is_centered_norm_fusable(post_ffn, hidden_states)
        and residual.dtype == hidden_states.dtype
        and residual.shape == hidden_states.shape
    ):
        width = post_ffn.weight.numel()
        hidden_states = centered_rms_norm_residual_add(
            residual.reshape(-1, width),
            hidden_states.reshape(-1, width),
            post_ffn.weight,
            float(post_ffn.eps),
        ).view(residual.shape)
    else:
        hidden_states = post_ffn(hidden_states)
        hidden_states = residual + hidden_states
    return hidden_states


def warm_muse_glimmer(model: nn.Module) -> None:
    """Compile reachable Muse Glimmer Triton kernels on one synthetic row. Rank-local, no collective."""
    if not uses_muse_glimmer_kernels() or not torch.cuda.is_available():
        return
    by_device: dict[tuple[torch.device, torch.dtype], tuple[set, set, set, set, list[bool]]] = {}

    def _bucket(device: torch.device, dtype: torch.dtype):
        return by_device.setdefault((device, dtype), (set(), set(), set(), set(), [False, False]))

    for module in model.modules():
        if isinstance(module, modeling_muse_glimmer.MuseGlimmerTextDecoderLayer):
            post_w = getattr(module.post_attention_layernorm, "weight", None)
            pre_w = getattr(module.pre_feedforward_layernorm, "weight", None)
            if (
                post_w is not None
                and pre_w is not None
                and post_w.is_cuda
                and post_w.dtype in _SUPPORTED_DTYPES
                and post_w.dtype == pre_w.dtype
                and _is_plain_tensor(post_w)
                and _is_plain_tensor(pre_w)
            ):
                bkt = _bucket(post_w.device, post_w.dtype)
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
            if ffn_w is not None and ffn_w.is_cuda and ffn_w.dtype in _SUPPORTED_DTYPES and _is_plain_tensor(ffn_w):
                bkt = _bucket(ffn_w.device, ffn_w.dtype)
                bkt[1].add((ffn_w.numel(), float(module.post_feedforward_layernorm.eps)))
                bkt[4][0] |= ffn_w.requires_grad
                bkt[4][1] |= not ffn_w.requires_grad
            in_w = getattr(module.input_layernorm, "weight", None)
            if in_w is not None and in_w.is_cuda and in_w.dtype in _SUPPORTED_DTYPES and _is_plain_tensor(in_w):
                bkt = _bucket(in_w.device, in_w.dtype)
                bkt[2].add((in_w.numel(), float(module.input_layernorm.eps)))
                bkt[4][0] |= in_w.requires_grad
                bkt[4][1] |= not in_w.requires_grad
        elif isinstance(module, modeling_muse_glimmer.MuseGlimmerTextAttention):
            q_base = getattr(module.q_proj, "base_layer", module.q_proj)
            k_base = getattr(module.k_proj, "base_layer", module.k_proj)
            q_w = getattr(q_base, "weight", None)
            k_w = getattr(k_base, "weight", None)
            if q_w is not None and k_w is not None and q_w.is_cuda and q_w.dtype in _SUPPORTED_DTYPES:
                mesh = getattr(q_w, "device_mesh", None)
                mesh_dims = getattr(mesh, "mesh_dim_names", None) or ()
                tp_size = mesh["tp"].size() if "tp" in mesh_dims else 1
                n_q = q_w.shape[0] // (module.head_dim * tp_size)
                n_k = k_w.shape[0] // (module.head_dim * tp_size)
                if n_q > 0 and n_k > 0:
                    _bucket(q_w.device, q_w.dtype)[3].add((n_q, n_k, module.head_dim, float(module.qk_norm.eps)))

    units = []
    for (device, dtype), (sandwich, post_res, centered, attn_heads, flags) in sorted(by_device.items(), key=str):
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
            )
        )
        for hidden, eps in sorted(centered):
            if hidden <= MAX_SINGLE_PASS_NORM:

                def _warm_centered(h=hidden, e=eps, dev=device, dt=dtype, wt=warm_train, wf=warm_frozen):
                    x = torch.zeros(1, h, device=dev, dtype=dt, requires_grad=True)
                    w = torch.zeros(h, device=dev, dtype=dt, requires_grad=True)
                    if wt:
                        out = centered_rms_norm(x, w, e)
                        torch.autograd.grad(out, (x, w), torch.ones_like(out))
                    if wf:
                        out_f = centered_rms_norm(x, w.detach(), e)
                        torch.autograd.grad(out_f, (x,), torch.ones_like(out_f))
                    with torch.no_grad():
                        centered_rms_norm(x, w, e)

                units.append(_warm_centered)
        for n_q, n_k, hd, eps in sorted(attn_heads):

            def _warm_rope(nq=n_q, nk=n_k, d=hd, e=eps, dev=device, dt=dtype):
                cos = torch.ones(1, 1, d, device=dev, dtype=dt)
                sin = torch.zeros(1, 1, d, device=dev, dtype=dt)
                for batch in (1, 2):
                    q = torch.zeros(batch, 1, nq, d, device=dev, dtype=dt, requires_grad=True)
                    k = torch.zeros(batch, 1, nk, d, device=dev, dtype=dt, requires_grad=True)
                    qo, ko = qk_rms_norm_rope_bthd(q, k, cos, sin, e, 1.0, orthogonal_rope=True)
                    torch.autograd.grad((qo, ko), (q, k), (torch.ones_like(qo), torch.ones_like(ko)))
                    with torch.no_grad():
                        qk_rms_norm_rope_bthd(q, k, cos, sin, e, 1.0, orthogonal_rope=True)

            def _warm_nope(nq=n_q, nk=n_k, d=hd, e=eps, dev=device, dt=dtype):
                q = torch.zeros(1, 1, nq, d, device=dev, dtype=dt, requires_grad=True)
                k = torch.zeros(1, 1, nk, d, device=dev, dtype=dt, requires_grad=True)
                qn, kn = qk_rms_norm_rope_bthd(q, k, None, None, e, 1.0)
                torch.autograd.grad((qn, kn), (q, k), (torch.ones_like(qn), torch.ones_like(kn)))
                with torch.no_grad():
                    qk_rms_norm_rope_bthd(q, k, None, None, e, 1.0)

            units.extend((_warm_rope, _warm_nope))
        units.append(lambda dev=device, dt=dtype: warm_inkling2_glu_kernels(dev, dt))
    for unit in _rotated_for_local_rank(units):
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

    register_kernel_warmup(warm_muse_glimmer)
