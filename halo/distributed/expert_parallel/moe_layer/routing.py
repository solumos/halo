"""Routing for EP MoE layers: router probe and input dtype, biased top-k, gate weights, routing-replay override."""

from __future__ import annotations

import logging
from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd.function import once_differentiable
from torch.distributed.fsdp import FSDPModule

from halo.models.adaptive_checkpointing import is_adaptive_probe_active
from halo.models.gradient_checkpointing import active_recompute_scope
from halo.models.moe.config_fields import ROUTER_TOPK_FIELDS
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# Transient FP32 chunk budget (64 MiB): caps transient cast memory while keeping chunk counts low on 32k-49k batches.
_FP32_ROUTER_CHUNK_BYTES = 64 << 20
# Minimum saved FP32 router input bytes (T * H * 4) on CUDA before bypassing F.linear with chunked
# _Fp32LinearOverLowpInput; checkpointed layers only keep x_f32 live for 1 layer during Pass-2 backward.
_FP32_ROUTER_MIN_CUDA_BYTES = 32 << 20
_FP32_ROUTER_CKPT_MIN_CUDA_BYTES = 128 << 20
_FP32_ROUTER_MIN_CHUNK_ROWS = 256
_LOWP_DTYPES = (torch.bfloat16, torch.float16)
_NN_MODULE = nn.modules.module


def _router_chunk_rows(hidden: int) -> int:
    if hidden <= 0:
        return _FP32_ROUTER_MIN_CHUNK_ROWS
    raw = _FP32_ROUTER_CHUNK_BYTES // (hidden * 4)
    return max(_FP32_ROUTER_MIN_CHUNK_ROWS, (raw // 128) * 128)


def _is_plain_tensor(t: torch.Tensor) -> bool:
    return type(t) in (torch.Tensor, nn.Parameter) and not hasattr(t, "_local_tensor")


def _module_has_no_hooks(module: nn.Module) -> bool:
    return not (
        module._forward_hooks
        or module._forward_pre_hooks
        or module._backward_hooks
        or module._backward_pre_hooks
        or _NN_MODULE._global_forward_hooks
        or _NN_MODULE._global_forward_pre_hooks
        or _NN_MODULE._global_backward_hooks
        or _NN_MODULE._global_backward_pre_hooks
    )


def _fp32_linear_fwd(x_2d: torch.Tensor, w_fp32: torch.Tensor, b_fp32: torch.Tensor | None) -> torch.Tensor:
    n_rows, hidden = x_2d.shape
    if n_rows == 0:
        return x_2d.new_empty((0, w_fp32.shape[0]), dtype=torch.float32)
    chunk_rows = _router_chunk_rows(hidden)
    if n_rows <= chunk_rows:
        return F.linear(x_2d.float(), w_fp32, b_fp32)
    out = x_2d.new_empty((n_rows, w_fp32.shape[0]), dtype=torch.float32)
    for r0 in range(0, n_rows, chunk_rows):
        r1 = min(r0 + chunk_rows, n_rows)
        x_chunk = x_2d[r0:r1].float()
        if b_fp32 is None:
            torch.mm(x_chunk, w_fp32.t(), out=out[r0:r1])
        else:
            torch.addmm(b_fp32, x_chunk, w_fp32.t(), out=out[r0:r1])
    return out


class _Fp32LinearOverLowpInput(torch.autograd.Function):
    """Exact FP32 linear over bf16/fp16 ``x`` saving lowp ``x`` (already pinned upstream) and original ``weight``
    instead of an FP32 ``[T, H]`` copy."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
        ctx.set_materialize_grads(False)
        x_shape = x.shape
        x_2d = x.reshape(-1, x_shape[-1])
        ctx.x_shape = x_shape
        ctx.n_rows, ctx.hidden = x_2d.shape
        ctx.x_dtype = x.dtype
        ctx.x_device = x.device
        ctx.w_shape = weight.shape
        ctx.w_dtype = weight.dtype
        ctx.w_device = weight.device
        ctx.has_bias = bias is not None
        ctx.bias_dtype = bias.dtype if bias is not None else torch.float32
        ctx.save_for_backward(x_2d if weight.requires_grad else None, weight if x.requires_grad else None)
        with torch.amp.autocast(x.device.type, enabled=False):
            w_fp32 = weight if weight.dtype == torch.float32 else weight.float()
            b_fp32 = None if bias is None else (bias if bias.dtype == torch.float32 else bias.float())
            out_2d = _fp32_linear_fwd(x_2d, w_fp32, b_fp32)
        return out_2d.view(*x_shape[:-1], weight.shape[0])

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor | None):
        need_x, need_w = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        need_b = ctx.has_bias and ctx.needs_input_grad[2]
        if grad_out is None or not (need_x or need_w or need_b):
            return None, None, None
        x_2d, weight = ctx.saved_tensors
        n_rows, hidden = ctx.n_rows, ctx.hidden
        out_features = ctx.w_shape[0]
        if n_rows == 0:
            return (
                torch.empty(ctx.x_shape, dtype=ctx.x_dtype, device=ctx.x_device) if need_x else None,
                torch.zeros(ctx.w_shape, dtype=ctx.w_dtype, device=ctx.w_device) if need_w else None,
                torch.zeros((out_features,), dtype=ctx.bias_dtype, device=ctx.w_device) if need_b else None,
            )
        with torch.amp.autocast(ctx.w_device.type, enabled=False):
            dy_2d = grad_out.reshape(-1, out_features)
            if dy_2d.dtype != torch.float32:
                dy_2d = dy_2d.float()
            elif 0 in dy_2d.stride():
                dy_2d = dy_2d.contiguous()

            db: torch.Tensor | None = None
            if need_b:
                db_fp32 = dy_2d.sum(dim=0)
                db = db_fp32 if ctx.bias_dtype == torch.float32 else db_fp32.to(ctx.bias_dtype)

            w_fp32 = None
            if need_x:
                assert weight is not None
                w_fp32 = weight if weight.dtype == torch.float32 else weight.float()
            chunk_rows = _router_chunk_rows(hidden)
            dx: torch.Tensor | None = None
            dw: torch.Tensor | None = None
            if n_rows <= chunk_rows:
                if need_x:
                    assert w_fp32 is not None
                    dx = torch.mm(dy_2d, w_fp32).to(ctx.x_dtype).view(ctx.x_shape)
                if need_w:
                    assert x_2d is not None
                    dw_fp32 = torch.mm(dy_2d.t(), x_2d.float())
                    dw = dw_fp32 if ctx.w_dtype == torch.float32 else dw_fp32.to(ctx.w_dtype)
            else:
                dx_2d = torch.empty((n_rows, hidden), dtype=ctx.x_dtype, device=ctx.x_device) if need_x else None
                dw_fp32 = (
                    torch.zeros((out_features, hidden), dtype=torch.float32, device=ctx.w_device) if need_w else None
                )
                for r0 in range(0, n_rows, chunk_rows):
                    r1 = min(r0 + chunk_rows, n_rows)
                    dy_sl = dy_2d[r0:r1]
                    if need_x:
                        assert dx_2d is not None and w_fp32 is not None
                        dx_2d[r0:r1].copy_(torch.mm(dy_sl, w_fp32).to(ctx.x_dtype))
                    if need_w:
                        assert dw_fp32 is not None and x_2d is not None
                        dw_fp32.addmm_(dy_sl.t(), x_2d[r0:r1].float())
                if need_x:
                    assert dx_2d is not None
                    dx = dx_2d.view(ctx.x_shape)
                if need_w:
                    assert dw_fp32 is not None
                    dw = dw_fp32 if ctx.w_dtype == torch.float32 else dw_fp32.to(ctx.w_dtype)
        return dx, dw, db


def fp32_router_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    force_fp32: bool = False,
) -> torch.Tensor:
    """Router linear projection with autocast off; drops saving FP32 ``[T, H]`` when ``x`` is bf16/fp16 and the
    matmul runs in FP32 (``weight.dtype == fp32`` or ``force_fp32=True``)."""
    run_fp32 = force_fp32 or weight.dtype == torch.float32
    if not run_fp32:
        with torch.amp.autocast(x.device.type, enabled=False):
            b = None if bias is None else (bias if bias.dtype == x.dtype else bias.to(x.dtype))
            return F.linear(x, weight, b)
    min_cuda_bytes = (
        _FP32_ROUTER_CKPT_MIN_CUDA_BYTES
        if (active_recompute_scope() is not None and not is_adaptive_probe_active())
        else _FP32_ROUTER_MIN_CUDA_BYTES
    )
    if (
        x.dtype not in _LOWP_DTYPES
        or (x.is_cuda and x.numel() * 4 < min_cuda_bytes)
        or not _is_plain_tensor(x)
        or not _is_plain_tensor(weight)
        or (bias is not None and not _is_plain_tensor(bias))
        or torch.compiler.is_compiling()
    ):
        with torch.amp.autocast(x.device.type, enabled=False):
            x_f = x if x.dtype == torch.float32 else x.float()
            w_f = weight if weight.dtype == torch.float32 else weight.float()
            b_f = None if bias is None else (bias if bias.dtype == torch.float32 else bias.float())
            return F.linear(x_f, w_f, b_f)
    if not torch.is_grad_enabled() or not (
        x.requires_grad or weight.requires_grad or (bias is not None and bias.requires_grad)
    ):
        with torch.amp.autocast(x.device.type, enabled=False):
            x_2d = x.reshape(-1, x.shape[-1])
            w_f = weight if weight.dtype == torch.float32 else weight.float()
            b_f = None if bias is None else (bias if bias.dtype == torch.float32 else bias.float())
            return _fp32_linear_fwd(x_2d, w_f, b_f).view(*x.shape[:-1], weight.shape[0])
    return _Fp32LinearOverLowpInput.apply(x, weight, bias)


class EPRoutingMixin:
    """Routing, mixed into :class:`EPMoELayerBase`, whose construction builds the state annotated here."""

    fp32_router: bool
    top_k: int
    gate: nn.Module
    _ROUTER_ATTR: str | None
    _native_balancing_attr: str | None
    _forced_topk_indices: torch.Tensor | None
    _forced_cursor: int
    _forced_consumed_total: int
    _replay_flip_counts: torch.Tensor | None
    # The family router's gate weights at given top-k indices, which routing replay re-derives live.
    _gate_weights_at: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]

    # The floor the family's router adds to a top-k weight sum before renormalizing by it: DeepSeek-V3's own
    # 1e-20, 0.0 where the router adds none.
    _TOPK_WEIGHT_NORM_EPS: float = 1e-20

    @classmethod
    def _declared_router(cls, layer: nn.Module) -> nn.Module | None:
        """The block's router under the declared :attr:`_ROUTER_ATTR`, None for an external router; never a
        name probe, which would pick whichever of two present names it tried first."""
        if cls._ROUTER_ATTR is None:
            return None
        router = getattr(layer, cls._ROUTER_ATTR, None)
        if router is None:
            raise AttributeError(
                f"{cls.__name__} declares _ROUTER_ATTR='{cls._ROUTER_ATTR}', but "
                f"{type(layer).__name__} has no such attribute — the family renamed its router "
                f"upstream. Update _ROUTER_ATTR."
            )
        return router

    @classmethod
    def _find_top_k(cls, layer: nn.Module) -> int:
        """Top-k off the block, then its declared router, in :data:`ROUTER_TOPK_FIELDS` order, which puts
        bare ``top_k`` (also the sampling parameter) last."""
        router = None if cls._ROUTER_ATTR is None else getattr(layer, cls._ROUTER_ATTR, None)
        for source in (layer, router):
            for attr in ROUTER_TOPK_FIELDS:
                if source is not None and hasattr(source, attr):
                    return getattr(source, attr)
        raise AttributeError(
            f"Cannot determine top_k from {type(layer).__name__}: none of {ROUTER_TOPK_FIELDS} is on it or its router "
            f"{cls._ROUTER_ATTR!r}. Add the family's spelling to ROUTER_TOPK_FIELDS."
        )

    def _live_router_module(self) -> nn.Module | None:
        """Resolved by name now, so a PEFT ``modules_to_save`` copy is the one returned; None if external."""
        return getattr(self, self._ROUTER_ATTR) if self._ROUTER_ATTR else None

    @property
    def _fp32_router_input(self) -> bool:
        """Whether the router input is upcast to match a live fp32 router weight. Read off the weight, since an FSDP2
        group unshards the router at its bf16 ``param_dtype``, but nothing wraps a one-rank job's model. A checkpoint
        recompute reaches the router before its own pre-forward unshard, so the read unshards first."""
        if not self.fp32_router:
            return False
        router = self._live_router_module()
        if isinstance(router, FSDPModule):
            router.unshard()
        weight = next(router.parameters(), None) if router is not None else None
        return weight is not None and weight.dtype == torch.float32

    def _router_input(self, hidden: torch.Tensor) -> torch.Tensor:
        return hidden.float() if self._fp32_router_input else hidden

    def _resolve_active_router_module(self, *, unshard: bool = True) -> nn.Module | None:
        """Resolve the active linear router submodule, unsharding FSDP2 and respecting PEFT ``disable_adapters``."""
        router = self._live_router_module()
        if router is None:
            return None
        if unshard and isinstance(router, FSDPModule):
            router.unshard()
        active = router
        if hasattr(router, "modules_to_save") and hasattr(router, "active_adapter"):
            if getattr(router, "disable_adapters", False):
                active = router.original_module
            else:
                adapter = router.active_adapter
                if isinstance(adapter, (list, tuple)):
                    if len(adapter) != 1:
                        return None
                    adapter = adapter[0]
                active = (
                    router.modules_to_save[adapter]  # noqa: SIM401 — ModuleDict has no .get()
                    if adapter in router.modules_to_save
                    else router.original_module
                )
            if unshard and isinstance(active, FSDPModule):
                active.unshard()
        return active

    def _unsharded_router_weight(self) -> torch.Tensor:
        """Unshard an FSDP2-wrapped router (if any) and return the active router's live weight parameter."""
        active = self._resolve_active_router_module(unshard=True)
        if active is not None and hasattr(active, "weight"):
            return active.weight
        router = self._live_router_module()
        assert router is not None
        return router.weight

    def _can_bypass_linear_router(self) -> bool:
        """True when the router is a hook-free plain linear module whose raw logits equal ``F.linear(x, weight)``."""
        router = self._live_router_module()
        if router is None or isinstance(router, FSDPModule) or not _module_has_no_hooks(router):
            return False
        active = self._resolve_active_router_module(unshard=False)
        if active is None or isinstance(active, FSDPModule) or not _module_has_no_hooks(active):
            return False
        if (
            "forward" in active.__dict__
            or getattr(active, "bias", None) is not None
            or getattr(active, "jitter_noise", 0.0) != 0
            or getattr(active, "output_multiplier", 1.0) != 1.0
            or hasattr(active, "base_layer")
            or hasattr(active, "lora_A")
            or any(active.children())
        ):
            return False
        weight = getattr(active, "weight", None)
        return weight is not None and _is_plain_tensor(weight) and weight.ndim == 2

    def _linear_router_logits(self, flat: torch.Tensor) -> torch.Tensor:
        """The router's logits as a bare projection, autocast off so the matmul runs at the input dtype, for a router
        whose own forward also selects."""
        weight = self._unsharded_router_weight()
        if self.fp32_router and weight.dtype == torch.float32:
            return fp32_router_linear(flat, weight)
        with torch.amp.autocast("cuda", enabled=False):
            return F.linear(flat, weight)

    def _upcast_router_to_fp32(self) -> None:
        if not self.fp32_router:
            return
        if self._ROUTER_ATTR is None:
            logger.warning(
                f"{type(self).__name__}: fp32_router has NO effect — this family's router is a "
                f"sibling module outside the EP layer (FSDP-managed). Its dtype cannot be raised "
                f"under EP: fp32_non_ep_params would upcast it, and DeepEP's combine is bf16-only. "
                f"The router stays bf16."
            )
            return
        setattr(self, self._ROUTER_ATTR, getattr(self, self._ROUTER_ATTR).float())
        if is_global_main_process():
            logger.info(f"{type(self).__name__}: FP32 router (compute stays BF16)")

    def _biased_route(self, router_logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``(indices, weights)``: :meth:`_biased_topk`, gated by the family router's own :meth:`_gate_weights_at`."""
        indices = self._biased_topk(router_logits)
        return indices, self._gate_weights_at(router_logits, indices)

    def _softmax_gate_weights_at(
        self, router_logits: torch.Tensor, indices: torch.Tensor, *, normalize: bool
    ) -> torch.Tensor:
        """Softmax-over-all-experts gate weights at ``indices``, renormalized when ``normalize`` (each family
        passes its router's own rule, so a rename raises instead of flipping the renorm)."""
        probs = F.softmax(router_logits, dtype=torch.float, dim=-1)
        weights = probs.gather(-1, indices)
        if normalize:
            weights = self._renormalize_topk_weights(weights)
        return weights.to(router_logits.dtype)

    def _renormalize_topk_weights(self, weights: torch.Tensor) -> torch.Tensor:
        return weights / (weights.sum(dim=-1, keepdim=True) + self._TOPK_WEIGHT_NORM_EPS)

    def _replay_router_choice(
        self, router_logits: torch.Tensor, indices: torch.Tensor, weights: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The router's own ``(indices, weights)``, or with routing replay armed the forced picks gated by
        :meth:`_gate_weights_at` on the live logits, which keeps the router's gradient live."""
        if self._forced_topk_indices is None:
            return indices, weights
        indices = self._apply_routing_replay(indices.long())
        return indices, self._gate_weights_at(router_logits, indices)

    def _select_topk_on_scores(self, scores: torch.Tensor) -> torch.Tensor:
        """Top-k indices on :meth:`_selection_scores`, the biased copy of ``scores``; the replay is the caller's."""
        return torch.topk(self._selection_scores(scores), self.top_k, dim=-1, sorted=False)[1]

    def _biased_topk(self, logits: torch.Tensor) -> torch.Tensor:
        """Top-k indices on the softmax probs plus the transient balancing bias: selection only, so a zero
        bias reproduces the unbalanced route."""
        bias = self._transient_balancing_bias(logits)
        if bias is None:
            # Native-adoption mode (GptOss ``router.bias``): the bias is inside the logits, so select on raw logits as
            # the served router does. A large logit gap underflows the losing softmax probs to exact 0.0, and top-k
            # then breaks the tie differently than the logit order.
            _, indices = torch.topk(logits.detach(), self.top_k, dim=-1)
        else:
            probs = F.softmax(logits.float(), dim=-1)
            _, indices = torch.topk(probs.detach() + bias, self.top_k, dim=-1)
        return self._apply_routing_replay(indices)

    def _resolve_selection_bias(self, reference: torch.Tensor) -> torch.Tensor | None:
        """Combined selection-only bias (native correction slot plus transient balancing bias), or ``None`` when neither
        applies. Enforces the native-slot presence contract so an upstream rename raises rather than routing unbiased."""
        target = self._native_balancing_target()
        if target is None and self._native_balancing_attr and not self._native_slot_absence_is_legal():
            raise AttributeError(
                f"{type(self).__name__} declares the balancing slot "
                f"'{self._native_balancing_attr}' as the bias its own selection applies, but this "
                f"instance carries no such tensor — the family renamed it upstream. Routing on would "
                f"silently drop the pretrained correction bias. Fix the declaration, or override "
                f"_native_slot_absence_is_legal() to answer True for the configuration that omits it."
            )
        native = getattr(*target) if target is not None else None
        transient = self._transient_balancing_bias(reference)
        if native is not None and transient is not None:
            return native.to(device=reference.device) + transient
        if native is not None:
            return native.to(device=reference.device)
        return transient

    def _selection_scores(self, scores: torch.Tensor) -> torch.Tensor:
        """``scores`` plus the declared native correction slot, then the transient balancing bias, as a
        served copy applies them; ``scores`` itself when neither applies. Gate weights stay unbiased."""
        bias = self._resolve_selection_bias(scores)
        return scores if bias is None else scores + bias

    def _apply_routing_replay(self, topk_indices: torch.Tensor) -> torch.Tensor:
        """``topk_indices`` with the armed routing-replay mask's rows swapped in (-1 keeps a token's natural
        pick), counting the flip rate outside the GC recompute. Callers gather gate weights afterwards."""
        forced_full = self._forced_topk_indices
        if forced_full is None:
            return topk_indices
        tokens = topk_indices.size(0)
        scope = active_recompute_scope()
        slot = scope.slot(self, "routing") if scope is not None else {}
        if scope is not None and scope.is_recompute:
            # The scope raises if this frame's original forward never made the matching call.
            forced = slot["forced"]
        else:
            if self._forced_cursor + tokens > forced_full.size(0):
                raise RuntimeError(
                    f"{type(self).__name__}: routing-replay mask exhausted — forward consuming tokens "
                    f"[{self._forced_cursor}, {self._forced_cursor + tokens}) of a {forced_full.size(0)}-token "
                    f"mask. The armed mask must tile the microbatch's chunked forwards exactly."
                )
            forced = forced_full[self._forced_cursor : self._forced_cursor + tokens]
            self._forced_cursor += tokens
            self._forced_consumed_total += tokens
            if self._forced_cursor == forced_full.size(0):
                self._forced_cursor = 0
            slot["forced"] = forced
        if forced.shape != topk_indices.shape:
            raise RuntimeError(
                f"{type(self).__name__}: routing-replay slice shape {tuple(forced.shape)} does not match "
                f"this forward's selection {tuple(topk_indices.shape)}."
            )
        valid = forced[:, :1] >= 0  # [T, 1]; a token is either fully forced or fully natural
        if scope is None or not scope.is_recompute:
            with torch.no_grad():
                flips = (forced.sort(dim=-1).values != topk_indices.sort(dim=-1).values).any(dim=-1)
                counts = torch.stack([(flips & valid.squeeze(1)).sum(), valid.sum()]).float()
                if self._replay_flip_counts is None:
                    self._replay_flip_counts = counts
                else:
                    self._replay_flip_counts += counts
        return torch.where(valid, forced, topk_indices)
