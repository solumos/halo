"""Terminal-op forward skips for scoped reentrant activation-checkpoint recompute, and memoized chaining-safe hook
checks shared across model families."""

from __future__ import annotations

import threading

import torch
from torch import nn
from torch.autograd.function import once_differentiable

_SAFE_HOOKS_CACHE_ATTR = "_halo_chaining_safe_hooks_cache"

# Per-thread target id of the terminal nn.Linear skipping its forward GEMM in reentrant checkpoint recompute.
_skip_terminal_tls = threading.local()


class SkipFwdLinear(torch.autograd.Function):
    """Terminal bias-free linear for reentrant checkpoint recompute: skips the discarded forward GEMM while computing
    exact ``dx = dy @ W`` and ``dW = dy.T @ x`` in backward."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(x, weight)
        return torch.empty((*x.shape[:-1], weight.shape[0]), dtype=x.dtype, device=x.device)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        x, weight = ctx.saved_tensors
        in_features = weight.shape[1]
        out_features = weight.shape[0]
        if x.numel() == 0:
            dx = torch.empty_like(x) if ctx.needs_input_grad[0] else None
            dw = torch.zeros_like(weight) if ctx.needs_input_grad[1] else None
            return dx, dw
        with torch.amp.autocast(weight.device.type, enabled=False):
            g2d = grad_output.reshape(-1, out_features)
            if g2d.dtype != weight.dtype:
                g2d = g2d.to(weight.dtype)
            dx = torch.mm(g2d, weight).view_as(x) if ctx.needs_input_grad[0] else None
            dw = torch.mm(g2d.t(), x.reshape(-1, in_features)) if ctx.needs_input_grad[1] else None
        return dx, dw


class SkipFwdAdd(torch.autograd.Function):
    """Terminal residual add for reentrant checkpoint recompute: skips the discarded elementwise add while routing
    ``grad_output`` directly to both inputs in backward."""

    @staticmethod
    def forward(ctx, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch.empty_like(a)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        return (
            grad_output if ctx.needs_input_grad[0] else None,
            grad_output if ctx.needs_input_grad[1] else None,
        )


def is_non_chaining_hook(hook) -> bool:
    """True when ``hook`` is not known safe for tuple-chaining and recompute-terminal skipping."""
    owner = getattr(hook, "__self__", None)
    mod = getattr(owner, "__module__", None) or getattr(hook, "__module__", "")
    # FSDP2 hooks use tree_map_only (tuple-safe), and transformers' output_capturing hook is a no-op when
    # output_hidden_states / output_attentions / output_router_logits are False (verified before chaining).
    return not (mod.startswith("torch.distributed.") or mod == "transformers.utils.output_capturing")


def has_only_chaining_safe_hooks(module: nn.Module) -> bool:
    """Memoized per-module check that no global hooks or non-FSDP/non-capturing module hooks are installed."""
    if nn.modules.module._global_forward_pre_hooks or nn.modules.module._global_forward_hooks:
        return False
    fwd = module._forward_hooks
    fpre = module._forward_pre_hooks
    bwd = module._backward_hooks
    bpre = module._backward_pre_hooks
    if not (fwd or fpre or bwd or bpre):
        return True
    key = (
        tuple((k, id(v)) for k, v in fwd.items()) if fwd else (),
        tuple((k, id(v)) for k, v in fpre.items()) if fpre else (),
        tuple((k, id(v)) for k, v in bwd.items()) if bwd else (),
        tuple((k, id(v)) for k, v in bpre.items()) if bpre else (),
    )
    cached = getattr(module, _SAFE_HOOKS_CACHE_ATTR, None)
    if cached is not None and cached[0] == key:
        return cached[1]
    safe = all(
        not is_non_chaining_hook(hook)
        for hook_map in (fwd, fpre, bwd, bpre)
        for hook in hook_map.values()
    )
    setattr(module, _SAFE_HOOKS_CACHE_ATTR, (key, safe))
    return safe


def is_recompute_skip_target(module: nn.Module) -> bool:
    """True when ``module`` is the active thread's targeted terminal linear for recompute forward skip."""
    return getattr(_skip_terminal_tls, "target_id", 0) == id(module)


def set_recompute_skip_target_id(target_id: int) -> int:
    """Set this thread's terminal recompute skip target id and return the previous id."""
    prev = getattr(_skip_terminal_tls, "target_id", 0)
    _skip_terminal_tls.target_id = target_id
    return prev


def linear_or_skip_recompute(proj: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Skip ``proj``'s discarded forward GEMM when targeted by an active reentrant recompute block."""
    if (
        getattr(_skip_terminal_tls, "target_id", 0) == id(proj)
        and type(proj) is nn.Linear
        and "forward" not in proj.__dict__
        and proj.bias is None
        and type(x) is torch.Tensor
        and x.dtype == proj.weight.dtype
        and type(proj.weight.data) is torch.Tensor
        and not (torch.is_autocast_enabled(x.device.type) and x.dtype != torch.get_autocast_dtype(x.device.type))
        and (x.requires_grad or proj.weight.requires_grad)
    ):
        return SkipFwdLinear.apply(x, proj.weight)
    return proj(x)


def add_or_skip_recompute(residual: torch.Tensor, delta: torch.Tensor, *, skip_terminal: bool) -> torch.Tensor:
    """Skip ``residual + delta`` when ``skip_terminal`` marks a discarded reentrant recompute output."""
    if (
        skip_terminal
        and type(residual) is torch.Tensor
        and type(delta) is torch.Tensor
        and residual.shape == delta.shape
        and residual.dtype == delta.dtype
        and residual.device == delta.device
        and (residual.requires_grad or delta.requires_grad)
    ):
        return SkipFwdAdd.apply(residual, delta)
    return residual + delta
