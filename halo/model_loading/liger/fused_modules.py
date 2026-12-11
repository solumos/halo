"""Role class factories and forwards a Liger family spec swaps in, applied to a modeling module or a built model."""

from __future__ import annotations

import functools
import importlib
import inspect
from collections.abc import Callable
from types import MethodType, ModuleType

import torch
import torch.nn as nn
import torch.nn.functional as F
from fla.modules import FusedRMSNormGated
from liger_kernel.transformers import LigerRMSNorm
from liger_kernel.transformers import rms_norm as liger_rms_norm_mod
from liger_kernel.transformers.rope import liger_rotary_pos_emb

from halo.env import uses_direct_flash_replay
from halo.kernels.fused_glu import resolve_fused_glu_mul
from halo.kernels.glu_down import (
    fused_glu_down_proj,
    fused_packed_glu_down_proj,
    supports_fused_glu_down_proj,
)
from halo.kernels.rms_norm import (
    fused_rms_norm,
    is_narrow_rms_norm,
    supports_fused_rms_norm,
    uses_fused_rms_norm,
    uses_triton_llama_rms_norm,
)
from halo.model_loading.liger.cross_entropy import build_lce_forward, build_wrapper_lce_forward
from halo.model_loading.liger.family_specs import WRAPPER_CAUSAL_LM_HEADS, LigerFamilySpec
from halo.models.adaptive_checkpointing import is_adaptive_probe_active
from halo.models.attention.backend_setup import reserve_recompute_replay_bytes
from halo.models.gradient_checkpointing import active_recompute_scope, patch_layer_forward
from halo.models.recompute_terminal import (
    FusedDualLinear,
    FusedPackedDualLinear,
    ReplayDualLinear,
    ReplayPackedDualLinear,
    can_alias_cat_dim0,
    get_glu_replay_reserve_fn,
    is_plain_replay_linear,
    is_recompute_skip_target,
    linear_or_skip_recompute,
    run_with_shared_overlap,
    try_alias_cat_dim0_no_grad,
)

# Marks a class a role swap produced, so a second application (TRL re-applies after the load) is a no-op
# instead of stacking subclasses.
_PATCHED_MARKER = "_halo_liger_patched_role"
_WRAPPER_LCE_MARKER = "_halo_wrapper_lce_head"
_WRAPPER_HEAD_CLASS_NAMES = frozenset(class_name for _, class_name in WRAPPER_CAUSAL_LM_HEADS.values())
_MIN_PACKED_GU_REPLAY_TOKENS = 2048
# Minimum intermediate activation bytes before dropping GLU act via fused_glu_down_proj on uncheckpointed layers.
_FUSED_GLU_DOWN_MIN_ACT_BYTES = 32 << 20

# The resolved fused activation-and-multiply, latched per module at construction.
_GLU_MUL_ATTR = "_halo_glu_mul"

# Liger's two spellings of the gated-MLP flag; a non-delegating spec offers the first, a delegating one
# whichever upstream declares. The kernel follows the module's own activation, not the spelling.
GLU_FLAGS = ("swiglu", "geglu")

# The gates `fla`'s fused gated norm implements. Its kernel dispatches on the string with no else
# branch, so a value it does not know applies no gate at all.
_FLA_GATE_ACTIVATIONS = frozenset({"swish", "silu", "sigmoid"})


def _named_class(module: ModuleType, name: str, spec: LigerFamilySpec) -> type:
    """The class ``name`` in ``module``, raising with the family named if it is absent."""
    cls = getattr(module, name, None)
    if not isinstance(cls, type):
        raise AttributeError(
            f"Liger applier for {spec.model_types[0]}: {module.__name__} defines no class {name!r}. "
            f"The family's modeling module changed; update its LigerFamilySpec."
        )
    # Upstream's applier has already run: a class it replaced is a role both claim, and subclassing the replacement
    # would stack the swaps. `_rebrand` keeps the toolkit's swaps on the family's own module.
    if spec.delegates_to_upstream and cls.__module__ != module.__name__:
        raise ValueError(
            f"Liger applier for {spec.model_types[0]}: {module.__name__}.{name} is now "
            f"{cls.__module__}.{cls.__qualname__} — upstream claims the class this spec also names. "
            f"Drop that role; two swaps on one class stack silently."
        )
    return cls


def _rebrand(patched: type, original: type, role: str) -> type:
    """Give the subclass the original's identity, since the EP, PP and module-tree lookups key on
    ``type(module).__name__``."""
    patched.__name__ = original.__name__
    patched.__qualname__ = original.__qualname__
    patched.__module__ = original.__module__
    setattr(patched, _PATCHED_MARKER, role)
    return patched


def _norm_epsilon(module: nn.Module) -> float:
    """The epsilon of an RMSNorm or gated-norm module, whichever spelling its family uses."""
    eps = getattr(module, "variance_epsilon", None)
    if eps is None:
        eps = getattr(module, "eps", None)
    if eps is None:
        raise AttributeError(
            f"{type(module).__name__} exposes neither `variance_epsilon` nor `eps`; a fused norm "
            f"cannot be given an epsilon. Drop it from the family's LigerFamilySpec."
        )
    return eps


# Captured before any patch so the fallback below cannot recurse.
_UPSTREAM_LIGER_RMS_NORM_FN = liger_rms_norm_mod.LigerRMSNormFunction


class _FusedLigerRMSNormDispatch:
    """Drop-in ``LigerRMSNormFunction`` routing plain CUDA calls (``offset=0``/``1`` llama/gemma) through our faster
    1-D/2-D single-pass Triton RMSNorm or ``F.rms_norm``, leaving ``LigerRMSNorm.forward`` intact."""

    @staticmethod
    def apply(
        hidden_states: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        offset: float = 0.0,
        casting_mode: str = "llama",
        in_place: bool = True,
        row_mode=None,
    ) -> torch.Tensor:
        if (
            row_mode is None
            and casting_mode in ("llama", "gemma")
            and offset in (0.0, 1.0)
            and supports_fused_rms_norm(hidden_states, weight)
        ):
            if (
                casting_mode == "gemma"
                and offset == 0.0
                and weight.dtype == hidden_states.dtype
                and not is_narrow_rms_norm(hidden_states)
                and not uses_fused_rms_norm(hidden_states, weight, casting_mode="gemma")
            ):
                return torch.nn.functional.rms_norm(hidden_states, (hidden_states.shape[-1],), weight, eps)
            return fused_rms_norm(hidden_states, weight, eps, casting_mode=casting_mode, offset=offset)
        return _UPSTREAM_LIGER_RMS_NORM_FN.apply(hidden_states, weight, eps, offset, casting_mode, in_place, row_mode)


def patch_liger_rms_norm() -> None:
    """Route ``LigerRMSNorm.forward`` through :class:`_FusedLigerRMSNormDispatch` while keeping
    ``LigerRMSNorm.forward`` identity intact. Idempotent."""
    liger_rms_norm_mod.LigerRMSNormFunction = _FusedLigerRMSNormDispatch


def native_rms_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    """``x * rsqrt(mean(x²) + eps) * w`` through torch's fused kernel (same-dtype wide gemma / weightless) or our
    single-pass Triton kernel (llama mode, mixed-dtype gemma, and narrow multi-row gemma QK-norms)."""
    weight = self.weight if getattr(self, "with_scale", True) else None
    shape, eps = (hidden_states.shape[-1],), _norm_epsilon(self)
    if self.native_rms_casting_mode == "llama":
        if (
            weight is not None
            and uses_triton_llama_rms_norm()
            and supports_fused_rms_norm(hidden_states, weight)
            and uses_fused_rms_norm(hidden_states, weight, casting_mode="llama")
        ):
            return fused_rms_norm(hidden_states, weight, eps, casting_mode="llama")
        normed = torch.nn.functional.rms_norm(hidden_states, shape, None, eps)
        return normed if weight is None else weight * normed
    if weight is not None and (
        weight.dtype != hidden_states.dtype
        or is_narrow_rms_norm(hidden_states)
        or uses_fused_rms_norm(hidden_states, weight, casting_mode="gemma")
    ):
        if supports_fused_rms_norm(hidden_states, weight):
            return fused_rms_norm(hidden_states, weight, eps, casting_mode="gemma")
        if weight.dtype != hidden_states.dtype:
            return torch.nn.functional.rms_norm(hidden_states.float(), shape, weight.float(), eps).type_as(
                hidden_states
            )
    return torch.nn.functional.rms_norm(hidden_states, shape, weight, eps)


def _native_rms_norm_class(original: type, *, casting_mode: str) -> type:
    class _NativeRMSNorm(original):
        native_rms_casting_mode = casting_mode
        forward = native_rms_norm_forward

    return _rebrand(_NativeRMSNorm, original, "rms_norm")


def _configure_liger_rms_norm(module: nn.Module, *, offset: float, casting_mode: str) -> None:
    """Set the attributes ``LigerRMSNorm.forward`` reads. ``in_place`` (the llama mode reuses the incoming gradient
    buffer) is correct only while no norm output adds straight into a residual, as ``AddBackward`` hands both inputs
    one gradient object; every family here is pre-norm."""
    module.variance_epsilon = _norm_epsilon(module)
    module.offset = offset
    module.casting_mode = casting_mode
    module.in_place = casting_mode != "gemma"
    module.row_mode = None


def _liger_rms_norm_class(original: type, *, offset: float, casting_mode: str) -> type:
    class _LigerRMSNorm(original):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            _configure_liger_rms_norm(self, offset=offset, casting_mode=casting_mode)

        forward = LigerRMSNorm.forward

    return _rebrand(_LigerRMSNorm, original, "rms_norm")


def _rms_norm_class(original: type, spec: LigerFamilySpec) -> type:
    if spec.rms_norm_kernel == "native":
        return _native_rms_norm_class(original, casting_mode=spec.rms_norm_casting_mode)
    return _liger_rms_norm_class(original, offset=spec.rms_norm_offset, casting_mode=spec.rms_norm_casting_mode)


def _bridge_gated_norm(module: nn.Module) -> None:
    """Give a gated-norm module the ``eps`` and ``bias`` spellings ``fla``'s forward reads, or raise."""
    name = type(module).__name__
    eps = _norm_epsilon(module)
    activation = getattr(module, "activation", None)
    if activation not in _FLA_GATE_ACTIVATIONS:
        raise ValueError(
            f"{name} gates with {activation!r}, which fla's kernel does not implement — it would apply "
            f"no gate at all. Drop it from the family's gated_rms_norm spec."
        )
    # fla applies a bias when present; these norms have none, and gaining one would change the function.
    if getattr(module, "bias", None) is not None:
        raise ValueError(f"{name} carries a bias the eager gated norm never applies")
    module.eps = eps
    module.bias = None


def fused_gated_rms_norm_forward(self, hidden_states: torch.Tensor, gate: torch.Tensor | None = None) -> torch.Tensor:
    """``fla``'s fused gated RMSNorm under the family's parameter names, for a keyword caller."""
    return FusedRMSNormGated.forward(self, hidden_states, gate)


def _fused_gated_rms_norm_class(original: type) -> type:
    """``original`` with ``fla``'s fused gated forward, which keeps the weight multiply in fp32 where the eager modules
    round first: a deliberate deviation from the bit-for-bit rule, on the more accurate side."""

    class _FusedGatedRMSNorm(original):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            _bridge_gated_norm(self)

        forward = fused_gated_rms_norm_forward

    return _rebrand(_FusedGatedRMSNorm, original, "gated_rms_norm")


def _glu_flag_on(flags: dict) -> bool:
    return any(flags.get(name) for name in GLU_FLAGS)


def _can_fuse_gate_up_weights(module: nn.Module, x: torch.Tensor) -> bool:
    if not x.is_cuda or x.shape[-1] == 0:
        return False
    gate = getattr(module, "gate_proj", None)
    up = getattr(module, "up_proj", None)
    return (
        type(gate) is nn.Linear
        and type(up) is nn.Linear
        and "forward" not in vars(gate)
        and "forward" not in vars(up)
        and gate.bias is None
        and up.bias is None
        and not (
            nn.modules.module._global_forward_hooks
            or nn.modules.module._global_forward_pre_hooks
            or nn.modules.module._global_backward_hooks
            or nn.modules.module._global_backward_pre_hooks
            or gate._forward_hooks
            or gate._forward_pre_hooks
            or gate._backward_hooks
            or gate._backward_pre_hooks
            or up._forward_hooks
            or up._forward_pre_hooks
            or up._backward_hooks
            or up._backward_pre_hooks
        )
        and gate.weight.shape == up.weight.shape
        and gate.weight.dtype == up.weight.dtype
        and type(gate.weight.data) is torch.Tensor
        and type(up.weight.data) is torch.Tensor
    )


def _can_fuse_glu_down_proj(module: nn.Module, x: torch.Tensor, glu, *, scope=None) -> bool:
    if (
        not x.is_cuda
        or x.dtype not in (torch.bfloat16, torch.float16)
        or not torch.is_grad_enabled()
        or torch.is_anomaly_enabled()
        or torch.compiler.is_compiling()
        or not supports_fused_glu_down_proj(glu)
        or not is_plain_replay_linear(module.down_proj, x)
    ):
        return False
    if is_recompute_skip_target(module.down_proj):
        return True
    if scope is not None and not is_adaptive_probe_active():
        return False
    n_tokens = x.numel() // x.shape[-1] if x.ndim >= 2 and x.shape[-1] > 0 else 0
    act_bytes = n_tokens * module.down_proj.weight.shape[1] * x.element_size()
    return act_bytes >= _FUSED_GLU_DOWN_MIN_ACT_BYTES or is_adaptive_probe_active()


def _fused_glu_dispatch(self, x: torch.Tensor, glu) -> torch.Tensor:
    scope = active_recompute_scope()
    plain_gu: bool | None = None
    can_replay_gu = (
        scope is not None
        and scope.is_reentrant
        and scope.grad_enabled
        and uses_direct_flash_replay()
        and not torch.compiler.is_compiling()
        and not torch.is_inference_mode_enabled()
    )
    if can_replay_gu:
        plain_gu = is_plain_replay_linear(self.gate_proj, x) and is_plain_replay_linear(self.up_proj, x)
        can_replay_gu = plain_gu
    gu_slot = scope.slot(self, "glu_gate_up_replay") if (can_replay_gu and scope is not None) else None
    if (
        not torch.is_grad_enabled()
        and not torch.are_deterministic_algorithms_enabled()
        and hasattr(glu, "packed")
        and _can_fuse_gate_up_weights(self, x)
    ):
        w1, w2 = self.gate_proj.weight, self.up_proj.weight
        w_gate_up = try_alias_cat_dim0_no_grad(w1, w2)
        gu_packed: torch.Tensor | None = None
        if w_gate_up is not None:
            gu_packed = F.linear(x, w_gate_up)
        elif (
            gu_slot is not None
            and x.is_cuda
            and x.numel() > 0
            and (x.numel() // x.shape[-1]) >= _MIN_PACKED_GU_REPLAY_TOKENS
            and w1.dtype == x.dtype
            and (w1.shape[0] % 8) == 0
        ):
            if x.nbytes > 2 * (w1.nbytes + w2.nbytes):
                w_cat = torch.cat((w1, w2), dim=0)
                gu_packed = F.linear(x, w_cat)
                del w_cat
            else:
                x_2d = x.reshape(-1, x.shape[-1])
                if 0 in x_2d.stride():
                    x_2d = x_2d.contiguous()
                m1 = w1.shape[0]
                gu_2d = x.new_empty((x_2d.shape[0], 2 * m1))
                with torch.amp.autocast(x.device.type, enabled=False):
                    torch.mm(x_2d, w1.t(), out=gu_2d[:, :m1])
                    torch.mm(x_2d, w2.t(), out=gu_2d[:, m1:])
                gu_packed = gu_2d.view(*x.shape[:-1], 2 * m1)
        if gu_packed is not None:
            if gu_slot is not None and scope is not None and not scope.is_recompute:
                for stale_k in ("gu_packed", "gu"):
                    prev_s = gu_slot.pop(stale_k, None)
                    if prev_s is not None and prev_s[-1] is not None:
                        prev_s[-1].release()
                reserve_fn = get_glu_replay_reserve_fn() or reserve_recompute_replay_bytes
                gu_lease = reserve_fn(gu_packed.device, gu_packed.nbytes)
                if gu_lease is not None:
                    gu_slot["gu_packed"] = (gu_packed.detach(), gu_lease)
            return linear_or_skip_recompute(self.down_proj, glu.packed(gu_packed))
    if gu_slot is not None and scope is not None:
        if not torch.is_grad_enabled() and not scope.is_recompute:
            g_out = self.gate_proj(x)
            u_out = self.up_proj(x)
            for stale_k in ("gu_packed", "gu"):
                prev_s = gu_slot.pop(stale_k, None)
                if prev_s is not None and prev_s[-1] is not None:
                    prev_s[-1].release()
            reserve_fn = get_glu_replay_reserve_fn() or reserve_recompute_replay_bytes
            gu_lease = reserve_fn(g_out.device, g_out.nbytes + u_out.nbytes)
            if gu_lease is not None:
                gu_slot["gu"] = (g_out.detach(), u_out.detach(), gu_lease)
            return linear_or_skip_recompute(self.down_proj, glu(g_out, u_out))
        if scope.is_recompute and torch.is_grad_enabled():
            packed_entry = gu_slot.pop("gu_packed", None)
            if packed_entry is not None:
                gu_s, gu_lease = packed_entry
                if gu_lease is not None:
                    gu_lease.release()
                if (
                    hasattr(glu, "packed")
                    and self.gate_proj.weight.shape[0] == self.up_proj.weight.shape[0]
                    and gu_s.shape == (*x.shape[:-1], self.gate_proj.weight.shape[0] + self.up_proj.weight.shape[0])
                    and gu_s.dtype == x.dtype
                    and gu_s.device == x.device
                ):
                    gu_out = ReplayPackedDualLinear.apply(x, self.gate_proj.weight, self.up_proj.weight, gu_s)
                    if _can_fuse_glu_down_proj(self, gu_out, glu, scope=scope):
                        skip_term = is_recompute_skip_target(self.down_proj) and (
                            gu_out.requires_grad or self.down_proj.weight.requires_grad
                        )
                        return fused_packed_glu_down_proj(gu_out, self.down_proj.weight, glu, skip_fwd=skip_term)
                    return linear_or_skip_recompute(self.down_proj, glu.packed(gu_out))
            entry = gu_slot.pop("gu", None)
            if entry is not None:
                g_s, u_s, gu_lease = entry
                if gu_lease is not None:
                    gu_lease.release()
                if (
                    g_s.shape == (*x.shape[:-1], self.gate_proj.weight.shape[0])
                    and u_s.shape == (*x.shape[:-1], self.up_proj.weight.shape[0])
                    and g_s.dtype == x.dtype
                    and u_s.dtype == x.dtype
                    and g_s.device == x.device
                ):
                    g_out, u_out = ReplayDualLinear.apply(x, self.gate_proj.weight, self.up_proj.weight, g_s, u_s)
                    if _can_fuse_glu_down_proj(self, g_out, glu, scope=scope):
                        skip_term = is_recompute_skip_target(self.down_proj) and (
                            g_out.requires_grad or u_out.requires_grad or self.down_proj.weight.requires_grad
                        )
                        return fused_glu_down_proj(g_out, u_out, self.down_proj.weight, glu, skip_fwd=skip_term)
                    return linear_or_skip_recompute(self.down_proj, glu(g_out, u_out))
    if (
        torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
        and not torch.is_anomaly_enabled()
        and (
            plain_gu
            if plain_gu is not None
            else (is_plain_replay_linear(self.gate_proj, x) and is_plain_replay_linear(self.up_proj, x))
        )
    ):
        w1, w2 = self.gate_proj.weight, self.up_proj.weight
        fuse_down = _can_fuse_glu_down_proj(self, x, glu, scope=scope)
        is_skip_target = is_recompute_skip_target(self.down_proj) if fuse_down else False
        if (
            hasattr(glu, "packed")
            and not torch.are_deterministic_algorithms_enabled()
            and _can_fuse_gate_up_weights(self, x)
            and (
                can_alias_cat_dim0(w1, w2)
                or x.nbytes > 2 * (w1.nbytes + w2.nbytes)
                or (w1.is_contiguous() and w2.is_contiguous() and (w1.shape[0] % 8) == 0)
            )
        ):
            gu_out = FusedPackedDualLinear.apply(x, w1, w2)
            if fuse_down:
                skip_term = is_skip_target and (gu_out.requires_grad or self.down_proj.weight.requires_grad)
                return fused_packed_glu_down_proj(gu_out, self.down_proj.weight, glu, skip_fwd=skip_term)
            return linear_or_skip_recompute(self.down_proj, glu.packed(gu_out))
        g_out, u_out = FusedDualLinear.apply(x, w1, w2)
        if fuse_down:
            skip_term = is_skip_target and (
                g_out.requires_grad or u_out.requires_grad or self.down_proj.weight.requires_grad
            )
            return fused_glu_down_proj(g_out, u_out, self.down_proj.weight, glu, skip_fwd=skip_term)
        return linear_or_skip_recompute(self.down_proj, glu(g_out, u_out))
    return linear_or_skip_recompute(self.down_proj, glu(self.gate_proj(x), self.up_proj(x)))


def _fused_glu_forward(self, x: torch.Tensor) -> torch.Tensor:
    """`down(act(gate(x)) * up(x))` with the activation and multiply in one kernel."""
    return run_with_shared_overlap(self, x, _fused_glu_dispatch, getattr(self, _GLU_MUL_ATTR))


def _fused_glu_mlp_class(original: type) -> type:
    """``original`` with the toolkit's fused GLU kernel, chosen by probing the instance's ``act_fn``; an activation the
    kernels do not compute falls back to the family's own forward."""

    class _FusedGluMLP(original):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            setattr(self, _GLU_MUL_ATTR, resolve_fused_glu_mul(getattr(self, "act_fn", None)))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            glu = getattr(self, _GLU_MUL_ATTR)
            if glu is None:
                return original.forward(self, x)
            return run_with_shared_overlap(self, x, _fused_glu_dispatch, glu)

    return _rebrand(_FusedGluMLP, original, "glu_mlp")


def _lce_forward_for_class(original: type, spec: LigerFamilySpec) -> Callable:
    """Build ``lce_forward`` for ``original``, preserving vision-input parameters (``pixel_values``, etc.) on
    multimodal ``*ForConditionalGeneration`` wrappers while never declaring ``output_router_logits``."""
    forward = build_lce_forward(spec.router_aux_loss_in_head, spec.fp32_logits)
    orig_params = inspect.signature(original.forward).parameters
    if "pixel_values" not in orig_params:
        return forward
    sig = inspect.signature(forward)
    base_params = list(sig.parameters.values())
    existing = set(sig.parameters) | {"output_router_logits"}
    extra = [
        param.replace(kind=inspect.Parameter.KEYWORD_ONLY, default=None)
        for name, param in orig_params.items()
        if name not in existing and param.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    ]
    forward.__signature__ = sig.replace(parameters=[*base_params[:-1], *extra, base_params[-1]])
    return forward


def apply_fused_modules(module: ModuleType, spec: LigerFamilySpec, flags: dict) -> list[str]:
    """Swap every role the spec fills and the flags enable; idempotent, returns the roles patched."""
    patched: list[str] = []

    if flags.get("rms_norm") and (spec.rms_norm or spec.gated_rms_norm):
        for name in spec.rms_norm:
            original = _named_class(module, name, spec)
            if getattr(original, _PATCHED_MARKER, None) != "rms_norm":
                setattr(module, name, _rms_norm_class(original, spec))
        for name in spec.gated_rms_norm:
            original = _named_class(module, name, spec)
            if getattr(original, _PATCHED_MARKER, None) != "gated_rms_norm":
                setattr(module, name, _fused_gated_rms_norm_class(original))
        patched.append(f"RMSNorm({', '.join(spec.rms_norm + spec.gated_rms_norm)})")

    if _glu_flag_on(flags) and spec.glu_mlp:
        for name in spec.glu_mlp:
            original = _named_class(module, name, spec)
            if getattr(original, _PATCHED_MARKER, None) != "glu_mlp":
                setattr(module, name, _fused_glu_mlp_class(original))
        patched.append(f"GLU({', '.join(spec.glu_mlp)})")

    # Only where the spec declares the rotary is Liger's; under delegation the role is upstream's.
    if flags.get("rope") and spec.rope:
        module.apply_rotary_pos_emb = liger_rotary_pos_emb
        patched.append("RoPE")

    if flags.get("fused_linear_cross_entropy") and spec.causal_lm:
        for name in spec.causal_lm:
            original = _named_class(module, name, spec)
            patch_layer_forward(original, _lce_forward_for_class(original, spec))
        patched.append(f"FusedLinearCrossEntropy({', '.join(spec.causal_lm)})")

    return patched


def apply_wrapper_lce_head(wrapper_target: tuple[str, str], spec: LigerFamilySpec) -> str:
    """Patch a composite wrapper's ``*ForConditionalGeneration.forward`` with :func:`build_wrapper_lce_forward`.
    Idempotent."""
    module_path, class_name = wrapper_target
    module = importlib.import_module(module_path)
    cls = _named_class(module, class_name, spec)
    if not getattr(cls.forward, _WRAPPER_LCE_MARKER, False):
        wrapper_forward = build_wrapper_lce_forward(cls.forward, spec.router_aux_loss_in_head, spec.fp32_logits)
        setattr(wrapper_forward, _WRAPPER_LCE_MARKER, True)
        patch_layer_forward(cls, wrapper_forward)
    return f"FusedLinearCrossEntropy({class_name})"


def _bind_forward(module: nn.Module, forward: Callable) -> None:
    """Install the module-level ``forward`` on one instance as a partial, which pickles the function by
    reference where a bound method would unpickle to the class's own ``forward``."""
    module.forward = functools.partial(forward, module)


def apply_fused_modules_to_model(model, spec: LigerFamilySpec, flags: dict) -> None:
    """Apply the same roles to a built model, matched by class name. Every module binding survives
    ``torch.save``/``torch.load``; the fused-loss head's does not."""
    if flags.get("rms_norm"):
        for module in model.modules():
            name = type(module).__name__
            if name in spec.rms_norm:
                if spec.rms_norm_kernel == "native":
                    module.native_rms_casting_mode = spec.rms_norm_casting_mode
                    _bind_forward(module, native_rms_norm_forward)
                else:
                    _configure_liger_rms_norm(
                        module, offset=spec.rms_norm_offset, casting_mode=spec.rms_norm_casting_mode
                    )
                    _bind_forward(module, LigerRMSNorm.forward)
            elif name in spec.gated_rms_norm and getattr(type(module), _PATCHED_MARKER, None) != "gated_rms_norm":
                _bridge_gated_norm(module)
                _bind_forward(module, fused_gated_rms_norm_forward)
    if _glu_flag_on(flags):
        for module in model.modules():
            if type(module).__name__ not in spec.glu_mlp:
                continue
            # The class swap already fuses this module unless something (upstream's instance patch)
            # bound a forward over it; re-binding puts the toolkit's patch last.
            if getattr(type(module), _PATCHED_MARKER, None) == "glu_mlp" and "forward" not in module.__dict__:
                continue
            fused_mul = getattr(module, _GLU_MUL_ATTR, None) or resolve_fused_glu_mul(getattr(module, "act_fn", None))
            if fused_mul is not None:
                setattr(module, _GLU_MUL_ATTR, fused_mul)
                _bind_forward(module, _fused_glu_forward)
    if flags.get("fused_linear_cross_entropy"):
        # A bound method, not `_bind_forward`: the closure cannot be pickled by reference anyway, and
        # `_liger_fused_head_installed` detects the head by the function's module, which a partial hides.
        model_cls_name = type(model).__name__
        if model_cls_name in spec.causal_lm:
            model.forward = MethodType(_lce_forward_for_class(type(model), spec), model)
        elif model_cls_name in _WRAPPER_HEAD_CLASS_NAMES and not getattr(model.forward, _WRAPPER_LCE_MARKER, False):
            cls_forward = type(model).forward
            if getattr(cls_forward, _WRAPPER_LCE_MARKER, False):
                model.forward = MethodType(cls_forward, model)
            else:
                wrapper_forward = build_wrapper_lce_forward(
                    cls_forward, spec.router_aux_loss_in_head, spec.fp32_logits
                )
                setattr(wrapper_forward, _WRAPPER_LCE_MARKER, True)
                model.forward = MethodType(wrapper_forward, model)
