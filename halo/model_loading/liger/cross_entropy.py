"""Liger-backed cross-entropy scoped to ``transformers.loss.loss_utils``, the fused-loss forward every
toolkit causal-LM spec installs, and the fused head loss a caller scoring hidden states itself runs."""

from __future__ import annotations

import functools
from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
from liger_kernel.ops.cross_entropy import MAX_FUSED_SIZE, element_mul_kernel, liger_cross_entropy_kernel
from liger_kernel.transformers import LigerCrossEntropyLoss
from liger_kernel.transformers.functional import liger_fused_linear_cross_entropy
from liger_kernel.transformers.model.loss_utils import LigerForCausalLMLoss, unpack_cross_entropy_result
from liger_kernel.transformers.model.output_classes import LigerMoeCausalLMOutputWithPast
from transformers.loss import loss_utils

from halo.kernels.logprobs import LABEL_IGNORE_INDEX, chunked_token_sum, cross_entropy_sum, logit_chunk_rows
from halo.models.head_transform import HeadTransform, resolve_head_transform, resolve_head_transform_spec
from halo.models.introspection.config_access import get_config_field
from halo.models.introspection.unwrapping import base_transformers_model
from halo.models.upstream.upstream_guard import resolve_cache_name, takes_legacy_cache_names

# Captured before any patch so the CPU / unsupported-kwarg fallback below cannot recurse.
_TORCH_CROSS_ENTROPY = F.cross_entropy


@functools.cache
def _ce_num_warps(device_index: int, element_size: int) -> int:
    if getattr(torch.version, "hip", None) is not None:
        return 16
    is_blackwell = torch.cuda.get_device_capability(device_index)[0] >= 10
    return 8 if (element_size == 2 and is_blackwell) else 32


class _SyncFreeLigerCrossEntropy(torch.autograd.Function):
    """Runs Liger's Triton cross-entropy kernel without the four CUDA→host syncs in upstream
    ``LigerCrossEntropyFunction`` (``target_mask.sum().item()``, min/max bounds asserts, and ``torch.equal`` in
    backward). Caller guarantees ``weight is None``, ``label_smoothing == 0.0``, and 2-D CUDA logits."""

    @staticmethod
    def forward(ctx, logits: torch.Tensor, target: torch.Tensor, ignore_index: int, reduction: str) -> torch.Tensor:
        if logits.stride(-1) != 1:
            logits = logits.contiguous()
        if target.stride(-1) != 1:
            target = target.contiguous()
        n_rows, vocab_size = logits.shape
        block_size = min(MAX_FUSED_SIZE, triton.next_power_of_2(vocab_size))
        num_warps = _ce_num_warps(logits.device.index or 0, logits.element_size())
        loss_1d = torch.zeros(n_rows, dtype=torch.float32, device=logits.device)
        requires_grad = logits.requires_grad

        liger_cross_entropy_kernel[(n_rows,)](
            X_ptr=logits,
            X_stride=logits.stride(-2),
            Y_ptr=target,
            Y_stride=target.stride(-1),
            weight_ptr=None,
            loss_ptr=loss_1d,
            z_loss_ptr=None,
            loss_stride=loss_1d.stride(-1),
            token_accuracy_ptr=None,
            token_accuracy_stride=0,
            predicted_tokens_ptr=None,
            predicted_tokens_stride=0,
            n_cols=vocab_size,
            n_non_ignore=1,
            sum_non_ignore_weight=1,
            ignore_index=ignore_index,
            weight_sum=0.0,
            lse_square_scale=0.0,
            label_smoothing=0.0,
            reduction="sum",
            softcap=None,
            RETURN_Z_LOSS=False,
            RETURN_TOKEN_ACCURACY=False,
            RETURN_PREDICTED_TOKENS=False,
            BLOCK_SIZE=block_size,
            HAS_WEIGHT=False,
            HAS_SOFTCAPPING=False,
            HAS_GRADIENTS=requires_grad,
            num_warps=num_warps,
        )

        denom: torch.Tensor | None = None
        if reduction == "none":
            loss = loss_1d.to(logits.dtype)
        elif reduction == "sum":
            loss = torch.sum(loss_1d).to(logits.dtype)
        else:
            denom = (target != ignore_index).sum().clamp(min=1).to(torch.float32)
            loss = (torch.sum(loss_1d) / denom).to(logits.dtype)

        if requires_grad:
            ctx.save_for_backward(logits.detach(), denom)
        ctx.reduction = reduction
        ctx.block_size = block_size
        ctx.num_warps = num_warps
        return loss

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        grad_logits, denom = ctx.saved_tensors
        if ctx.reduction == "none":
            grad_logits = grad_logits * grad_output.unsqueeze(dim=1)
        else:
            scale = grad_output.float() if denom is None else (grad_output.float() / denom)
            n_rows, vocab_size = grad_logits.shape
            element_mul_kernel[(n_rows,)](
                grad_logits,
                grad_logits.stride(-2),
                scale,
                vocab_size,
                BLOCK_SIZE=ctx.block_size,
                num_warps=ctx.num_warps,
            )
        return grad_logits, None, None, None


@functools.lru_cache(maxsize=1)
def _default_ce():
    return LigerCrossEntropyLoss(ignore_index=LABEL_IGNORE_INDEX, reduction="mean")


def liger_cross_entropy(
    input: torch.Tensor,
    target: torch.Tensor,
    weight: torch.Tensor | None = None,
    size_average: bool | None = None,
    ignore_index: int = LABEL_IGNORE_INDEX,
    reduce: bool | None = None,
    reduction: str = "mean",
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    """Drop-in ``F.cross_entropy`` backed by Liger; CPU tensors and deprecated ``size_average``/``reduce`` stay on
    torch, as Liger is Triton/CUDA-only."""
    if not input.is_cuda or size_average is not None or reduce is not None:
        return _TORCH_CROSS_ENTROPY(
            input,
            target,
            weight=weight,
            size_average=size_average,
            ignore_index=ignore_index,
            reduce=reduce,
            reduction=reduction,
            label_smoothing=label_smoothing,
        )
    if (
        weight is None
        and label_smoothing == 0.0
        and reduction in ("sum", "mean", "none")
        and target.is_cuda
        and type(input) is torch.Tensor
        and input.dim() == 2
        and target.dim() == 1
        and target.dtype in (torch.int64, torch.int32)
        and input.size(0) > 0
    ):
        logits = input if torch.is_grad_enabled() else input.detach()
        return _SyncFreeLigerCrossEntropy.apply(logits, target, ignore_index, reduction)
    if weight is not None or (ignore_index, reduction, label_smoothing) != (LABEL_IGNORE_INDEX, "mean", 0.0):
        return LigerCrossEntropyLoss(
            weight=weight,
            ignore_index=ignore_index,
            reduction=reduction,
            label_smoothing=label_smoothing,
        )(input, target)
    return _default_ce()(input, target)


class _AttributeOverride:
    """Read-through view of a module with attributes replaced; writes reach the wrapped module, so a later writer
    through ``torch.nn`` (upstream Liger's appliers) mutates the real one."""

    def __init__(self, wrapped, **overrides):
        object.__setattr__(self, "_wrapped", wrapped)
        object.__setattr__(self, "_overrides", overrides)

    def __getattr__(self, name: str):
        overrides = self.__dict__["_overrides"]
        return overrides[name] if name in overrides else getattr(self.__dict__["_wrapped"], name)

    def __setattr__(self, name: str, value) -> None:
        setattr(self.__dict__["_wrapped"], name, value)


# ``loss_utils`` reaches cross-entropy only as ``nn.functional.cross_entropy``, so overriding its ``nn`` global
# redirects that call alone. Assigning ``torch.nn.functional.cross_entropy`` would swap the kernel process-wide,
# including CP's fp32 loss and any 3-D or soft-target call, which this replacement cannot serve.
_LOSS_UTILS_NN = _AttributeOverride(
    nn, functional=_AttributeOverride(nn.functional, cross_entropy=liger_cross_entropy)
)


def patch_loss_utils_cross_entropy() -> None:
    """Route ``transformers.loss.loss_utils``' cross-entropy through Liger. Idempotent."""
    loss_utils.nn = _LOSS_UTILS_NN


def _resolve_fused_scoring(model: nn.Module, skip_logits: bool | None, has_labels: bool) -> tuple[bool, HeadTransform]:
    """Whether a forward scores through the fused loss (unset, a training forward with labels does), and the family's
    head transform; checked before the backbone runs."""
    if skip_logits and not has_labels:
        raise ValueError("skip_logits is True, but labels and shift_labels are None")
    if skip_logits is None:
        skip_logits = model.training and has_labels
    transform = resolve_head_transform_spec(type(model)).transform(model.config)
    return skip_logits, transform


def _resolve_router_logits_flag(model: nn.Module, explicit: bool | None, router_aux_loss_in_head: bool) -> bool | None:
    """The ``output_router_logits`` to forward as the family's head does: an explicit value as given, True where only
    the config asks, else ``None`` (the backbone resolves an omitted flag from the config)."""
    requested = explicit if explicit is not None else get_config_field(model.config, "output_router_logits", False)
    if requested and router_aux_loss_in_head:
        raise ValueError(
            f"Liger fused_linear_cross_entropy on {type(model).__name__} requires "
            f"output_router_logits=False: the fused loss replaces the lm_head projection the "
            f"family's own head runs before assembling a router aux loss, so nothing would add "
            f"that term to the objective. Use moe_balancing: bias_update (or none), or set "
            f"fused_linear_cross_entropy: false in liger_kernel_config."
        )
    if explicit is not None:
        return explicit
    return True if requested else None


def _fused_transform_causal_lm_loss(
    model: nn.Module, transform: HeadTransform, hidden_states: torch.Tensor, labels, shift_labels, kwargs: dict
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Fused linear cross-entropy for a head with ``softcap`` or ``vocab_size`` truncation via
    :func:`fused_head_ce_sum` on CUDA when ``lm_head`` is a plain ``nn.Linear``, else eager head projection."""
    lm_head = model.lm_head
    is_plain_linear = isinstance(lm_head, nn.Linear) and type(lm_head).forward is nn.Linear.forward
    if is_plain_linear and transform.logit_scale is not None and lm_head.bias is not None:
        raise ValueError(
            f"Liger fused_linear_cross_entropy folds logit_scale onto the hidden states, but "
            f"{type(model).__name__} carries an lm_head bias — the fused loss would silently "
            f"differ from the unfused one. Set fused_linear_cross_entropy: false for this "
            f"checkpoint."
        )
    ignore_index = kwargs.get("ignore_index", LABEL_IGNORE_INDEX)
    if shift_labels is None:
        shift_labels = F.pad(labels, (0, 1), value=ignore_index)[..., 1:].contiguous()
    else:
        shift_labels = shift_labels.contiguous()

    flat_hidden = hidden_states.reshape(-1, hidden_states.shape[-1])
    flat_targets = shift_labels.reshape(-1).to(flat_hidden.device)
    valid_mask = flat_targets != ignore_index
    num_items_in_batch = kwargs.get("num_items_in_batch")
    return_token_accuracy = bool(kwargs.get("return_token_accuracy", False))

    if is_plain_linear and flat_hidden.is_cuda and flat_targets.numel() > 0:
        frozen_head = (not torch.is_grad_enabled()) or (
            not lm_head.weight.requires_grad and (lm_head.bias is None or not lm_head.bias.requires_grad)
        )
        loss_sum, predicted_tokens = fused_head_ce_sum(
            lm_head, transform, flat_hidden, flat_targets, frozen_head=frozen_head, ignore_index=ignore_index
        )
    else:
        logits = transform.project(lm_head, flat_hidden)
        loss_sum = (
            cross_entropy_sum(logits, flat_targets)
            if ignore_index == LABEL_IGNORE_INDEX
            else F.cross_entropy(logits.float(), flat_targets, ignore_index=ignore_index, reduction="sum")
        )
        predicted_tokens = logits.detach().argmax(dim=-1) if return_token_accuracy else None

    if num_items_in_batch is not None:
        denom = (
            num_items_in_batch.to(device=loss_sum.device, dtype=loss_sum.dtype)
            if torch.is_tensor(num_items_in_batch)
            else torch.tensor(float(num_items_in_batch), device=loss_sum.device, dtype=loss_sum.dtype)
        )
        loss = torch.where(denom > 0, loss_sum / denom.clamp(min=1), loss_sum * 0.0)
    else:
        valid_count = valid_mask.sum().to(dtype=loss_sum.dtype)
        loss = torch.where(valid_count > 0, loss_sum / valid_count.clamp(min=1), loss_sum * 0.0)

    token_accuracy = None
    if return_token_accuracy and predicted_tokens is not None:
        valid_count = valid_mask.sum()
        correct = ((predicted_tokens == flat_targets) & valid_mask).sum()
        token_accuracy = torch.where(
            valid_count > 0,
            correct.to(torch.float32) / valid_count.clamp(min=1).to(torch.float32),
            torch.zeros((), device=loss_sum.device, dtype=torch.float32),
        )
    return loss, token_accuracy


def _fused_causal_lm_loss(
    model: nn.Module, transform: HeadTransform, hidden_states: torch.Tensor, labels, shift_labels, kwargs: dict
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """The fused loss and token accuracy over the kept hidden states, applying ``transform``."""
    if transform.softcap is not None or transform.vocab_size is not None:
        return _fused_transform_causal_lm_loss(model, transform, hidden_states, labels, shift_labels, kwargs)
    if getattr(model.lm_head, "bias", None) is not None:
        raise ValueError(
            f"Liger fused_linear_cross_entropy computes logits from lm_head.weight alone, but "
            f"{type(model).__name__} carries an lm_head bias — the fused loss would silently "
            f"differ from the unfused one. Set fused_linear_cross_entropy: false for this "
            f"checkpoint."
        )
    # LigerForCausalLMLoss applies the shift, the `num_items_in_batch` normalisation matching ForCausalLMLoss (a mean
    # would normalise per-rank, scaling the loss by world_size), and the token accuracy TRL reads under
    # use_liger_kernel.
    fused_hidden_states = transform.scale_hidden(hidden_states)
    if transform.logit_scale is not None:
        fused_hidden_states = fused_hidden_states * transform.logit_scale
    result = LigerForCausalLMLoss(
        hidden_states=fused_hidden_states,
        lm_head_weight=model.lm_head.weight,
        labels=labels,
        shift_labels=shift_labels,
        # Off the head, as a composite wrapper's `config.hidden_size` is the wrapper's.
        hidden_size=model.lm_head.weight.shape[-1],
        **kwargs,
    )
    loss, _, token_accuracy, _ = unpack_cross_entropy_result(result)
    return loss, token_accuracy


def build_lce_forward(router_aux_loss_in_head: bool = False, fp32_logits: bool = False) -> Callable:
    """A fused-loss ``forward`` applying the family's head transform, including softcap and vocabulary truncation via
    :func:`fused_head_ce_sum`. ``router_aux_loss_in_head`` refuses ``output_router_logits``, since nothing would add
    that term to the objective. ``fp32_logits`` casts the logits of a forward that returns them before softcap, as the
    family's own head does."""

    @takes_legacy_cache_names
    def lce_forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        skip_logits: bool | None = None,
        **kwargs,
    ) -> LigerMoeCausalLMOutputWithPast:
        shift_labels = kwargs.pop("shift_labels", None)
        # From kwargs: `honors_router_logits_flag` looks for this parameter on the forward, and declaring it would
        # report that a family whose head lacks it honors the flag, moving its router balancing off `bias_update`.
        explicit_router_logits = kwargs.pop("output_router_logits", None)
        skip_logits, transform = _resolve_fused_scoring(
            self, skip_logits, labels is not None or shift_labels is not None
        )
        router_logits_flag = _resolve_router_logits_flag(self, explicit_router_logits, router_aux_loss_in_head)
        if router_logits_flag is not None:
            kwargs["output_router_logits"] = router_logits_flag

        loss_only = {k: kwargs.pop(k) for k in ("num_items_in_batch", "return_token_accuracy") if k in kwargs}

        cache_name = resolve_cache_name(self.model.forward)
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **{cache_name: cache},
            **kwargs,
        )

        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        kept_hidden_states = outputs.last_hidden_state[:, slice_indices, :]
        loss_kwargs = {**kwargs, **loss_only}
        logits = loss = token_accuracy = None
        if skip_logits:
            loss, token_accuracy = _fused_causal_lm_loss(
                self, transform, kept_hidden_states, labels, shift_labels, loss_kwargs
            )
        else:
            if fp32_logits:
                logits = self.lm_head(transform.scale_hidden(kept_hidden_states))
                if transform.vocab_size is not None:
                    logits = logits[..., : transform.vocab_size]
                logits = transform.scale_logits(logits.float())
            else:
                logits = transform.project(self.lm_head, kept_hidden_states)
            if labels is not None or shift_labels is not None:
                loss = self.loss_function(
                    logits=logits, labels=labels, shift_labels=shift_labels, vocab_size=logits.shape[-1], **loss_kwargs
                )

        # Liger's own output class: TRL reads token_accuracy off it whenever use_liger_kernel is on.
        return LigerMoeCausalLMOutputWithPast(
            loss=loss,
            aux_loss=None,
            token_accuracy=token_accuracy,
            logits=logits,
            cache=getattr(outputs, cache_name),
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            router_logits=getattr(outputs, "router_logits", None),
        )

    return lce_forward


class FusedHeadLossUnavailable(ValueError):
    """Liger's fused linear cross-entropy cannot reproduce a model's head path; the message says why."""


def fused_head_ce_sum(
    head: nn.Linear,
    transform: HeadTransform,
    hidden: torch.Tensor,
    targets: torch.Tensor,
    *,
    frozen_head: bool = False,
    ignore_index: int = LABEL_IGNORE_INDEX,
    return_predicted_tokens: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """The fp32 cross-entropy summed over the rows of ``hidden`` under ``transform.project(head, hidden)``, and each
    supervised row's argmax (``-1`` when ignored, or ``None`` when ``return_predicted_tokens=False``), through Liger's
    fused linear cross-entropy: a loop over row chunks, each a head GEMM and a Triton cross-entropy kernel that writes
    the gradients in the forward, so no ``[N, V]`` logits plane exists. A logit scale needs a bias-free head; the
    softcap runs in the cross-entropy kernel. ``frozen_head`` leaves the head out of the graph, as Liger keys the weight
    gradient on the weight's ``requires_grad``."""
    weight, bias = transform.kept_rows(head.weight, head.bias)
    if frozen_head:
        weight, bias = weight.detach(), None if bias is None else bias.detach()
    fused_hidden = transform.scale_hidden(hidden)
    if transform.logit_scale is not None:
        fused_hidden = fused_hidden * transform.logit_scale
    if weight.dtype != fused_hidden.dtype:
        weight = weight.to(fused_hidden.dtype)
        if bias is not None and bias.dtype != fused_hidden.dtype:
            bias = bias.to(fused_hidden.dtype)
    result = liger_fused_linear_cross_entropy(
        fused_hidden,
        weight,
        targets,
        bias,
        ignore_index=ignore_index,
        reduction="sum",
        softcap=transform.softcap,
        accum_dtype=torch.float32,
        return_predicted_tokens=return_predicted_tokens,
    )
    return result.loss, result.predicted_tokens


def fused_head_loss(model: nn.Module) -> Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """:func:`fused_head_ce_sum` bound to ``model``'s head. Raises :class:`FusedHeadLossUnavailable` on a PEFT tuner or
    a low-precision module on the output embedding, an unverifiable head path, or a logit scale over a biased head."""
    base = base_transformers_model(model)
    head = base.get_output_embeddings()
    if not isinstance(head, nn.Linear) or type(head).forward is not nn.Linear.forward:
        raise FusedHeadLossUnavailable(
            f"{type(base).__name__}'s output embedding is a {type(head).__name__}, not a plain nn.Linear"
        )
    if any(getattr(module, "base_layer", None) is head for module in base.modules()):
        raise FusedHeadLossUnavailable(
            f"a PEFT tuner wraps {type(base).__name__}'s output embedding, whose delta the kernel would drop"
        )
    try:
        transform = resolve_head_transform(base)
    except (TypeError, ValueError) as error:
        raise FusedHeadLossUnavailable(str(error)) from error
    if transform.logit_scale is not None and head.bias is not None:
        raise FusedHeadLossUnavailable(
            f"{type(base).__name__}'s logit scale multiplies a biased head, so it cannot fold onto the hidden states"
        )
    return functools.partial(fused_head_ce_sum, head, transform)


def head_token_ce_sum(model: nn.Module, *, fused: bool) -> Callable[..., torch.Tensor]:
    """``(hidden [N, H], targets [N], *, frozen_head) -> fp32 CE sum`` under ``model``'s head path, for hidden states
    the forward's own loss does not score: Liger's fused linear cross-entropy where ``fused`` and the rows sit on a GPU,
    else chunked fp32 logits, the fallback CP and PP use. An empty plane skips Liger, whose chunking divides by its
    length."""
    base = base_transformers_model(model)
    head = base.get_output_embeddings()
    transform = resolve_head_transform(base)
    chunk_rows = logit_chunk_rows(head.out_features)
    fused_loss = fused_head_loss(base) if fused else None

    def chunk_ce(frozen_head: bool, hidden: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        project = head
        if frozen_head:
            weight, bias = head.weight.detach(), None if head.bias is None else head.bias.detach()
            project = functools.partial(F.linear, weight=weight, bias=bias)
        return cross_entropy_sum(transform.project(project, hidden), targets)

    def score(hidden: torch.Tensor, targets: torch.Tensor, *, frozen_head: bool = False) -> torch.Tensor:
        if fused_loss is not None and hidden.is_cuda and targets.numel() > 0:
            return fused_loss(hidden, targets, frozen_head=frozen_head, return_predicted_tokens=False)[0]
        return chunked_token_sum(functools.partial(chunk_ce, frozen_head), hidden, targets, chunk_rows)

    return score
