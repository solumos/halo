"""Toolkit patches for upstream Nemotron-H and its Radio vision tower: the Mamba scan (Triton SSD on CUDA, per-group
and per-document eager fallback), fused grouped gated RMSNorm and ``relu2``, and the two values no serving engine reads
the way upstream's trainer does. Idempotent; a moved upstream signature fails loud."""

import functools
import logging
import threading
from types import MethodType, ModuleType
from typing import NamedTuple

import peft.tuners.lora.layer as peft_lora_layer
import peft.tuners.tuners_utils as peft_tuners_utils
import torch
import torch.nn.functional as F
import torch.utils.checkpoint as torch_checkpoint
import transformers.models.nemotron_h.modeling_nemotron_h as nemotron_modeling
import transformers.models.nemotron_h_omni.modeling_nemotron_h_omni as omni_modeling
import transformers.models.radio.modeling_radio as radio_modeling
from torch import nn
from torch.autograd.function import once_differentiable
from transformers import modeling_flash_attention_utils as flash_utils
from transformers.integrations.flash_attention import flash_attention_forward

from halo.env import uses_direct_flash_replay, uses_mamba2_replay
from halo.hardware import begin_cuda_capture_scope, end_cuda_capture_scope, is_cuda_stream_capturing
from halo.kernels.causal_conv1d import (
    causal_conv1d,
    causal_conv1d_bwd,
    causal_conv1d_fwd,
    is_causal_conv1d_supported,
    uses_fused_causal_conv1d_kernel,
    warm_causal_conv1d_kernels,
)
from halo.kernels.grouped_gated_rmsnorm import (
    grouped_gated_rmsnorm,
    grouped_gated_rmsnorm_bwd,
    grouped_gated_rmsnorm_fwd,
    is_grouped_gated_rmsnorm_supported,
    uses_grouped_gated_rmsnorm_kernel,
    warm_grouped_gated_rmsnorm_kernels,
)
from halo.kernels.grouped_mm import grouped_mm_output_replay
from halo.kernels.mamba2_ssd import (
    is_mamba2_ssd_packed_supported,
    is_mamba2_ssd_supported,
    mamba2_chunk_scan_ssd,
    mamba2_chunk_scan_ssd_packed,
    mamba2_ssd_backward,
    mamba2_ssd_cb_forward,
    mamba2_ssd_forward,
    uses_mamba2_ssd_kernel,
    warm_mamba2_ssd_kernels,
)
from halo.kernels.relu2 import (
    fused_relu2,
    fused_relu2_down_proj,
    is_relu2_activation,
    uses_fused_relu2_kernel,
    warm_relu2_kernels,
)
from halo.kernels.rms_norm import (
    fused_residual_add_rms_norm_stacked_linear,
    fused_rms_norm,
    fused_rms_norm_stacked_linear,
    fused_rms_norm_with_residual,
    fused_rms_norm_with_rstd,
    replay_fused_rms_norm_with_residual,
    replay_residual_add_rms_norm,
    replay_residual_add_rms_norm_full,
    residual_add_rms_norm,
    residual_add_rms_norm_with_rstd,
    rms_norm_scale_with_rstd,
    supports_fused_rms_norm,
    supports_residual_add_rms_norm,
    uses_fused_rms_norm,
)
from halo.models.adaptive_checkpointing import is_adaptive_probe_active
from halo.models.attention.backend_setup import (
    is_memoized_all_ones_mask,
    mark_all_ones_mask,
    mark_unpacked_position_ids,
    reserve_recompute_replay_bytes,
    run_replayed_direct_flash,
)
from halo.models.attention.selection import flash_attention_deterministic
from halo.models.attention.tensor_memo import TensorMemo
from halo.models.gradient_checkpointing import active_recompute_scope, patch_layer_forward
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.recompute_terminal import (
    ReplayLinear,
    ReplayTripleLinear,
    SkipFwdLinear,
    SkipFwdLinearZeroAlloc,
    add_or_skip_recompute,
    has_only_chaining_safe_hooks,
    is_non_chaining_hook,
    is_plain_replay_linear,
    is_recompute_skip_target,
    linear_or_skip_recompute,
    run_with_shared_overlap,
    scoped_shared_overlap,
    set_recompute_skip_target_id,
    supports_shared_experts_overlap,
    try_alias_cat_dim0_no_grad,
)
from halo.models.row_documents import row_documents
from halo.models.upstream.conversion_overrides import NEMOTRON_H_COMPOSITE_CLASS
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# Documents share a scan while the padded batch they make costs at most this over their tokens. A short document's cost
# is mostly the scan's own, so a row of them gains from sharing, and a skewed row pays the longest for every member.
_MAX_PADDED_AREA = 1.25
_FUSED_FORWARD_ATTR = "_halo_nemotron_h_fused"
_NO_RNG_CKPT_ATTR = "_halo_nemotron_h_no_rng_ckpt"
_IS_RELU2_ATTR = "_halo_nemotron_h_is_relu2"
_INTER_LAYER_CHAIN_STEP1_MIN_FREE_BYTES = 24 * 1024**3
_INTER_LAYER_CHAIN_MIN_FREE_BYTES = 16 * 1024**3
_INTER_LAYER_CHAIN_STEP2_MARGIN_BYTES = 12 * 1024**3
# Interior chaining saves only ~9 ms on 8192x6 while consuming 12.55 GiB (~0.72 ms/GiB); cap at 4 GiB so the freed
# VRAM is reinvested into higher-ROI Mamba-2 lean SSD (7.2 ms/GiB) and MoE up_proj (5.8 ms/GiB) Pass-2 replay.
_INTER_LAYER_CHAIN_MAX_EXTRA_BYTES = 4 * 1024**3
_NEMOTRON_LINEAR_REPLAY_MIN_TOKENS = 1024
_NEMOTRON_GMM_REPLAY_MIN_TOKENS = 1024
_NEMOTRON_RECOMPUTE_DROP_MIN_TOKENS = 8192
_NEMOTRON_RELU2_DROP_MIN_BYTES = 32 << 20
_NEMOTRON_REPLAY_CAP_RATIO = (3, 8)
_MOE_GMM_REPLAY_RESERVE_MARGIN_BYTES = 4 * 1024**3
_NEMOTRON_SUFFIX_COUNTS_ATTR = "_halo_nemotron_suffix_counts"
_LATENT_SKIP_FWD_ATTR = "_halo_nemotron_latent_skip_fwd"
_nemotron_replay_tls = threading.local()
_nemotron_latent_skip_tls = threading.local()
_nemotron_precomp_tls = threading.local()
_nemotron_norm_src_tls = threading.local()
_WARM_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_DIRECT_FLASH_IMPLS = frozenset({"flash_attention_4", "flash_attention_3", "flash_attention_2"})
_INERT_DIRECT_FLASH_KWARGS = frozenset(
    {
        "use_cache",
        "cache_position",
        "position_ids",
        "seq_idx",
        "output_attentions",
        "output_hidden_states",
        "output_router_logits",
        "return_dict",
        "shift_labels",
        "num_items_in_batch",
        "return_token_accuracy",
        "return_predicted_tokens",
        "use_token_scaling",
        "ce_weight",
        "lse_square_scale",
        "label_smoothing",
        "softcap",
        "accum_dtype",
        "chunk_mem_const",
        "ignore_index",
        "logits_to_keep",
    }
)
_SINGLE_DOC_VARLEN_KWARGS = frozenset({"cu_seq_lens_q", "cu_seq_lens_k", "max_length_q", "max_length_k"})
_ALLOWED_DIRECT_FLASH_KWARGS = _INERT_DIRECT_FLASH_KWARGS | _SINGLE_DOC_VARLEN_KWARGS
# The upstream originals, read here before apply_nemotron_h_patches replaces them.
UPSTREAM_MAMBA2_CHUNK_SCAN = nemotron_modeling.mamba2_chunk_scan
UPSTREAM_MAMBA2_SPLIT_CONV1D_SCAN_COMBINED = nemotron_modeling.mamba2_split_conv1d_scan_combined
UPSTREAM_CREATE_RECURRENT_ATTENTION_MASK = nemotron_modeling.create_recurrent_attention_mask
UPSTREAM_MAMBA2_MIXER_INIT = nemotron_modeling.NemotronHMamba2Mixer.__init__
UPSTREAM_MAMBA2_MIXER_FORWARD = nemotron_modeling.NemotronHMamba2Mixer.forward
UPSTREAM_RMS_NORM_GATED_FORWARD = nemotron_modeling.NemotronHRMSNormGated.forward
UPSTREAM_MLP_FORWARD = nemotron_modeling.NemotronHMLP.forward
UPSTREAM_ATTENTION_FORWARD = nemotron_modeling.NemotronHAttention.forward
UPSTREAM_BLOCK_FORWARD = nemotron_modeling.NemotronHBlock.forward
UPSTREAM_MODEL_FORWARD = nemotron_modeling.NemotronHModel.forward
UPSTREAM_RADIO_LAYER_SCALE_INIT = radio_modeling.RadioLayerScale.__init__
# None on a PEFT release without it, which apply_nemotron_h_patches refuses.
UPSTREAM_PEFT_MAMBA_TARGET_CHECK = getattr(peft_tuners_utils, "_check_lora_target_modules_mamba", None)


class _RowLayout(NamedTuple):
    """Every document in row-major order: each row's lengths, and the documents sharing a padded batch, longest
    first."""

    lengths_per_row: tuple[tuple[int, ...], ...]
    batches: tuple[tuple[int, ...], ...]


def _padded_batches(lengths: list[int]) -> tuple[tuple[int, ...], ...]:
    batches: list[list[int]] = []
    tokens = 0
    for index in sorted(range(len(lengths)), key=lengths.__getitem__, reverse=True):
        if batches and lengths[batches[-1][0]] * (len(batches[-1]) + 1) <= _MAX_PADDED_AREA * (
            tokens + lengths[index]
        ):
            batches[-1].append(index)
            tokens += lengths[index]
        else:
            batches.append([index])
            tokens = lengths[index]
    return tuple(tuple(batch) for batch in batches)


def _resolve_row_layout(seq_idx: torch.Tensor) -> _RowLayout:
    batch, length = seq_idx.shape
    per_row: list[list[int]] = [[] for _ in range(batch)]
    for document in row_documents(seq_idx, None, batch, length, seq_idx.device):
        per_row[document.row].append(document.stop - document.start)
    return _RowLayout(
        tuple(tuple(lengths) for lengths in per_row),
        _padded_batches([length for lengths in per_row for length in lengths]),
    )


# Every Mamba layer of a forward and its recompute read one host copy of the row's boundaries.
_row_layout = TensorMemo(_resolve_row_layout)


def _grouped_chunk_scan(hidden_states, dt, A, B, C, chunk_size, D, dt_bias, initial_states, dt_softplus, dt_limit):
    """Upstream's chunk scan, with the state contractions per group, as a group's heads share B and C and upstream
    copies them per head. Letters as upstream's: batch, chunk, l and s positions in a chunk, head, p head_dim, n state;
    g a group and q a head within it. Returns the output and the state past the last chunk."""
    batch, length, heads, head_dim = hidden_states.shape
    groups, state_size = B.shape[2:]
    heads_per_group = heads // groups

    dt = dt + dt_bias.to(dt.dtype)
    if dt_softplus:
        dt = F.softplus(dt)
    dt = torch.clamp(dt, min=dt_limit[0], max=dt_limit[1]).float()

    hidden_states = hidden_states.float()
    pad_size = (chunk_size - length % chunk_size) % chunk_size
    residual = D[..., None] * nemotron_modeling.pad_tensor_by_size(hidden_states, pad_size)

    x, A, B, C = (
        nemotron_modeling.reshape_into_chunks(tensor, pad_size, chunk_size)
        for tensor in (hidden_states * dt[..., None], A.to(hidden_states.dtype) * dt, B.float(), C.float())
    )
    chunks = x.shape[1]
    A = A.permute(0, 3, 1, 2)
    A_cumsum = torch.cumsum(A, dim=-1)

    L = torch.exp(nemotron_modeling.segment_sum(A))
    G = torch.einsum("bclgn,bcsgn->bclsg", C, B)
    M = G.repeat_interleave(heads_per_group, dim=-1) * L.permute(0, 2, 3, 4, 1)
    del G, L
    y_diag = torch.einsum("bclsh,bcshp->bclhp", M, x)
    del M

    decay = torch.exp(A_cumsum[:, :, :, -1:] - A_cumsum).permute(0, 2, 3, 1)[..., None]
    x_decay = (x * decay).reshape(batch, chunks, chunk_size, groups, heads_per_group, head_dim)
    states = torch.einsum("bclgn,bclgqp->bcgqpn", B, x_decay).reshape(batch, chunks, heads, head_dim, state_size)
    del x_decay

    previous = (
        torch.zeros_like(states[:, :1])
        if initial_states is None
        else initial_states[:, None].to(dtype=states.dtype, device=states.device)
    )
    decay_chunk = nemotron_modeling.segment_sum(F.pad(A_cumsum[:, :, :, -1], (1, 0)))
    joined = torch.cat([previous, states], dim=1)
    new_states = torch.einsum("bzch,bzhpn->bchpn", torch.exp(decay_chunk).transpose(1, 3), joined)
    states, final_state = new_states[:, :-1], new_states[:, -1]

    grouped_states = states.reshape(batch, chunks, groups, heads_per_group, head_dim, state_size)
    y_off = (
        torch.einsum("bclgn,bcgqpn->bclgqp", C, grouped_states).reshape(batch, chunks, chunk_size, heads, head_dim)
        * torch.exp(A_cumsum).permute(0, 2, 3, 1)[..., None]
    )

    output = (y_diag + y_off).reshape(batch, -1, heads, head_dim) + residual
    return (output[:, :length] if pad_size > 0 else output), final_state


def _split_documents(tensor: torch.Tensor, lengths_per_row: tuple[tuple[int, ...], ...]) -> list[torch.Tensor]:
    """One split per row, as one slice per document would zero-fill the whole row per document in the backward."""
    return [
        piece for row, lengths in zip(tensor.unbind(0), lengths_per_row, strict=True) for piece in row.split(lengths)
    ]


def _padded_stack(pieces: list[torch.Tensor]) -> torch.Tensor:
    longest = pieces[0].shape[0]
    return torch.stack(
        [
            piece
            if piece.shape[0] == longest
            else F.pad(piece, (0, 0) * (piece.dim() - 1) + (0, longest - piece.shape[0]))
            for piece in pieces
        ]
    )


def _scan_documents(layout: _RowLayout, hidden_states, dt, A, B, C, **scan_arguments) -> torch.Tensor:
    """Each document alone from a zero state, chunks counted from its first token, whichever row and batch it takes."""
    pieces = [_split_documents(tensor, layout.lengths_per_row) for tensor in (hidden_states, dt, B, C)]
    lengths = [length for row in layout.lengths_per_row for length in row]
    outputs: list[torch.Tensor | None] = [None] * len(lengths)
    for batch in layout.batches:
        hidden_batch, dt_batch, b_batch, c_batch = (_padded_stack([part[i] for i in batch]) for part in pieces)
        scanned, _ = _grouped_chunk_scan(hidden_batch, dt_batch, A, b_batch, c_batch, **scan_arguments)
        for index, row in zip(batch, scanned.unbind(0), strict=True):
            outputs[index] = row[: lengths[index]]
    return torch.cat(outputs).reshape(hidden_states.shape)


@functools.wraps(nemotron_modeling.mamba2_chunk_scan)
def _document_chunk_scan(
    hidden_states,
    dt,
    A,
    B,
    C,
    chunk_size,
    D,
    dt_bias,
    initial_states,
    dt_softplus,
    dt_limit,
    return_final_states,
    seq_idx=None,
    **_kwargs,
):
    """Autocast off, as it would run the state contractions of this fp32 body in bf16."""
    scan_arguments = {
        "chunk_size": chunk_size,
        "D": D,
        "dt_bias": dt_bias,
        "dt_softplus": dt_softplus,
        "dt_limit": dt_limit,
    }
    with torch.autocast(hidden_states.device.type, enabled=False):
        if is_mamba2_ssd_supported(
            hidden_states,
            dt,
            A,
            B,
            C,
            chunk_size,
            D=D,
            dt_bias=dt_bias,
            initial_states=initial_states,
            seq_idx=seq_idx,
        ):
            if seq_idx is not None and (initial_states is not None or return_final_states):
                layout = _row_layout(seq_idx)
                if sum(map(len, layout.lengths_per_row)) > hidden_states.shape[0]:
                    raise ValueError(
                        "A row holding several documents has no one state to carry through a cache; seq_idx marks "
                        "training rows, which take none."
                    )
            return mamba2_chunk_scan_ssd(
                hidden_states,
                dt,
                A,
                B,
                C,
                chunk_size=chunk_size,
                D=D,
                dt_bias=dt_bias,
                initial_states=initial_states,
                dt_softplus=dt_softplus,
                dt_limit=dt_limit,
                return_final_states=return_final_states,
                seq_idx=seq_idx,
            )
        layout = None if seq_idx is None else _row_layout(seq_idx)
        if layout is not None and sum(map(len, layout.lengths_per_row)) > hidden_states.shape[0]:
            if initial_states is not None or return_final_states:
                raise ValueError(
                    "A row holding several documents has no one state to carry through a cache; seq_idx marks "
                    "training rows, which take none."
                )
            return _scan_documents(layout, hidden_states, dt, A, B, C, initial_states=None, **scan_arguments)
        output, final_state = _grouped_chunk_scan(
            hidden_states, dt, A, B, C, initial_states=initial_states, **scan_arguments
        )
    return (output, final_state) if return_final_states else output


def _no_fused_scan(*_args, **_kwargs) -> None:
    """The mixer's own path, so the fused kernel a later ``mamba-ssm`` install would select cannot read ``in_proj`` and
    ``out_proj`` past their adapters, or refuse ``seq_idx``."""
    return None


class _CausalConv1dMamba2Core(torch.autograd.Function):
    """Fused autograd core over ``projected_states`` -> ``causal_conv1d + silu`` -> ``mamba2_ssd`` ->
    ``grouped_gated_rmsnorm``. Keeps ``in_proj`` and ``out_proj`` outside for LoRA while writing ``dgate``, ``dxbc``
    and ``ddt`` directly into one contiguous ``d_proj`` buffer without ``SplitWithSizesBackward0``."""

    @staticmethod
    def forward(
        ctx,
        projected_states: torch.Tensor,
        conv_weight: torch.Tensor,
        conv_bias: torch.Tensor | None,
        A_log: torch.Tensor,
        D: torch.Tensor | None,
        dt_bias: torch.Tensor | None,
        norm_weight: torch.Tensor,
        seq_idx: torch.Tensor | None,
        gate_dim: int,
        conv_dim: int,
        nheads: int,
        headdim: int,
        ngroups: int,
        dstate: int,
        chunk_size: int,
        dt_limit: tuple[float, float],
        group_size: int,
        norm_eps: float,
        activation: str | None,
    ) -> torch.Tensor:
        if projected_states.stride(-1) != 1:
            projected_states = projected_states.contiguous()
        batch, seqlen, proj_dim = projected_states.shape
        gate = projected_states[:, :, :gate_dim]
        xbc_in = projected_states[:, :, gate_dim : gate_dim + conv_dim]
        dt_in = projected_states[:, :, gate_dim + conv_dim :]

        xbc_post = causal_conv1d_fwd(xbc_in, conv_weight.squeeze(1), conv_bias, seq_idx, activation=activation)
        hp = nheads * headdim
        gn = ngroups * dstate
        x = xbc_post[:, :, :hp].view(batch, seqlen, nheads, headdim)
        B = xbc_post[:, :, hp : hp + gn].view(batch, seqlen, ngroups, dstate)
        C = xbc_post[:, :, hp + gn :].view(batch, seqlen, ngroups, dstate)
        scan_out, _, ssd_saved = mamba2_ssd_forward(
            x, dt_in, A_log, B, C, chunk_size, D, dt_bias, None, True, dt_limit, seq_idx, False, a_is_log=True
        )
        scan_out_flat = scan_out.view(batch, seqlen, gate_dim)
        norm_out, scan_out_2d, gate_s, norm_w_c, rstd = grouped_gated_rmsnorm_fwd(
            scan_out_flat, gate, norm_weight, group_size, norm_eps, save_rstd=True
        )
        ctx.save_for_backward(gate_s, xbc_in, scan_out_2d, rstd, conv_weight, conv_bias, norm_w_c, *ssd_saved)
        ctx.gate_dim = gate_dim
        ctx.conv_dim = conv_dim
        ctx.proj_dim = proj_dim
        ctx.proj_dtype = projected_states.dtype
        ctx.chunk_size = chunk_size
        ctx.dt_limit = dt_limit
        ctx.group_size = group_size
        ctx.activation = activation
        ctx.nheads = nheads
        ctx.headdim = headdim
        ctx.A_log_dtype = A_log.dtype
        ctx.D_dtype = D.dtype if D is not None else None
        ctx.dt_bias_dtype = dt_bias.dtype if dt_bias is not None else None
        return norm_out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        saved = ctx.saved_tensors
        gate_s, xbc_in, scan_out_2d, rstd, conv_weight, conv_bias, norm_w_c = saved[:7]
        ssd_saved = saved[7:]
        batch, seqlen = grad_output.shape[0], grad_output.shape[1]
        gate_dim, conv_dim, proj_dim = ctx.gate_dim, ctx.conv_dim, ctx.proj_dim

        d_proj = torch.empty((batch, seqlen, proj_dim), device=scan_out_2d.device, dtype=ctx.proj_dtype)
        dgate_view = d_proj[:, :, :gate_dim]
        dxbc_in_view = d_proj[:, :, gate_dim : gate_dim + conv_dim]
        ddt_view = d_proj[:, :, gate_dim + conv_dim :]

        dscan_flat, _, dnorm_w = grouped_gated_rmsnorm_bwd(
            grad_output,
            scan_out_2d,
            gate_s,
            norm_w_c,
            rstd,
            ctx.group_size,
            needs_dw=ctx.needs_input_grad[6],
            dgate_out=dgate_view,
        )
        dxbc_post, _, dA_log, dD, ddt_bias, _ = mamba2_ssd_backward(
            dscan_flat.view(batch, seqlen, ctx.nheads, ctx.headdim),
            None,
            ssd_saved,
            ctx.chunk_size,
            True,
            ctx.dt_limit,
            False,
            None,
            ctx.A_log_dtype,
            ctx.D_dtype,
            ctx.dt_bias_dtype,
            packed_dxbc=True,
            ddt_out=ddt_view,
            a_is_log=True,
            needs_dA=ctx.needs_input_grad[3],
            needs_dD=ctx.needs_input_grad[4],
            needs_ddt_bias=ctx.needs_input_grad[5],
        )
        del dscan_flat
        seq_c = ssd_saved[7]
        _, dconv_w2d, dconv_b = causal_conv1d_bwd(
            dxbc_post,
            xbc_in,
            conv_weight.squeeze(1),
            conv_bias,
            seq_c,
            activation=ctx.activation,
            needs_dw=ctx.needs_input_grad[1],
            needs_db=conv_bias is not None and ctx.needs_input_grad[2],
            dx_out=dxbc_in_view,
        )
        dconv_w = dconv_w2d.unsqueeze(1) if dconv_w2d is not None else None
        return (
            d_proj if ctx.needs_input_grad[0] else None,
            dconv_w,
            dconv_b,
            dA_log if ctx.needs_input_grad[3] else None,
            dD if ctx.needs_input_grad[4] else None,
            ddt_bias if ctx.needs_input_grad[5] else None,
            dnorm_w,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


class _CausalConv1dMamba2CoreReplay(_CausalConv1dMamba2Core):
    """Pass-2 recompute replay reusing Pass-1 Mamba-2 core intermediates while binding live Pass-2 weights."""

    @staticmethod
    def forward(
        ctx,
        projected_states: torch.Tensor,
        conv_weight: torch.Tensor,
        conv_bias: torch.Tensor | None,
        A_log: torch.Tensor,
        D: torch.Tensor | None,
        dt_bias: torch.Tensor | None,
        norm_weight: torch.Tensor,
        seq_idx: torch.Tensor | None,
        gate_dim: int,
        conv_dim: int,
        nheads: int,
        headdim: int,
        ngroups: int,
        dstate: int,
        chunk_size: int,
        dt_limit: tuple[float, float],
        group_size: int,
        norm_eps: float,
        activation: str | None,
        saved_xbc_post: torch.Tensor,
        saved_dt_out: torch.Tensor,
        saved_dA_cs: torch.Tensor,
        saved_prev_states: torch.Tensor,
        saved_CB: torch.Tensor,
        saved_scan_out_2d: torch.Tensor,
        saved_rstd: torch.Tensor,
        saved_norm_out: torch.Tensor,
    ) -> torch.Tensor:
        if projected_states.stride(-1) != 1:
            projected_states = projected_states.contiguous()
        batch, seqlen, proj_dim = projected_states.shape
        gate = projected_states[:, :, :gate_dim]
        xbc_in = projected_states[:, :, gate_dim : gate_dim + conv_dim]
        dt_in = projected_states[:, :, gate_dim + conv_dim :]
        hp = nheads * headdim
        gn = ngroups * dstate
        x = saved_xbc_post[:, :, :hp].view(batch, seqlen, nheads, headdim)
        B = saved_xbc_post[:, :, hp : hp + gn].view(batch, seqlen, ngroups, dstate)
        C = saved_xbc_post[:, :, hp + gn :].view(batch, seqlen, ngroups, dstate)
        A_c = A_log.contiguous()
        D_c = D.contiguous() if D is not None else None
        dt_bias_c = dt_bias.contiguous() if dt_bias is not None else None
        seq_c = (
            (
                seq_idx
                if (seq_idx.device == x.device and seq_idx.dtype == torch.int32 and seq_idx.is_contiguous())
                else seq_idx.to(device=x.device, dtype=torch.int32).contiguous()
            )
            if seq_idx is not None
            else None
        )
        ssd_saved = (
            x,
            dt_in,
            A_c,
            B,
            C,
            D_c,
            dt_bias_c,
            seq_c,
            saved_dt_out,
            saved_dA_cs,
            saved_prev_states,
            saved_CB,
        )
        norm_w_c = norm_weight.contiguous()
        ctx.save_for_backward(
            gate, xbc_in, saved_scan_out_2d, saved_rstd, conv_weight, conv_bias, norm_w_c, *ssd_saved
        )
        ctx.gate_dim = gate_dim
        ctx.conv_dim = conv_dim
        ctx.proj_dim = proj_dim
        ctx.proj_dtype = projected_states.dtype
        ctx.chunk_size = chunk_size
        ctx.dt_limit = dt_limit
        ctx.group_size = group_size
        ctx.activation = activation
        ctx.nheads = nheads
        ctx.headdim = headdim
        ctx.A_log_dtype = A_log.dtype
        ctx.D_dtype = D.dtype if D is not None else None
        ctx.dt_bias_dtype = dt_bias.dtype if dt_bias is not None else None
        out = saved_norm_out.detach()
        return out.view_as(out)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        grads = _CausalConv1dMamba2Core.backward(ctx, grad_output)
        return (*grads, None, None, None, None, None, None, None, None)


class _CausalConv1dMamba2CoreLeanOutProj(torch.autograd.Function):
    """Uncheckpointed Mamba-2 core fused with bias-free ``out_proj`` (plain or frozen-base LoRA): drops ``xbc_post``,
    ``CB``, and ``out_proj``'s saved ``norm_out`` (-1.125 GiB/layer at 49k), recomputing ``norm_out`` inside
    ``grouped_gated_rmsnorm_bwd`` with zero extra HBM loads and recomputing ``xbc_post`` + ``CB`` in backward."""

    @staticmethod
    def forward(
        ctx,
        projected_states: torch.Tensor,
        conv_weight: torch.Tensor,
        conv_bias: torch.Tensor | None,
        A_log: torch.Tensor,
        D: torch.Tensor | None,
        dt_bias: torch.Tensor | None,
        norm_weight: torch.Tensor,
        out_w: torch.Tensor,
        lora_a: torch.Tensor | None,
        lora_b: torch.Tensor | None,
        seq_idx: torch.Tensor | None,
        gate_dim: int,
        conv_dim: int,
        nheads: int,
        headdim: int,
        ngroups: int,
        dstate: int,
        chunk_size: int,
        dt_limit: tuple[float, float],
        group_size: int,
        norm_eps: float,
        activation: str,
        lora_scaling: float,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        if projected_states.stride(-1) != 1:
            projected_states = projected_states.contiguous()
        batch, seqlen, proj_dim = projected_states.shape
        gate = projected_states[:, :, :gate_dim]
        xbc_in = projected_states[:, :, gate_dim : gate_dim + conv_dim]
        dt_in = projected_states[:, :, gate_dim + conv_dim :]

        xbc_post = causal_conv1d_fwd(xbc_in, conv_weight.squeeze(1), conv_bias, seq_idx, activation=activation)
        hp = nheads * headdim
        gn = ngroups * dstate
        x = xbc_post[:, :, :hp].view(batch, seqlen, nheads, headdim)
        B = xbc_post[:, :, hp : hp + gn].view(batch, seqlen, ngroups, dstate)
        C = xbc_post[:, :, hp + gn :].view(batch, seqlen, ngroups, dstate)

        scan_out, _, ssd_saved = mamba2_ssd_forward(
            x,
            dt_in,
            A_log,
            B,
            C,
            chunk_size,
            D,
            dt_bias,
            None,
            dt_softplus=True,
            dt_limit=dt_limit,
            seq_idx=seq_idx,
            return_final_states=False,
            a_is_log=True,
        )
        del x, B, C, xbc_post
        scan_out_flat = scan_out.view(batch, seqlen, gate_dim)
        norm_out, scan_out_2d, gate_s, norm_w_c, rstd = grouped_gated_rmsnorm_fwd(
            scan_out_flat, gate, norm_weight, group_size, norm_eps, save_rstd=True
        )
        del scan_out, scan_out_flat

        lora_h: torch.Tensor | None = None
        with torch.autocast("cuda", enabled=False):
            if lora_a is not None and lora_b is not None:
                out, h_full = _run_fused_lora_linear_fwd(norm_out, out_w, lora_a, lora_b, lora_scaling, out_dtype)
                if ctx.needs_input_grad[9]:
                    lora_h = h_full
            else:
                norm_2d = norm_out.reshape(-1, gate_dim)
                if norm_2d.dtype != out_dtype:
                    norm_2d = norm_2d.to(out_dtype)
                w_c = out_w if out_w.dtype == out_dtype else out_w.to(out_dtype)
                out = torch.mm(norm_2d, w_c.t()).view(batch, seqlen, out_w.shape[0])
        del norm_out

        # Drop xbc_post (x, B, C) and CB from ssd_saved; keep only the compact SSD metadata/states.
        _, s_dt_in, s_A, _, _, s_D, s_dt_bias, s_seq, s_dt_out, s_dA_cs, s_prev, _ = ssd_saved
        del ssd_saved
        ctx.save_for_backward(
            gate_s,
            xbc_in,
            scan_out_2d,
            rstd,
            conv_weight,
            conv_bias,
            norm_w_c,
            s_dt_in,
            s_A,
            s_D,
            s_dt_bias,
            s_seq,
            s_dt_out,
            s_dA_cs,
            s_prev,
            out_w,
            lora_a,
            lora_b,
            lora_h,
        )
        ctx.gate_dim = gate_dim
        ctx.conv_dim = conv_dim
        ctx.proj_dim = proj_dim
        ctx.proj_dtype = projected_states.dtype
        ctx.chunk_size = chunk_size
        ctx.dt_limit = dt_limit
        ctx.group_size = group_size
        ctx.activation = activation
        ctx.nheads = nheads
        ctx.headdim = headdim
        ctx.ngroups = ngroups
        ctx.dstate = dstate
        ctx.A_log_dtype = A_log.dtype
        ctx.D_dtype = D.dtype if D is not None else None
        ctx.dt_bias_dtype = dt_bias.dtype if dt_bias is not None else None
        ctx.lora_scaling = lora_scaling
        ctx.out_dtype = out_dtype
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        (
            gate_s,
            xbc_in,
            scan_out_2d,
            rstd,
            conv_weight,
            conv_bias,
            norm_w_c,
            dt_in,
            A_c,
            D_c,
            dt_bias_c,
            seq_c,
            saved_dt_out,
            saved_dA_cs,
            saved_prev_states,
            out_w,
            lora_a,
            lora_b,
            lora_h,
        ) = ctx.saved_tensors
        batch, seqlen = grad_output.shape[0], grad_output.shape[1]
        gate_dim, conv_dim, proj_dim = ctx.gate_dim, ctx.conv_dim, ctx.proj_dim
        out_dtype = ctx.out_dtype
        is_lora = lora_a is not None and lora_b is not None
        need_out_w = (not is_lora) and ctx.needs_input_grad[7]
        need_lora_a = is_lora and ctx.needs_input_grad[8]
        need_lora_b = is_lora and ctx.needs_input_grad[9]

        grad_out_w = None
        grad_lora_a = None
        grad_lora_b = None
        dh = None
        with torch.autocast("cuda", enabled=False):
            dy_2d = grad_output.reshape(-1, grad_output.shape[-1])
            if dy_2d.dtype != out_dtype:
                dy_2d = dy_2d.to(out_dtype)
            if not dy_2d.is_contiguous():
                dy_2d = dy_2d.contiguous()
            w_c = out_w if out_w.dtype == out_dtype else out_w.to(out_dtype)
            if is_lora:
                if need_lora_b and lora_h is not None:
                    if ctx.lora_scaling == 1.0:
                        grad_lora_b = _mm_out_dtype(dy_2d.t(), lora_h, lora_b.dtype)
                    else:
                        gb = _scaled_mm(dy_2d.t(), lora_h, ctx.lora_scaling)
                        grad_lora_b = gb if gb.dtype == lora_b.dtype else gb.to(lora_b.dtype)
                b_c = lora_b if lora_b.dtype == out_dtype else lora_b.to(out_dtype)
                a_c = lora_a if lora_a.dtype == out_dtype else lora_a.to(out_dtype)
                dh = _scaled_mm(dy_2d, b_c, ctx.lora_scaling)
                if dy_2d.shape[0] >= _LORA_FIRST_MIN_ROWS:
                    dnorm_2d = torch.mm(dh, a_c)
                    dnorm_2d.addmm_(dy_2d, w_c)
                else:
                    dnorm_2d = torch.mm(dy_2d, w_c)
                    dnorm_2d.addmm_(dh, a_c)
            else:
                dnorm_2d = torch.mm(dy_2d, w_c)
            dnorm_out = dnorm_2d.view(batch, seqlen, gate_dim)

        d_proj = torch.empty((batch, seqlen, proj_dim), device=scan_out_2d.device, dtype=ctx.proj_dtype)
        dgate_view = d_proj[:, :, :gate_dim]
        dxbc_in_view = d_proj[:, :, gate_dim : gate_dim + conv_dim]
        ddt_view = d_proj[:, :, gate_dim + conv_dim :]

        need_norm_out = need_out_w or need_lora_a
        norm_out_buf = dnorm_2d if need_norm_out else None
        dscan_flat, _, dnorm_w = grouped_gated_rmsnorm_bwd(
            dnorm_out,
            scan_out_2d,
            gate_s,
            norm_w_c,
            rstd,
            ctx.group_size,
            needs_dw=ctx.needs_input_grad[6],
            dgate_out=dgate_view,
            norm_out_buf=norm_out_buf,
        )
        del dnorm_out
        if norm_out_buf is not None:
            with torch.autocast("cuda", enabled=False):
                if need_out_w:
                    grad_out_w = _mm_out_dtype(dy_2d.t(), norm_out_buf, out_w.dtype)
                elif need_lora_a and dh is not None:
                    grad_lora_a = _mm_out_dtype(dh.t(), norm_out_buf, lora_a.dtype)
            del norm_out_buf
        del dnorm_2d, dy_2d, dh

        conv_w2d = conv_weight.squeeze(1)
        xbc_post = causal_conv1d_fwd(xbc_in, conv_w2d, conv_bias, seq_c, activation=ctx.activation)
        hp = ctx.nheads * ctx.headdim
        gn = ctx.ngroups * ctx.dstate
        x = xbc_post[:, :, :hp].view(batch, seqlen, ctx.nheads, ctx.headdim)
        B = xbc_post[:, :, hp : hp + gn].view(batch, seqlen, ctx.ngroups, ctx.dstate)
        C = xbc_post[:, :, hp + gn :].view(batch, seqlen, ctx.ngroups, ctx.dstate)
        CB = mamba2_ssd_cb_forward(C, B, ctx.chunk_size)
        ssd_saved = (x, dt_in, A_c, B, C, D_c, dt_bias_c, seq_c, saved_dt_out, saved_dA_cs, saved_prev_states, CB)
        dxbc_post, _, dA_log, dD, ddt_bias, _ = mamba2_ssd_backward(
            dscan_flat.view(batch, seqlen, ctx.nheads, ctx.headdim),
            None,
            ssd_saved,
            ctx.chunk_size,
            True,
            ctx.dt_limit,
            False,
            None,
            ctx.A_log_dtype,
            ctx.D_dtype,
            ctx.dt_bias_dtype,
            packed_dxbc=True,
            ddt_out=ddt_view,
            a_is_log=True,
            needs_dA=ctx.needs_input_grad[3],
            needs_dD=ctx.needs_input_grad[4],
            needs_ddt_bias=ctx.needs_input_grad[5],
        )
        del dscan_flat, ssd_saved, CB, x, B, C, xbc_post
        _, dconv_w2d, dconv_b = causal_conv1d_bwd(
            dxbc_post,
            xbc_in,
            conv_w2d,
            conv_bias,
            seq_c,
            activation=ctx.activation,
            needs_dw=ctx.needs_input_grad[1],
            needs_db=conv_bias is not None and ctx.needs_input_grad[2],
            dx_out=dxbc_in_view,
        )
        dconv_w = dconv_w2d.unsqueeze(1) if dconv_w2d is not None else None
        return (
            d_proj if ctx.needs_input_grad[0] else None,
            dconv_w,
            dconv_b,
            dA_log if ctx.needs_input_grad[3] else None,
            dD if ctx.needs_input_grad[4] else None,
            ddt_bias if ctx.needs_input_grad[5] else None,
            dnorm_w,
            grad_out_w,
            grad_lora_a,
            grad_lora_b,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


class _CausalConv1dMamba2CoreLeanReplay(torch.autograd.Function):
    """Lean Pass-2 Mamba-2 replay (-59% stash VRAM vs full): stashes only ``(dt_out, dA_cs, prev_states, scan_out_2d)``,
    recomputing cheap ``grouped_gated_rmsnorm_fwd`` in Pass-2 and ``causal_conv1d_fwd + CB`` in backward."""

    @staticmethod
    def forward(
        ctx,
        projected_states: torch.Tensor,
        conv_weight: torch.Tensor,
        conv_bias: torch.Tensor | None,
        A_log: torch.Tensor,
        D: torch.Tensor | None,
        dt_bias: torch.Tensor | None,
        norm_weight: torch.Tensor,
        seq_idx: torch.Tensor | None,
        gate_dim: int,
        conv_dim: int,
        nheads: int,
        headdim: int,
        ngroups: int,
        dstate: int,
        chunk_size: int,
        dt_limit: tuple[float, float],
        group_size: int,
        norm_eps: float,
        activation: str | None,
        saved_dt_out: torch.Tensor,
        saved_dA_cs: torch.Tensor,
        saved_prev_states: torch.Tensor,
        saved_scan_out_2d: torch.Tensor,
    ) -> torch.Tensor:
        if projected_states.stride(-1) != 1:
            projected_states = projected_states.contiguous()
        batch, seqlen, proj_dim = projected_states.shape
        gate = projected_states[:, :, :gate_dim]
        xbc_in = projected_states[:, :, gate_dim : gate_dim + conv_dim]
        dt_in = projected_states[:, :, gate_dim + conv_dim :]
        norm_out, scan_out_2d, gate_s, norm_w_c, rstd = grouped_gated_rmsnorm_fwd(
            saved_scan_out_2d.view(batch, seqlen, gate_dim),
            gate,
            norm_weight,
            group_size,
            norm_eps,
            save_rstd=True,
        )
        A_c = A_log if A_log.is_contiguous() else A_log.contiguous()
        D_c = (D if D.is_contiguous() else D.contiguous()) if D is not None else None
        dt_bias_c = (dt_bias if dt_bias.is_contiguous() else dt_bias.contiguous()) if dt_bias is not None else None
        seq_c = (
            (
                seq_idx
                if (
                    seq_idx.device == projected_states.device
                    and seq_idx.dtype == torch.int32
                    and seq_idx.is_contiguous()
                )
                else seq_idx.to(device=projected_states.device, dtype=torch.int32).contiguous()
            )
            if seq_idx is not None
            else None
        )
        ctx.save_for_backward(
            gate_s,
            xbc_in,
            scan_out_2d,
            rstd,
            conv_weight,
            conv_bias,
            norm_w_c,
            dt_in,
            A_c,
            D_c,
            dt_bias_c,
            seq_c,
            saved_dt_out,
            saved_dA_cs,
            saved_prev_states,
        )
        ctx.gate_dim = gate_dim
        ctx.conv_dim = conv_dim
        ctx.proj_dim = proj_dim
        ctx.proj_dtype = projected_states.dtype
        ctx.chunk_size = chunk_size
        ctx.dt_limit = dt_limit
        ctx.group_size = group_size
        ctx.activation = activation
        ctx.nheads = nheads
        ctx.headdim = headdim
        ctx.ngroups = ngroups
        ctx.dstate = dstate
        ctx.A_log_dtype = A_log.dtype
        ctx.D_dtype = D.dtype if D is not None else None
        ctx.dt_bias_dtype = dt_bias.dtype if dt_bias is not None else None
        return norm_out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        (
            gate_s,
            xbc_in,
            scan_out_2d,
            rstd,
            conv_weight,
            conv_bias,
            norm_w_c,
            dt_in,
            A_c,
            D_c,
            dt_bias_c,
            seq_c,
            saved_dt_out,
            saved_dA_cs,
            saved_prev_states,
        ) = ctx.saved_tensors
        batch, seqlen = grad_output.shape[0], grad_output.shape[1]
        gate_dim, conv_dim, proj_dim = ctx.gate_dim, ctx.conv_dim, ctx.proj_dim

        d_proj = torch.empty((batch, seqlen, proj_dim), device=scan_out_2d.device, dtype=ctx.proj_dtype)
        dgate_view = d_proj[:, :, :gate_dim]
        dxbc_in_view = d_proj[:, :, gate_dim : gate_dim + conv_dim]
        ddt_view = d_proj[:, :, gate_dim + conv_dim :]

        dscan_flat, _, dnorm_w = grouped_gated_rmsnorm_bwd(
            grad_output,
            scan_out_2d,
            gate_s,
            norm_w_c,
            rstd,
            ctx.group_size,
            needs_dw=ctx.needs_input_grad[6],
            dgate_out=dgate_view,
        )
        conv_w2d = conv_weight.squeeze(1)
        xbc_post = causal_conv1d_fwd(xbc_in, conv_w2d, conv_bias, seq_c, activation=ctx.activation)
        hp = ctx.nheads * ctx.headdim
        gn = ctx.ngroups * ctx.dstate
        x = xbc_post[:, :, :hp].view(batch, seqlen, ctx.nheads, ctx.headdim)
        B = xbc_post[:, :, hp : hp + gn].view(batch, seqlen, ctx.ngroups, ctx.dstate)
        C = xbc_post[:, :, hp + gn :].view(batch, seqlen, ctx.ngroups, ctx.dstate)
        CB = mamba2_ssd_cb_forward(C, B, ctx.chunk_size)
        ssd_saved = (x, dt_in, A_c, B, C, D_c, dt_bias_c, seq_c, saved_dt_out, saved_dA_cs, saved_prev_states, CB)
        dxbc_post, _, dA_log, dD, ddt_bias, _ = mamba2_ssd_backward(
            dscan_flat.view(batch, seqlen, ctx.nheads, ctx.headdim),
            None,
            ssd_saved,
            ctx.chunk_size,
            True,
            ctx.dt_limit,
            False,
            None,
            ctx.A_log_dtype,
            ctx.D_dtype,
            ctx.dt_bias_dtype,
            packed_dxbc=True,
            ddt_out=ddt_view,
            a_is_log=True,
            needs_dA=ctx.needs_input_grad[3],
            needs_dD=ctx.needs_input_grad[4],
            needs_ddt_bias=ctx.needs_input_grad[5],
        )
        del dscan_flat, ssd_saved, CB, x, B, C, xbc_post
        _, dconv_w2d, dconv_b = causal_conv1d_bwd(
            dxbc_post,
            xbc_in,
            conv_w2d,
            conv_bias,
            seq_c,
            activation=ctx.activation,
            needs_dw=ctx.needs_input_grad[1],
            needs_db=conv_bias is not None and ctx.needs_input_grad[2],
            dx_out=dxbc_in_view,
        )
        dconv_w = dconv_w2d.unsqueeze(1) if dconv_w2d is not None else None
        return (
            d_proj if ctx.needs_input_grad[0] else None,
            dconv_w,
            dconv_b,
            dA_log if ctx.needs_input_grad[3] else None,
            dD if ctx.needs_input_grad[4] else None,
            ddt_bias if ctx.needs_input_grad[5] else None,
            dnorm_w,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


class _CausalConv1dMamba2CoreLeanReplaySkipOutProj(torch.autograd.Function):
    """Zero-kernel Pass-2 Mamba-2 lean replay fused with skipped plain ``out_proj``: reuses Pass-1
    ``(dt_out, dA_cs, prev_states, scan_out_2d, rstd)`` and delegates backward to
    :class:`_CausalConv1dMamba2CoreLeanOutProj` (in-place ``norm_out`` emission, zero Pass-2 forward work)."""

    @staticmethod
    def forward(
        ctx,
        projected_states: torch.Tensor,
        conv_weight: torch.Tensor,
        conv_bias: torch.Tensor | None,
        A_log: torch.Tensor,
        D: torch.Tensor | None,
        dt_bias: torch.Tensor | None,
        norm_weight: torch.Tensor,
        out_w: torch.Tensor,
        seq_idx: torch.Tensor | None,
        gate_dim: int,
        conv_dim: int,
        nheads: int,
        headdim: int,
        ngroups: int,
        dstate: int,
        chunk_size: int,
        dt_limit: tuple[float, float],
        group_size: int,
        activation: str,
        out_dtype: torch.dtype,
        saved_dt_out: torch.Tensor,
        saved_dA_cs: torch.Tensor,
        saved_prev_states: torch.Tensor,
        saved_scan_out_2d: torch.Tensor,
        saved_rstd: torch.Tensor,
    ) -> torch.Tensor:
        if projected_states.stride(-1) != 1:
            projected_states = projected_states.contiguous()
        batch, seqlen, proj_dim = projected_states.shape
        gate_s = projected_states[:, :, :gate_dim]
        xbc_in = projected_states[:, :, gate_dim : gate_dim + conv_dim]
        dt_in = projected_states[:, :, gate_dim + conv_dim :]
        norm_w_c = norm_weight if norm_weight.is_contiguous() else norm_weight.contiguous()
        A_c = A_log if A_log.is_contiguous() else A_log.contiguous()
        D_c = (D if D.is_contiguous() else D.contiguous()) if D is not None else None
        dt_bias_c = (dt_bias if dt_bias.is_contiguous() else dt_bias.contiguous()) if dt_bias is not None else None
        seq_c = (
            (
                seq_idx
                if (
                    seq_idx.device == projected_states.device
                    and seq_idx.dtype == torch.int32
                    and seq_idx.is_contiguous()
                )
                else seq_idx.to(device=projected_states.device, dtype=torch.int32).contiguous()
            )
            if seq_idx is not None
            else None
        )
        ctx.save_for_backward(
            gate_s,
            xbc_in,
            saved_scan_out_2d.detach(),
            saved_rstd.detach(),
            conv_weight,
            conv_bias,
            norm_w_c,
            dt_in,
            A_c,
            D_c,
            dt_bias_c,
            seq_c,
            saved_dt_out.detach(),
            saved_dA_cs.detach(),
            saved_prev_states.detach(),
            out_w,
            None,
            None,
            None,
        )
        ctx.gate_dim = gate_dim
        ctx.conv_dim = conv_dim
        ctx.proj_dim = proj_dim
        ctx.proj_dtype = projected_states.dtype
        ctx.chunk_size = chunk_size
        ctx.dt_limit = dt_limit
        ctx.group_size = group_size
        ctx.activation = activation
        ctx.nheads = nheads
        ctx.headdim = headdim
        ctx.ngroups = ngroups
        ctx.dstate = dstate
        ctx.A_log_dtype = A_log.dtype
        ctx.D_dtype = D.dtype if D is not None else None
        ctx.dt_bias_dtype = dt_bias.dtype if dt_bias is not None else None
        ctx.lora_scaling = 0.0
        ctx.out_dtype = out_dtype
        return projected_states.new_empty(1, dtype=out_dtype).expand(batch, seqlen, out_w.shape[0])

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        grads = _CausalConv1dMamba2CoreLeanOutProj.backward(ctx, grad_output)
        # Map LeanOutProj's (d_proj..dnorm_w, grad_out_w, None, None, ...) onto our 25 inputs.
        return (*grads[:8], *((None,) * 17))


_MAMBA2_REPLAY_MIN_TOKENS = 1024


def _reserve_nemotron_replay_bytes(device: torch.device, extra_bytes: int, *, reserve_margin_bytes: int = 0):
    return reserve_recompute_replay_bytes(
        device,
        extra_bytes,
        reserve_margin_bytes=reserve_margin_bytes,
        max_cap_ratio=_NEMOTRON_REPLAY_CAP_RATIO,
    )


def _mamba2_core_lean_replay_bytes(
    batch: int,
    seqlen: int,
    nheads: int,
    headdim: int,
    dstate: int,
    chunk_size: int,
    group_size: int,
    dtype: torch.dtype,
) -> int:
    elem = dtype.itemsize
    nchunks = (seqlen + chunk_size - 1) // chunk_size
    n_groups_norm = (nheads * headdim) // group_size
    dt_da_b = 2 * batch * nheads * nchunks * chunk_size * (8 if dtype == torch.float32 else 4)
    prev_b = batch * nchunks * nheads * headdim * dstate * elem
    scan_b = batch * seqlen * (nheads * headdim) * elem
    rstd_b = batch * seqlen * n_groups_norm * 4
    return dt_da_b + prev_b + scan_b + rstd_b


def _mamba2_core_replay_bytes(
    batch: int,
    seqlen: int,
    conv_dim: int,
    nheads: int,
    headdim: int,
    ngroups: int,
    dstate: int,
    chunk_size: int,
    group_size: int,
    dtype: torch.dtype,
) -> int:
    elem = dtype.itemsize
    nchunks = (seqlen + chunk_size - 1) // chunk_size
    n_groups_norm = (nheads * headdim) // group_size
    xbc_b = batch * seqlen * conv_dim * elem
    dt_da_b = 2 * batch * nheads * nchunks * chunk_size * (8 if dtype == torch.float32 else 4)
    prev_b = batch * nchunks * nheads * headdim * dstate * elem
    cb_b = batch * nchunks * ngroups * chunk_size * chunk_size * 4
    scan_norm_b = 2 * batch * seqlen * (nheads * headdim) * elem
    rstd_b = batch * seqlen * n_groups_norm * 4
    return xbc_b + dt_da_b + prev_b + cb_b + scan_norm_b + rstd_b


def _has_module_hooks(module: nn.Module) -> bool:
    return bool(
        getattr(module, "_hf_hook", None) is not None
        or module._forward_pre_hooks
        or module._forward_hooks
        or module._backward_pre_hooks
        or module._backward_hooks
        or nn.modules.module._global_forward_pre_hooks
        or nn.modules.module._global_forward_hooks
        or nn.modules.module._global_backward_hooks
        or nn.modules.module._global_backward_pre_hooks
    )


def _can_use_fused_mamba_core(
    mixer,
    projected_states: torch.Tensor,
    attention_mask: torch.Tensor | None,
    seq_idx: torch.Tensor | None,
) -> bool:
    if attention_mask is not None or projected_states.ndim != 3 or projected_states.shape[1] == 0:
        return False
    gate_dim = mixer.intermediate_size
    conv_dim = mixer.conv_dim
    nheads = mixer.num_heads
    if (
        projected_states.shape[-1] != gate_dim + conv_dim + nheads
        or gate_dim != nheads * mixer.head_dim
        or conv_dim != gate_dim + 2 * mixer.n_groups * mixer.ssm_state_size
    ):
        return False
    if mixer.conv1d.groups != conv_dim or mixer.conv1d.padding != (mixer.conv1d.kernel_size[0] - 1,):
        return False
    if not isinstance(mixer.norm, nemotron_modeling.NemotronHRMSNormGated) or _has_module_hooks(mixer.norm):
        return False
    gate = projected_states[:, :, :gate_dim]
    xbc_in = projected_states[:, :, gate_dim : gate_dim + conv_dim]
    dt_in = projected_states[:, :, gate_dim + conv_dim :]
    conv_w = mixer.conv1d.weight.squeeze(1)
    return (
        is_causal_conv1d_supported(xbc_in, conv_w, mixer.conv1d.bias, seq_idx, activation=mixer.activation)
        and is_mamba2_ssd_packed_supported(
            xbc_in,
            dt_in,
            mixer.A_log,
            nheads,
            mixer.head_dim,
            mixer.n_groups,
            mixer.ssm_state_size,
            mixer.chunk_size,
            D=mixer.D,
            dt_bias=mixer.dt_bias,
            seq_idx=seq_idx,
        )
        and is_grouped_gated_rmsnorm_supported(gate, gate, mixer.norm.weight, mixer.norm.group_size)
    )


def _is_plain_tensor(tensor: torch.Tensor) -> bool:
    return (
        type(tensor) in (torch.Tensor, nn.Parameter)
        and type(tensor.data) is torch.Tensor
        and not hasattr(tensor, "_local_tensor")
    )


def _extract_fusable_lora_linear(
    proj: nn.Module, x: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, torch.dtype] | None:
    """Extract ``(base_w, lora_a_w, lora_b_w, scaling, compute_dtype)`` from a single-adapter bias-free frozen-base
    PEFT LoRA linear with zero dropout, else ``None``."""
    if (
        type(proj) is not peft_lora_layer.Linear
        or "forward" in vars(proj)
        or _has_module_hooks(proj)
        or type(x) is not torch.Tensor
        or not x.is_cuda
        or x.ndim < 2
        or x.numel() == 0
        or torch.compiler.is_compiling()
        or torch.is_inference_mode_enabled()
    ):
        return None
    if (
        getattr(proj, "merged", False)
        or getattr(proj, "disable_adapters", False)
        or getattr(proj, "fan_in_fan_out", False)
        or getattr(proj, "use_alora", False)
    ):
        return None
    base = getattr(proj, "base_layer", None)
    if type(base) is not nn.Linear or base.bias is not None or "forward" in vars(base) or _has_module_hooks(base):
        return None
    active = getattr(proj, "active_adapters", None)
    if not isinstance(active, (list, tuple)) or len(active) != 1:
        return None
    adapter = active[0]
    if (
        getattr(proj, "lora_variant", {}).get(adapter)
        or getattr(proj, "use_dora", {}).get(adapter, False)
        or getattr(proj, "lora_magnitude_vector", None)
    ):
        return None
    lora_a_map = getattr(proj, "lora_A", None)
    lora_b_map = getattr(proj, "lora_B", None)
    dropout_map = getattr(proj, "lora_dropout", None)
    scaling_map = getattr(proj, "scaling", None)
    if (
        not isinstance(lora_a_map, nn.ModuleDict)
        or not isinstance(lora_b_map, nn.ModuleDict)
        or not isinstance(dropout_map, nn.ModuleDict)
        or not isinstance(scaling_map, dict)
        or adapter not in lora_a_map
        or adapter not in lora_b_map
        or adapter not in dropout_map
        or adapter not in scaling_map
    ):
        return None
    lora_a = lora_a_map[adapter]
    lora_b = lora_b_map[adapter]
    dropout = dropout_map[adapter]
    if (
        type(lora_a) is not nn.Linear
        or type(lora_b) is not nn.Linear
        or lora_a.bias is not None
        or lora_b.bias is not None
        or "forward" in vars(lora_a)
        or "forward" in vars(lora_b)
        or _has_module_hooks(lora_a)
        or _has_module_hooks(lora_b)
        or _has_module_hooks(dropout)
        or not (type(dropout) is nn.Identity or (type(dropout) is nn.Dropout and dropout.p == 0.0))
    ):
        return None
    base_w, a_w, b_w = base.weight, lora_a.weight, lora_b.weight
    if (
        base_w.requires_grad
        or not (_is_plain_tensor(base_w) and _is_plain_tensor(a_w) and _is_plain_tensor(b_w))
        or base_w.device != x.device
        or a_w.device != x.device
        or b_w.device != x.device
        or not (base_w.is_contiguous() and a_w.is_contiguous() and b_w.is_contiguous())
        or base_w.ndim != 2
        or a_w.ndim != 2
        or b_w.ndim != 2
        or base_w.shape[1] != x.shape[-1]
        or a_w.shape[1] != x.shape[-1]
        or b_w.shape[0] != base_w.shape[0]
        or b_w.shape[1] != a_w.shape[0]
        or a_w.shape[0] == 0
    ):
        return None
    ac_dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else None
    if ac_dtype is not None:
        if ac_dtype not in (torch.bfloat16, torch.float16):
            return None
        compute_dtype = ac_dtype
        if base_w.dtype not in _WARM_DTYPES or a_w.dtype not in _WARM_DTYPES or b_w.dtype not in _WARM_DTYPES:
            return None
    else:
        compute_dtype = x.dtype
        if compute_dtype not in _WARM_DTYPES:
            return None
        if base_w.dtype != x.dtype or a_w.dtype != x.dtype or b_w.dtype != x.dtype:
            return None
    return base_w, a_w, b_w, float(scaling_map[adapter]), compute_dtype


def _is_candidate_lora_terminal(target: nn.Module) -> bool:
    if type(target) is not peft_lora_layer.Linear or "forward" in vars(target) or _has_module_hooks(target):
        return False
    base = getattr(target, "base_layer", None)
    return (
        type(base) is nn.Linear
        and base.bias is None
        and "forward" not in vars(base)
        and not _has_module_hooks(base)
        and hasattr(target, "active_adapters")
        and hasattr(target, "lora_A")
        and hasattr(target, "lora_B")
    )


def _as_contiguous_2d(x: torch.Tensor, compute_dtype: torch.dtype) -> torch.Tensor:
    x_2d = x.reshape(-1, x.shape[-1])
    if x_2d.dtype != compute_dtype:
        x_2d = x_2d.to(compute_dtype)
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()
    return x_2d


def _run_fused_lora_linear_fwd(
    x: torch.Tensor,
    base_w: torch.Tensor,
    a_w: torch.Tensor,
    b_w: torch.Tensor,
    scaling: float,
    compute_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.autocast("cuda", enabled=False):
        x_2d = _as_contiguous_2d(x, compute_dtype)
        base_c = base_w if base_w.dtype == compute_dtype else base_w.to(compute_dtype)
        a_c = a_w if a_w.dtype == compute_dtype else a_w.to(compute_dtype)
        b_c = b_w if b_w.dtype == compute_dtype else b_w.to(compute_dtype)
        h = torch.mm(x_2d, a_c.t())
        out_2d = torch.mm(x_2d, base_c.t())
        out_2d.addmm_(h, b_c.t(), alpha=scaling)
        return out_2d.view(*x.shape[:-1], base_w.shape[0]), h


@functools.cache
def _cached_zero_1(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    return torch.zeros(1, device=device, dtype=dtype)


# Row floor where LoRA-first (h @ B^T then addmm_(x, base^T)) hides the large output read inside the base GEMM.
_LORA_FIRST_MIN_ROWS = 4096
# L2-spill floor before paying a non-aliased torch.cat(wk, wv) copy in _FusedNoPEQKVLinear.backward.
_NOPE_KV_CAT_MIN_X_BYTES = 32 * 1024 * 1024


def _mm_out_dtype(a: torch.Tensor, b: torch.Tensor, target_dtype: torch.dtype) -> torch.Tensor:
    """Use cuBLAS Tensor-Core FP32 output epilogue when projecting BF16/FP16 inputs directly into FP32 gradients."""
    if target_dtype == torch.float32 and a.is_cuda and a.dtype in (torch.bfloat16, torch.float16):
        return torch.mm(a, b, out_dtype=torch.float32)
    out = torch.mm(a, b)
    return out if out.dtype == target_dtype else out.to(target_dtype)


def _scaled_mm(a: torch.Tensor, b: torch.Tensor, alpha: float) -> torch.Tensor:
    """Compute ``alpha * (a @ b)`` in one cuBLAS call via ``addmm(..., beta=0, alpha=alpha)``."""
    if alpha == 1.0:
        return torch.mm(a, b)
    zero = (
        torch.zeros(1, device=a.device, dtype=a.dtype)
        if (a.is_cuda and is_cuda_stream_capturing())
        else _cached_zero_1(a.device, a.dtype)
    )
    return torch.addmm(zero, a, b, beta=0.0, alpha=alpha)


def _run_fused_qkv_lora_fwd_no_grad(
    x: torch.Tensor,
    wq: torch.Tensor,
    aq: torch.Tensor,
    bq: torch.Tensor,
    sq: float,
    wk: torch.Tensor,
    ak: torch.Tensor,
    bk: torch.Tensor,
    sk: float,
    wv: torch.Tensor,
    av: torch.Tensor,
    bv: torch.Tensor,
    sv: float,
    compute_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    with torch.autocast("cuda", enabled=False):
        x_2d = _as_contiguous_2d(x, compute_dtype)
        wq_c = wq if wq.dtype == compute_dtype else wq.to(compute_dtype)
        wk_c = wk if wk.dtype == compute_dtype else wk.to(compute_dtype)
        wv_c = wv if wv.dtype == compute_dtype else wv.to(compute_dtype)
        aq_c = aq if aq.dtype == compute_dtype else aq.to(compute_dtype)
        ak_c = ak if ak.dtype == compute_dtype else ak.to(compute_dtype)
        av_c = av if av.dtype == compute_dtype else av.to(compute_dtype)
        bq_c = bq if bq.dtype == compute_dtype else bq.to(compute_dtype)
        bk_c = bk if bk.dtype == compute_dtype else bk.to(compute_dtype)
        bv_c = bv if bv.dtype == compute_dtype else bv.to(compute_dtype)
        a_cat = torch.cat((aq_c, ak_c, av_c), dim=0)
        h_all = torch.mm(x_2d, a_cat.t())
        rq, rk, rv = aq_c.shape[0], ak_c.shape[0], av_c.shape[0]
        hq, hk, hv = h_all.split((rq, rk, rv), dim=1)
        q_2d = torch.mm(x_2d, wq_c.t())
        q_2d.addmm_(hq, bq_c.t(), alpha=sq)
        k_2d = torch.mm(x_2d, wk_c.t())
        k_2d.addmm_(hk, bk_c.t(), alpha=sk)
        v_2d = torch.mm(x_2d, wv_c.t())
        v_2d.addmm_(hv, bv_c.t(), alpha=sv)
    lead = x.shape[:-1]
    return (
        q_2d.view(*lead, wq.shape[0]),
        k_2d.view(*lead, wk.shape[0]),
        v_2d.view(*lead, wv.shape[0]),
        hq.contiguous(),
        hk.contiguous(),
        hv.contiguous(),
    )


class _SkipFwdLoRALinear(torch.autograd.Function):
    """Zero-VRAM Pass-2 skip for a bias-free frozen-base PEFT LoRA terminal projection: computes only the tiny rank-r
    activation ``h = x @ A.T`` (when ``B`` needs grad) and skips both ``x @ W.T`` and ``h @ B.T``."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        base_w: torch.Tensor,
        a_w: torch.Tensor,
        b_w: torch.Tensor,
        scaling: float,
        compute_dtype: torch.dtype,
    ) -> torch.Tensor:
        need_x = ctx.needs_input_grad[0]
        need_a = ctx.needs_input_grad[2]
        need_b = ctx.needs_input_grad[3]
        with torch.autocast("cuda", enabled=False):
            x_2d = _as_contiguous_2d(x, compute_dtype) if (need_a or need_b) else None
            a_c = (a_w if a_w.dtype == compute_dtype else a_w.to(compute_dtype)) if (need_x or need_b) else None
            h = torch.mm(x_2d, a_c.t()) if (need_b and x_2d is not None and a_c is not None) else None
            base_c = (base_w if base_w.dtype == compute_dtype else base_w.to(compute_dtype)) if need_x else None
            b_c = (b_w if b_w.dtype == compute_dtype else b_w.to(compute_dtype)) if (need_x or need_a) else None
        ctx.save_for_backward(x_2d if need_a else None, h, base_c, a_c if need_x else None, b_c)
        ctx.meta = (x.shape, x.dtype, a_w.dtype, b_w.dtype, scaling, compute_dtype)
        return torch.empty((*x.shape[:-1], base_w.shape[0]), device=x.device, dtype=compute_dtype)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, h, base_c, a_c, b_c = ctx.saved_tensors
        x_shape, x_dtype, a_dtype, b_dtype, scaling, compute_dtype = ctx.meta
        need_x = ctx.needs_input_grad[0]
        need_a = ctx.needs_input_grad[2]
        need_b = ctx.needs_input_grad[3]
        if not (need_x or need_a or need_b):
            return None, None, None, None, None, None
        with torch.autocast("cuda", enabled=False):
            dy = grad_out.reshape(-1, grad_out.shape[-1])
            if dy.dtype != compute_dtype:
                dy = dy.to(compute_dtype)
            if not dy.is_contiguous():
                dy = dy.contiguous()
            grad_b = None
            if need_b:
                if scaling == 1.0:
                    grad_b = _mm_out_dtype(dy.t(), h, b_dtype)
                else:
                    gb = _scaled_mm(dy.t(), h, scaling)
                    grad_b = gb if gb.dtype == b_dtype else gb.to(b_dtype)
            dh = None
            if need_x or need_a:
                dh = _scaled_mm(dy, b_c, scaling)
            grad_a = None
            if need_a:
                grad_a = _mm_out_dtype(dh.t(), x_2d, a_dtype)
            grad_x = None
            if need_x:
                if dy.shape[0] >= _LORA_FIRST_MIN_ROWS:
                    gx = torch.mm(dh, a_c)
                    gx.addmm_(dy, base_c)
                else:
                    gx = torch.mm(dy, base_c)
                    gx.addmm_(dh, a_c)
                grad_x = (gx if gx.dtype == x_dtype else gx.to(x_dtype)).view(x_shape)
        return grad_x, None, grad_a, grad_b, None, None


def _pop_nemotron_norm_src(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Consume the pending uncheckpointed RMSNorm source ``(res_2d, norm_w, rstd)`` when it matches ``x``."""
    src = getattr(_nemotron_norm_src_tls, "src", None)
    if src is None:
        return None
    norm_ptr, norm_ver, res_2d, norm_w, rstd, norm_dtype = src
    if (
        x.data_ptr() == norm_ptr
        and x._version == norm_ver
        and x.is_contiguous()
        and x.dtype == norm_dtype
        and x.numel() == res_2d.numel()
        and x.device == res_2d.device
    ):
        _nemotron_norm_src_tls.src = None
        return res_2d, norm_w, rstd
    return None


class _NormSourceLinear(torch.autograd.Function):
    """Plain bias-free linear dropping ``norm_out`` and recomputing it in backward from ``(res_2d, norm_w, rstd)``."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        res_2d: torch.Tensor,
        norm_w: torch.Tensor,
        rstd: torch.Tensor,
    ) -> torch.Tensor:
        if x.is_cuda:
            cur_stream = torch.cuda.current_stream(x.device)
            res_2d.record_stream(cur_stream)
            rstd.record_stream(cur_stream)
        with torch.autocast("cuda", enabled=False):
            x_2d = x.reshape(-1, x.shape[-1])
            w_mm = weight if weight.dtype == x_2d.dtype else weight.to(x_2d.dtype)
            out = torch.mm(x_2d, w_mm.t()).view(*x.shape[:-1], weight.shape[0])
        ctx.save_for_backward(weight, res_2d, norm_w, rstd)
        ctx.x_shape = x.shape
        ctx.x_dtype = x.dtype
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        weight, res_2d, norm_w, rstd = ctx.saved_tensors
        need_x, need_w = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        if not (need_x or need_w):
            return None, None, None, None, None
        with torch.autocast("cuda", enabled=False):
            go_2d = grad_out.reshape(-1, grad_out.shape[-1])
            if go_2d.dtype != ctx.x_dtype:
                go_2d = go_2d.to(ctx.x_dtype)
            elif 0 in go_2d.stride():
                go_2d = go_2d.contiguous()
            dx = None
            if need_x:
                w_mm = weight if weight.dtype == ctx.x_dtype else weight.to(ctx.x_dtype)
                dx = torch.mm(go_2d, w_mm).view(ctx.x_shape)
            dw = None
            if need_w:
                if res_2d.is_cuda:
                    cur_stream = torch.cuda.current_stream(res_2d.device)
                    res_2d.record_stream(cur_stream)
                    rstd.record_stream(cur_stream)
                x_2d = rms_norm_scale_with_rstd(res_2d, norm_w, rstd, casting_mode="gemma")
                if x_2d.dtype != ctx.x_dtype:
                    x_2d = x_2d.to(ctx.x_dtype)
                dw = _mm_out_dtype(go_2d.t(), x_2d, weight.dtype)
                del x_2d
        return dx, dw, None, None, None


class _FusedLoRALinear(torch.autograd.Function):
    """Fused bias-free frozen-base PEFT LoRA projection using in-place ``addmm_`` in forward and backward (eliminates
    extra ``[T, out]`` output and ``[T, in]`` gradient buffers), optionally dropping ``norm_out`` via ``(res_2d, norm_w, rstd)``."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        base_w: torch.Tensor,
        a_w: torch.Tensor,
        b_w: torch.Tensor,
        scaling: float,
        compute_dtype: torch.dtype,
        res_2d: torch.Tensor | None,
        norm_w: torch.Tensor | None,
        rstd: torch.Tensor | None,
    ) -> torch.Tensor:
        need_x = ctx.needs_input_grad[0]
        need_a = ctx.needs_input_grad[2]
        need_b = ctx.needs_input_grad[3]
        with torch.autocast("cuda", enabled=False):
            x_2d = _as_contiguous_2d(x, compute_dtype)
            base_c = base_w if base_w.dtype == compute_dtype else base_w.to(compute_dtype)
            a_c = a_w if a_w.dtype == compute_dtype else a_w.to(compute_dtype)
            b_c = b_w if b_w.dtype == compute_dtype else b_w.to(compute_dtype)
            h = torch.mm(x_2d, a_c.t())
            if x_2d.shape[0] >= _LORA_FIRST_MIN_ROWS:
                out_2d = _scaled_mm(h, b_c.t(), scaling)
                out_2d.addmm_(x_2d, base_c.t())
            else:
                out_2d = torch.mm(x_2d, base_c.t())
                out_2d.addmm_(h, b_c.t(), alpha=scaling)
        use_norm_src = need_a and res_2d is not None and norm_w is not None and rstd is not None
        if use_norm_src and x.is_cuda:
            cur_stream = torch.cuda.current_stream(x.device)
            res_2d.record_stream(cur_stream)
            rstd.record_stream(cur_stream)
        ctx.save_for_backward(
            None if (use_norm_src or not need_a) else x_2d,
            h if need_b else None,
            base_c if need_x else None,
            a_c if need_x else None,
            b_c if (need_x or need_a) else None,
            res_2d if use_norm_src else None,
            norm_w if use_norm_src else None,
            rstd if use_norm_src else None,
        )
        ctx.meta = (x.shape, x.dtype, a_w.dtype, b_w.dtype, scaling, compute_dtype)
        return out_2d.view(*x.shape[:-1], base_w.shape[0])

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, h, base_c, a_c, b_c, res_2d, norm_w, rstd = ctx.saved_tensors
        x_shape, x_dtype, a_dtype, b_dtype, scaling, compute_dtype = ctx.meta
        need_x = ctx.needs_input_grad[0]
        need_a = ctx.needs_input_grad[2]
        need_b = ctx.needs_input_grad[3]
        if not (need_x or need_a or need_b):
            return None, None, None, None, None, None, None, None, None
        with torch.autocast("cuda", enabled=False):
            dy = grad_out.reshape(-1, grad_out.shape[-1])
            if dy.dtype != compute_dtype:
                dy = dy.to(compute_dtype)
            if not dy.is_contiguous():
                dy = dy.contiguous()
            grad_b = None
            if need_b:
                if scaling == 1.0:
                    grad_b = _mm_out_dtype(dy.t(), h, b_dtype)
                else:
                    gb = _scaled_mm(dy.t(), h, scaling)
                    grad_b = gb if gb.dtype == b_dtype else gb.to(b_dtype)
            dh = None
            if need_x or need_a:
                dh = _scaled_mm(dy, b_c, scaling)
            grad_a = None
            if need_a:
                if x_2d is None and res_2d is not None and norm_w is not None and rstd is not None:
                    if res_2d.is_cuda:
                        cur_stream = torch.cuda.current_stream(res_2d.device)
                        res_2d.record_stream(cur_stream)
                        rstd.record_stream(cur_stream)
                    x_2d = rms_norm_scale_with_rstd(res_2d, norm_w, rstd, casting_mode="gemma")
                    if x_2d.dtype != compute_dtype:
                        x_2d = x_2d.to(compute_dtype)
                grad_a = _mm_out_dtype(dh.t(), x_2d, a_dtype)
            grad_x = None
            if need_x:
                if dy.shape[0] >= _LORA_FIRST_MIN_ROWS:
                    gx = torch.mm(dh, a_c)
                    gx.addmm_(dy, base_c)
                else:
                    gx = torch.mm(dy, base_c)
                    gx.addmm_(dh, a_c)
                grad_x = (gx if gx.dtype == x_dtype else gx.to(x_dtype)).view(x_shape)
        return grad_x, None, grad_a, grad_b, None, None, None, None, None


class _ReplayLoRALinear(torch.autograd.Function):
    """Pass-2 zero-GEMM replay for a bias-free frozen-base PEFT LoRA projection reusing Pass-1 ``(out, h)``."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        base_w: torch.Tensor,
        a_w: torch.Tensor,
        b_w: torch.Tensor,
        scaling: float,
        compute_dtype: torch.dtype,
        saved_out: torch.Tensor,
        saved_h: torch.Tensor,
    ) -> torch.Tensor:
        need_x = ctx.needs_input_grad[0]
        need_a = ctx.needs_input_grad[2]
        need_b = ctx.needs_input_grad[3]
        with torch.autocast("cuda", enabled=False):
            x_2d = _as_contiguous_2d(x, compute_dtype) if need_a else None
            base_c = (base_w if base_w.dtype == compute_dtype else base_w.to(compute_dtype)) if need_x else None
            a_c = (a_w if a_w.dtype == compute_dtype else a_w.to(compute_dtype)) if need_x else None
            b_c = (b_w if b_w.dtype == compute_dtype else b_w.to(compute_dtype)) if (need_x or need_a) else None
        ctx.save_for_backward(x_2d, saved_h.detach() if need_b else None, base_c, a_c, b_c)
        ctx.meta = (x.shape, x.dtype, a_w.dtype, b_w.dtype, scaling, compute_dtype)
        out_view = saved_out.detach()
        if out_view.is_cuda:
            cur_stream = torch.cuda.current_stream(out_view.device)
            out_view.record_stream(cur_stream)
            if need_b and saved_h.is_cuda:
                saved_h.record_stream(cur_stream)
        return out_view.view_as(out_view)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        gx, _, ga, gb, _, _ = _SkipFwdLoRALinear.backward(ctx, grad_out)
        return gx, None, ga, gb, None, None, None, None


def _linear_or_skip_recompute_with_lora(proj: nn.Module, x: torch.Tensor) -> torch.Tensor:
    if is_recompute_skip_target(proj):
        if type(proj) is nn.Linear:
            return linear_or_skip_recompute(proj, x)
        lora_params = _extract_fusable_lora_linear(proj, x)
        if lora_params is not None and torch.is_grad_enabled() and not torch.is_anomaly_enabled():
            base_w, a_w, b_w, scaling, compute_dtype = lora_params
            if x.requires_grad or a_w.requires_grad or b_w.requires_grad:
                return _SkipFwdLoRALinear.apply(x, base_w, a_w, b_w, scaling, compute_dtype)
        return linear_or_skip_recompute(proj, x)
    if type(proj) is not nn.Linear:
        lora_params = _extract_fusable_lora_linear(proj, x)
        if lora_params is not None:
            if not torch.is_grad_enabled():
                return _run_fused_lora_linear_fwd(x, *lora_params)[0]
            base_w, a_w, b_w, scaling, compute_dtype = lora_params
            if not torch.is_anomaly_enabled() and (x.requires_grad or a_w.requires_grad or b_w.requires_grad):
                return _FusedLoRALinear.apply(x, base_w, a_w, b_w, scaling, compute_dtype, None, None, None)
    return linear_or_skip_recompute(proj, x)


def _packed_mamba_mixer_forward(self, hidden_states, attention_mask, kwargs):
    """Training fast path for ``NemotronHMamba2Mixer`` on CUDA: keeps ``in_proj`` and ``out_proj`` intact for LoRA
    while running either the fused conv1d+SSD+gated-RMSNorm autograd core (unpadded rows) or packed Triton SSD."""
    batch_size, seq_len, _ = hidden_states.shape
    dtype = hidden_states.dtype
    if attention_mask is not None:
        hidden_states = nemotron_modeling.apply_mask_to_padding_states(hidden_states, attention_mask)
    scope = active_recompute_scope()
    n_tokens = hidden_states.numel() // hidden_states.shape[-1] if hidden_states.ndim >= 2 else 0
    replay_env_ok = (
        scope is not None
        and scope.is_reentrant
        and scope.grad_enabled
        and uses_mamba2_replay()
        and not torch.compiler.is_compiling()
        and not torch.is_inference_mode_enabled()
    )
    in_proj_plain = is_plain_replay_linear(self.in_proj, hidden_states)
    in_proj_lora = None if in_proj_plain else _extract_fusable_lora_linear(self.in_proj, hidden_states)
    in_proj_replay_slot = (
        scope.slot(self, "in_proj_replay")
        if (
            replay_env_ok
            and n_tokens >= _NEMOTRON_LINEAR_REPLAY_MIN_TOKENS
            and (in_proj_plain or in_proj_lora is not None)
        )
        else None
    )
    projected_states: torch.Tensor | None = None
    in_proj_lora_h: torch.Tensor | None = None
    precomp_in = getattr(_nemotron_precomp_tls, "in_proj", None)
    if precomp_in is not None and precomp_in[0] == id(self):
        _nemotron_precomp_tls.in_proj = None
        projected_states = precomp_in[1]
    if (
        projected_states is None
        and in_proj_replay_slot is not None
        and scope is not None
        and scope.is_recompute
        and torch.is_grad_enabled()
    ):
        if in_proj_plain:
            entry = in_proj_replay_slot.pop("out", None)
            if entry is not None:
                saved_proj, saved_lease = entry
                if saved_lease is not None:
                    saved_lease.release()
                expected_shape = (*hidden_states.shape[:-1], self.in_proj.weight.shape[0])
                if (
                    saved_proj.shape == expected_shape
                    and saved_proj.dtype == hidden_states.dtype
                    and saved_proj.device == hidden_states.device
                ):
                    projected_states = ReplayLinear.apply(hidden_states, self.in_proj.weight, saved_proj)
        elif in_proj_lora is not None:
            entry = in_proj_replay_slot.pop("lora_out", None)
            if entry is not None:
                saved_proj, saved_h, saved_scaling, saved_dtype, saved_lease = entry
                if saved_lease is not None:
                    saved_lease.release()
                base_w, a_w, b_w, scaling, compute_dtype = in_proj_lora
                expected_shape = (*hidden_states.shape[:-1], base_w.shape[0])
                expected_h_shape = (hidden_states.numel() // hidden_states.shape[-1], a_w.shape[0])
                if (
                    not torch.is_anomaly_enabled()
                    and (hidden_states.requires_grad or a_w.requires_grad or b_w.requires_grad)
                    and saved_scaling == scaling
                    and saved_dtype == compute_dtype
                    and saved_proj.shape == expected_shape
                    and saved_proj.dtype == compute_dtype
                    and saved_proj.device == hidden_states.device
                    and saved_h.shape == expected_h_shape
                    and saved_h.dtype == compute_dtype
                    and saved_h.device == hidden_states.device
                ):
                    projected_states = _ReplayLoRALinear.apply(
                        hidden_states, base_w, a_w, b_w, scaling, compute_dtype, saved_proj, saved_h
                    )
    if projected_states is None:
        if in_proj_lora is not None:
            if not torch.is_grad_enabled():
                projected_states, in_proj_lora_h = _run_fused_lora_linear_fwd(hidden_states, *in_proj_lora)
            elif not torch.is_anomaly_enabled() and (
                hidden_states.requires_grad or in_proj_lora[1].requires_grad or in_proj_lora[2].requires_grad
            ):
                norm_src = _pop_nemotron_norm_src(hidden_states)
                if norm_src is not None:
                    projected_states = _FusedLoRALinear.apply(hidden_states, *in_proj_lora, *norm_src)
                else:
                    projected_states = _FusedLoRALinear.apply(hidden_states, *in_proj_lora, None, None, None)
            else:
                projected_states = self.in_proj(hidden_states)
        else:
            projected_states = self.in_proj(hidden_states)
    seq_idx = kwargs.get("seq_idx")

    if _can_use_fused_mamba_core(self, projected_states, attention_mask, seq_idx):
        gate_dim = self.intermediate_size
        conv_dim = self.conv_dim
        can_replay = replay_env_ok and projected_states.is_cuda and batch_size * seq_len >= _MAMBA2_REPLAY_MIN_TOKENS
        replay_slot = scope.slot(self, "mamba2_core_replay") if (can_replay and scope is not None) else None
        # Probe out_proj before entering autocast(enabled=False) so PEFT bf16 autocast stays visible to LoRA extraction.
        lean_out_proj_params: (
            tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, float, torch.dtype] | None
        ) = None
        plain_skip_out_w: torch.Tensor | None = None
        if (
            torch.is_grad_enabled()
            and projected_states.is_cuda
            and not torch.is_anomaly_enabled()
            and not torch.compiler.is_compiling()
            and not torch.is_inference_mode_enabled()
        ):
            gate_probe = projected_states[:, :, :gate_dim]
            if (
                is_plain_replay_linear(self.out_proj, gate_probe)
                and self.out_proj.weight.shape[1] == gate_dim
                and projected_states.dtype == dtype
            ):
                if scope is None or is_adaptive_probe_active():
                    lean_out_proj_params = (self.out_proj.weight, None, None, 0.0, dtype)
                elif scope.is_recompute and is_recompute_skip_target(self.out_proj):
                    plain_skip_out_w = self.out_proj.weight
            elif scope is None or is_adaptive_probe_active():
                out_lora = _extract_fusable_lora_linear(self.out_proj, gate_probe)
                if out_lora is not None:
                    lean_out_proj_params = out_lora
        with torch.autocast(projected_states.device.type, enabled=False):
            if not torch.is_grad_enabled():
                if projected_states.stride(-1) != 1:
                    projected_states = projected_states.contiguous()
                gate = projected_states[:, :, :gate_dim]
                xbc_in = projected_states[:, :, gate_dim : gate_dim + conv_dim]
                dt_in = projected_states[:, :, gate_dim + conv_dim :]
                xbc_post = causal_conv1d_fwd(
                    xbc_in, self.conv1d.weight.squeeze(1), self.conv1d.bias, seq_idx, activation=self.activation
                )
                hp = self.num_heads * self.head_dim
                gn = self.n_groups * self.ssm_state_size
                x = xbc_post[:, :, :hp].view(batch_size, seq_len, self.num_heads, self.head_dim)
                B = xbc_post[:, :, hp : hp + gn].view(batch_size, seq_len, self.n_groups, self.ssm_state_size)
                C = xbc_post[:, :, hp + gn :].view(batch_size, seq_len, self.n_groups, self.ssm_state_size)
                scan_out, _, ssd_saved = mamba2_ssd_forward(
                    x,
                    dt_in,
                    self.A_log,
                    B,
                    C,
                    self.chunk_size,
                    self.D,
                    self.dt_bias,
                    None,
                    True,
                    self.time_step_limit,
                    seq_idx,
                    False,
                    a_is_log=True,
                )
                replay_lease = None
                use_lean_replay = False
                if replay_slot is not None and scope is not None and not scope.is_recompute:
                    full_b = _mamba2_core_replay_bytes(
                        batch_size,
                        seq_len,
                        conv_dim,
                        self.num_heads,
                        self.head_dim,
                        self.n_groups,
                        self.ssm_state_size,
                        self.chunk_size,
                        self.norm.group_size,
                        projected_states.dtype,
                    )
                    lean_b = _mamba2_core_lean_replay_bytes(
                        batch_size,
                        seq_len,
                        self.num_heads,
                        self.head_dim,
                        self.ssm_state_size,
                        self.chunk_size,
                        self.norm.group_size,
                        projected_states.dtype,
                    )
                    for stale_key in ("core", "core_lean"):
                        prev_core = replay_slot.pop(stale_key, None)
                        if prev_core is not None and prev_core[-1] is not None:
                            prev_core[-1].release()
                    margins = getattr(_nemotron_replay_tls, "margins", None)
                    # Protect Mamba lean SSD, MoE gmm_up, Mamba in_proj, shared_up, and gmm_down (all higher ms/GiB)
                    # before upgrading this layer from lean to full Mamba replay (~0.7 ms/GiB).
                    full_margin = margins["tier5"] if margins is not None else 0
                    replay_lease = _reserve_nemotron_replay_bytes(
                        projected_states.device, full_b, reserve_margin_bytes=full_margin
                    )
                    if replay_lease is None:
                        replay_lease = _reserve_nemotron_replay_bytes(projected_states.device, lean_b)
                        use_lean_replay = replay_lease is not None
                norm_out, scan_out_2d, _, _, rstd = grouped_gated_rmsnorm_fwd(
                    scan_out.view(batch_size, seq_len, gate_dim),
                    gate,
                    self.norm.weight,
                    self.norm.group_size,
                    self.norm.variance_epsilon,
                    save_rstd=replay_lease is not None,
                )
                if replay_lease is not None and replay_slot is not None:
                    dt_out_s, dA_cs_s, prev_states_s, CB_s = ssd_saved[8], ssd_saved[9], ssd_saved[10], ssd_saved[11]
                    if use_lean_replay and rstd is not None:
                        replay_slot["core_lean"] = (
                            dt_out_s.detach(),
                            dA_cs_s.detach(),
                            prev_states_s.detach(),
                            scan_out_2d.detach(),
                            rstd.detach(),
                            seq_idx is not None,
                            replay_lease,
                        )
                    elif rstd is not None:
                        # Stash only detached pure activations (never FSDP2 weights A_log/D/dt_bias).
                        replay_slot["core"] = (
                            xbc_post.detach(),
                            dt_out_s.detach(),
                            dA_cs_s.detach(),
                            prev_states_s.detach(),
                            CB_s.detach(),
                            scan_out_2d.detach(),
                            rstd.detach(),
                            norm_out.detach(),
                            seq_idx is not None,
                            replay_lease,
                        )
                    else:
                        replay_lease.release()
                elif replay_lease is not None:
                    replay_lease.release()
                # Reserve in_proj replay (4.3 ms/GiB) at Tier 3, right after Mamba lean + MoE gmm_up.
                if in_proj_replay_slot is not None and scope is not None and not scope.is_recompute:
                    margins = getattr(_nemotron_replay_tls, "margins", None)
                    in_proj_margin = margins["tier3"] if margins is not None else 0
                    if in_proj_plain:
                        in_proj_lease = _reserve_nemotron_replay_bytes(
                            projected_states.device, projected_states.nbytes, reserve_margin_bytes=in_proj_margin
                        )
                        if in_proj_lease is not None:
                            in_proj_replay_slot["out"] = (projected_states.detach(), in_proj_lease)
                    elif in_proj_lora is not None and in_proj_lora_h is not None:
                        in_proj_lease = _reserve_nemotron_replay_bytes(
                            projected_states.device,
                            projected_states.nbytes + in_proj_lora_h.nbytes,
                            reserve_margin_bytes=in_proj_margin,
                        )
                        if in_proj_lease is not None:
                            in_proj_replay_slot["lora_out"] = (
                                projected_states.detach(),
                                in_proj_lora_h.detach(),
                                in_proj_lora[3],
                                in_proj_lora[4],
                                in_proj_lease,
                            )
            else:
                replayed_out: torch.Tensor | None = None
                if replay_slot is not None and scope is not None and scope.is_recompute:
                    entry = replay_slot.pop("core", None)
                    if entry is not None:
                        (
                            s_xbc,
                            s_dt_out,
                            s_dA_cs,
                            s_prev,
                            s_CB,
                            s_scan_2d,
                            s_rstd,
                            s_norm_out,
                            s_has_seq,
                            s_lease,
                        ) = entry
                        if s_lease is not None:
                            s_lease.release()
                        if (
                            s_has_seq == (seq_idx is not None)
                            and s_xbc.shape == (batch_size, seq_len, conv_dim)
                            and s_xbc.dtype == projected_states.dtype
                            and s_xbc.device == projected_states.device
                            and s_norm_out.shape == (batch_size, seq_len, gate_dim)
                            and s_norm_out.dtype == torch.promote_types(projected_states.dtype, self.norm.weight.dtype)
                            and s_norm_out.device == projected_states.device
                        ):
                            replayed_out = _CausalConv1dMamba2CoreReplay.apply(
                                projected_states,
                                self.conv1d.weight,
                                self.conv1d.bias,
                                self.A_log,
                                self.D,
                                self.dt_bias,
                                self.norm.weight,
                                seq_idx,
                                gate_dim,
                                conv_dim,
                                self.num_heads,
                                self.head_dim,
                                self.n_groups,
                                self.ssm_state_size,
                                self.chunk_size,
                                self.time_step_limit,
                                self.norm.group_size,
                                self.norm.variance_epsilon,
                                self.activation,
                                s_xbc,
                                s_dt_out,
                                s_dA_cs,
                                s_prev,
                                s_CB,
                                s_scan_2d,
                                s_rstd,
                                s_norm_out,
                            )
                    else:
                        lean_entry = replay_slot.pop("core_lean", None)
                        if lean_entry is not None:
                            s_dt_out, s_dA_cs, s_prev, s_scan_2d, s_rstd, s_has_seq, s_lease = lean_entry
                            if s_lease is not None:
                                s_lease.release()
                            if (
                                s_has_seq == (seq_idx is not None)
                                and s_scan_2d.shape == (batch_size * seq_len, gate_dim)
                                and s_scan_2d.dtype == projected_states.dtype
                                and s_scan_2d.device == projected_states.device
                            ):
                                if (
                                    plain_skip_out_w is not None
                                    and s_rstd.shape == (batch_size * seq_len, gate_dim // self.norm.group_size)
                                    and s_rstd.dtype == torch.float32
                                    and s_rstd.device == projected_states.device
                                ):
                                    return _CausalConv1dMamba2CoreLeanReplaySkipOutProj.apply(
                                        projected_states,
                                        self.conv1d.weight,
                                        self.conv1d.bias,
                                        self.A_log,
                                        self.D,
                                        self.dt_bias,
                                        self.norm.weight,
                                        plain_skip_out_w,
                                        seq_idx,
                                        gate_dim,
                                        conv_dim,
                                        self.num_heads,
                                        self.head_dim,
                                        self.n_groups,
                                        self.ssm_state_size,
                                        self.chunk_size,
                                        self.time_step_limit,
                                        self.norm.group_size,
                                        self.activation,
                                        dtype,
                                        s_dt_out,
                                        s_dA_cs,
                                        s_prev,
                                        s_scan_2d,
                                        s_rstd,
                                    )
                                replayed_out = _CausalConv1dMamba2CoreLeanReplay.apply(
                                    projected_states,
                                    self.conv1d.weight,
                                    self.conv1d.bias,
                                    self.A_log,
                                    self.D,
                                    self.dt_bias,
                                    self.norm.weight,
                                    seq_idx,
                                    gate_dim,
                                    conv_dim,
                                    self.num_heads,
                                    self.head_dim,
                                    self.n_groups,
                                    self.ssm_state_size,
                                    self.chunk_size,
                                    self.time_step_limit,
                                    self.norm.group_size,
                                    self.norm.variance_epsilon,
                                    self.activation,
                                    s_dt_out,
                                    s_dA_cs,
                                    s_prev,
                                    s_scan_2d,
                                )
                if replayed_out is not None:
                    norm_out = replayed_out
                else:
                    # On uncheckpointed layers (and during Step-2 adaptive probing), drop xbc_post, CB, and out_proj's
                    # saved norm_out (-1.125 GiB/layer at 49k) so adaptive checkpointing can relax far more Mamba layers.
                    if lean_out_proj_params is not None:
                        ow, la, lb, lscale, odtype = lean_out_proj_params
                        return _CausalConv1dMamba2CoreLeanOutProj.apply(
                            projected_states,
                            self.conv1d.weight,
                            self.conv1d.bias,
                            self.A_log,
                            self.D,
                            self.dt_bias,
                            self.norm.weight,
                            ow,
                            la,
                            lb,
                            seq_idx,
                            gate_dim,
                            conv_dim,
                            self.num_heads,
                            self.head_dim,
                            self.n_groups,
                            self.ssm_state_size,
                            self.chunk_size,
                            self.time_step_limit,
                            self.norm.group_size,
                            self.norm.variance_epsilon,
                            self.activation,
                            lscale,
                            odtype,
                        )
                    norm_out = _CausalConv1dMamba2Core.apply(
                        projected_states,
                        self.conv1d.weight,
                        self.conv1d.bias,
                        self.A_log,
                        self.D,
                        self.dt_bias,
                        self.norm.weight,
                        seq_idx,
                        gate_dim,
                        conv_dim,
                        self.num_heads,
                        self.head_dim,
                        self.n_groups,
                        self.ssm_state_size,
                        self.chunk_size,
                        self.time_step_limit,
                        self.norm.group_size,
                        self.norm.variance_epsilon,
                        self.activation,
                    )
        return _linear_or_skip_recompute_with_lora(
            self.out_proj, norm_out if norm_out.dtype == dtype else norm_out.to(dtype)
        )

    A = -torch.exp(self.A_log.float())
    gate, hidden_states_B_C, dt = projected_states.split(
        [self.intermediate_size, self.conv_dim, self.num_heads], dim=-1
    )
    conv_w = self.conv1d.weight.squeeze(1)
    if is_causal_conv1d_supported(hidden_states_B_C, conv_w, self.conv1d.bias, seq_idx, activation=self.activation):
        with torch.autocast(hidden_states_B_C.device.type, enabled=False):
            hidden_states_B_C = causal_conv1d(
                hidden_states_B_C, conv_w, self.conv1d.bias, seq_idx, activation=self.activation
            )
    else:
        hidden_states_B_C = nemotron_modeling.causal_conv1d_fn(
            hidden_states_B_C.transpose(1, 2),
            conv_w,
            self.conv1d.bias,
            activation=self.activation,
            **kwargs,
        ).transpose(1, 2)
    hidden_states_B_C = nemotron_modeling.apply_mask_to_padding_states(hidden_states_B_C, attention_mask)
    if is_mamba2_ssd_packed_supported(
        hidden_states_B_C,
        dt,
        A,
        self.num_heads,
        self.head_dim,
        self.n_groups,
        self.ssm_state_size,
        self.chunk_size,
        D=self.D,
        dt_bias=self.dt_bias,
        seq_idx=seq_idx,
    ):
        with torch.autocast(hidden_states_B_C.device.type, enabled=False):
            scan_output = mamba2_chunk_scan_ssd_packed(
                hidden_states_B_C,
                dt,
                A,
                nheads=self.num_heads,
                headdim=self.head_dim,
                ngroups=self.n_groups,
                dstate=self.ssm_state_size,
                chunk_size=self.chunk_size,
                D=self.D,
                dt_bias=self.dt_bias,
                dt_softplus=True,
                dt_limit=self.time_step_limit,
                return_final_states=False,
                seq_idx=seq_idx,
            )
    else:
        gn = self.n_groups * self.ssm_state_size
        x_part, b_part, c_part = torch.split(hidden_states_B_C, [self.intermediate_size, gn, gn], dim=-1)
        scan_output = _document_chunk_scan(
            x_part.view(batch_size, seq_len, self.num_heads, self.head_dim),
            dt,
            A,
            b_part.view(batch_size, seq_len, self.n_groups, self.ssm_state_size),
            c_part.view(batch_size, seq_len, self.n_groups, self.ssm_state_size),
            chunk_size=self.chunk_size,
            D=self.D,
            dt_bias=self.dt_bias,
            initial_states=None,
            dt_softplus=True,
            dt_limit=self.time_step_limit,
            return_final_states=False,
            **kwargs,
        )
    scan_output = self.norm(scan_output.reshape(batch_size, seq_len, -1), gate)
    return _linear_or_skip_recompute_with_lora(self.out_proj, scan_output.to(dtype))


def _patch_mamba_mixer() -> None:
    mixer_cls = nemotron_modeling.NemotronHMamba2Mixer
    original_init, original_forward = mixer_cls.__init__, mixer_cls.forward

    @functools.wraps(original_init)
    def __init__(self, config, *args, **kwargs):
        original_init(self, config, *args, **kwargs)
        # Upstream clamps at ``time_step_min``; both engines apply (0, inf) whether a release declares it or not.
        self.time_step_limit = tuple(config.time_step_limit)

    @functools.wraps(original_forward)
    def forward(self, hidden_states, cache=None, attention_mask=None, **kwargs):
        if not isinstance(self.conv1d, nn.Conv1d):
            raise TypeError(
                f"Nemotron-H's Mamba mixer reads conv1d.weight directly, so the {type(self.conv1d).__name__} on it "
                f"would be bypassed. Leave conv1d out of lora_target_modules; in_proj and out_proj take adapters."
            )
        if (
            cache is None
            and "cache_params" not in kwargs
            and not hasattr(self.conv1d, "_hf_hook")
            and nemotron_modeling.mamba2_chunk_scan is _document_chunk_scan
            and nemotron_modeling.mamba2_split_conv1d_scan_combined is _no_fused_scan
            and uses_mamba2_ssd_kernel()
            and hidden_states.is_cuda
            and hidden_states.dtype in _WARM_DTYPES
        ):
            return _packed_mamba_mixer_forward(self, hidden_states, attention_mask, kwargs)
        if cache is None and "cache_params" in kwargs:
            return original_forward(self, hidden_states, attention_mask=attention_mask, **kwargs)
        return original_forward(self, hidden_states, cache=cache, attention_mask=attention_mask, **kwargs)

    mixer_cls.__init__ = __init__
    setattr(forward, _FUSED_FORWARD_ATTR, True)
    patch_layer_forward(mixer_cls, forward)


def _require_peft_mamba_target_check():
    check = getattr(peft_tuners_utils, "_check_lora_target_modules_mamba", None)
    if check is None:
        raise RuntimeError(
            "peft.tuners.tuners_utils defines no _check_lora_target_modules_mamba in this peft release, but the "
            "toolkit's replacement (apply_nemotron_h_patches) wraps it to let LoRA on Nemotron-H's out_proj past "
            "PEFT's Mamba target check: re-derive it on this release's target check."
        )
    return check


def _patch_peft_mamba_target_check(stock_check) -> None:
    """PEFT refuses LoRA on ``out_proj`` of every Mamba model type, as a fused scan reads its weight past the adapter;
    with that scan pinned off (:func:`_no_fused_scan`) the mixer calls it as a module. ``conv1d`` stays refused."""

    @functools.wraps(stock_check)
    def check(peft_config, model, target_name):
        if target_name == "out_proj" and getattr(getattr(model, "config", None), "model_type", None) == "nemotron_h":
            return
        stock_check(peft_config, model, target_name)

    peft_tuners_utils._check_lora_target_modules_mamba = check


def _patch_radio_layer_scale() -> None:
    """The release stores no ``lambda1`` and neither engine reads one, so a trained value would serve as 1.0. A buffer,
    since an eager load of a checkpoint carrying it would turn a frozen parameter trainable again."""
    scale_cls = radio_modeling.RadioLayerScale
    original_init = scale_cls.__init__

    @functools.wraps(original_init)
    def __init__(self, config):
        original_init(self, config)
        self.register_buffer("lambda1", self._parameters.pop("lambda1").data)

    scale_cls.__init__ = __init__


def _patch_gated_rms_norm() -> None:
    """Fused per-group gated RMSNorm for ``NemotronHRMSNormGated`` on CUDA; falls back to upstream off CUDA, on
    DTensor weights, or when ``HALO_GROUPED_GATED_RMSNORM=0``."""
    norm_cls = nemotron_modeling.NemotronHRMSNormGated
    if getattr(norm_cls.forward, _FUSED_FORWARD_ATTR, False):
        return
    original_forward = norm_cls.forward

    @functools.wraps(original_forward)
    def forward(self, hidden_states, gate=None):
        if is_grouped_gated_rmsnorm_supported(hidden_states, gate, self.weight, self.group_size):
            return grouped_gated_rmsnorm(hidden_states, gate, self.weight, self.group_size, self.variance_epsilon)
        return original_forward(self, hidden_states, gate)

    setattr(forward, _FUSED_FORWARD_ATTR, True)
    patch_layer_forward(norm_cls, forward)


def _patch_mlp_relu2() -> None:
    """Fused ``relu2`` for ``NemotronHMLP`` (shared expert and dense MLP blocks) on CUDA."""
    mlp_cls = nemotron_modeling.NemotronHMLP
    if getattr(mlp_cls.forward, _FUSED_FORWARD_ATTR, False):
        return
    original_forward = mlp_cls.forward

    def _mlp_body(self, x):
        use_relu2 = getattr(self, _IS_RELU2_ATTR, None)
        if use_relu2 is None:
            use_relu2 = is_relu2_activation(getattr(self, "act_fn", None))
            setattr(self, _IS_RELU2_ATTR, use_relu2)
        if use_relu2 and x.is_cuda:
            scope = active_recompute_scope()
            up_out: torch.Tensor | None = None
            n_tokens = x.numel() // x.shape[-1] if x.ndim >= 2 else 0
            up_plain = is_plain_replay_linear(self.up_proj, x)
            up_lora = None if up_plain else _extract_fusable_lora_linear(self.up_proj, x)
            if (
                scope is not None
                and scope.is_reentrant
                and scope.grad_enabled
                and n_tokens >= _NEMOTRON_LINEAR_REPLAY_MIN_TOKENS
                and uses_mamba2_replay()
                and (up_plain or up_lora is not None)
                and not torch.compiler.is_compiling()
                and not torch.is_inference_mode_enabled()
            ):
                up_slot = scope.slot(self, "up_proj_replay")
                if not torch.is_grad_enabled() and not scope.is_recompute:
                    margins = getattr(_nemotron_replay_tls, "margins", None)
                    up_margin = margins["tier3"] if margins is not None else 0
                    if up_plain:
                        up_out = self.up_proj(x)
                        up_lease = _reserve_nemotron_replay_bytes(
                            up_out.device, up_out.nbytes, reserve_margin_bytes=up_margin
                        )
                        if up_lease is not None:
                            up_slot["out"] = (up_out.detach(), up_lease)
                    elif up_lora is not None:
                        up_out, up_h = _run_fused_lora_linear_fwd(x, *up_lora)
                        _, _, _, up_scaling, up_dtype = up_lora
                        up_lease = _reserve_nemotron_replay_bytes(
                            up_out.device, up_out.nbytes + up_h.nbytes, reserve_margin_bytes=up_margin
                        )
                        if up_lease is not None:
                            up_slot["lora_out"] = (up_out.detach(), up_h.detach(), up_scaling, up_dtype, up_lease)
                elif scope.is_recompute and torch.is_grad_enabled():
                    if up_plain:
                        entry = up_slot.pop("out", None)
                        if entry is not None:
                            saved_up, saved_lease = entry
                            if saved_lease is not None:
                                saved_lease.release()
                            expected_shape = (*x.shape[:-1], self.up_proj.weight.shape[0])
                            if (
                                saved_up.shape == expected_shape
                                and saved_up.dtype == x.dtype
                                and saved_up.device == x.device
                            ):
                                up_out = ReplayLinear.apply(x, self.up_proj.weight, saved_up)
                    elif up_lora is not None:
                        entry = up_slot.pop("lora_out", None)
                        if entry is not None:
                            saved_up, saved_h, saved_scaling, saved_dtype, saved_lease = entry
                            if saved_lease is not None:
                                saved_lease.release()
                            base_w, a_w, b_w, scaling, compute_dtype = up_lora
                            expected_shape = (*x.shape[:-1], base_w.shape[0])
                            expected_h_shape = (x.numel() // x.shape[-1], a_w.shape[0])
                            if (
                                not torch.is_anomaly_enabled()
                                and (x.requires_grad or a_w.requires_grad or b_w.requires_grad)
                                and saved_scaling == scaling
                                and saved_dtype == compute_dtype
                                and saved_up.shape == expected_shape
                                and saved_up.dtype == compute_dtype
                                and saved_up.device == x.device
                                and saved_h.shape == expected_h_shape
                                and saved_h.dtype == compute_dtype
                                and saved_h.device == x.device
                            ):
                                up_out = _ReplayLoRALinear.apply(
                                    x, base_w, a_w, b_w, scaling, compute_dtype, saved_up, saved_h
                                )
            if up_out is None:
                if up_lora is not None:
                    if not torch.is_grad_enabled():
                        up_out = _run_fused_lora_linear_fwd(x, *up_lora)[0]
                    elif not torch.is_anomaly_enabled() and (
                        x.requires_grad or up_lora[1].requires_grad or up_lora[2].requires_grad
                    ):
                        norm_src = _pop_nemotron_norm_src(x)
                        if norm_src is not None:
                            up_out = _FusedLoRALinear.apply(x, *up_lora, *norm_src)
                        else:
                            up_out = _FusedLoRALinear.apply(x, *up_lora, None, None, None)
                    else:
                        up_out = self.up_proj(x)
                elif (
                    up_plain
                    and torch.is_grad_enabled()
                    and not torch.is_anomaly_enabled()
                    and self.up_proj.weight.requires_grad
                ):
                    norm_src = _pop_nemotron_norm_src(x)
                    if norm_src is not None:
                        up_out = _NormSourceLinear.apply(x, self.up_proj.weight, *norm_src)
                    else:
                        up_out = self.up_proj(x)
                else:
                    up_out = self.up_proj(x)
            skip_down = is_recompute_skip_target(self.down_proj)
            unckpt_drop_relu2 = (active_recompute_scope() is None or is_adaptive_probe_active()) and (
                up_out.nbytes >= _NEMOTRON_RELU2_DROP_MIN_BYTES or is_adaptive_probe_active()
            )
            if (
                (skip_down or unckpt_drop_relu2)
                and is_plain_replay_linear(self.down_proj, up_out)
                and uses_fused_relu2_kernel()
                and torch.is_grad_enabled()
                and not torch.is_anomaly_enabled()
                and not torch.compiler.is_compiling()
                and not torch.is_inference_mode_enabled()
                and (up_out.requires_grad or self.down_proj.weight.requires_grad)
            ):
                return fused_relu2_down_proj(up_out, self.down_proj.weight, skip_fwd=skip_down)
            return _linear_or_skip_recompute_with_lora(self.down_proj, fused_relu2(up_out))
        if is_recompute_skip_target(self.down_proj):
            return _linear_or_skip_recompute_with_lora(self.down_proj, self.act_fn(self.up_proj(x)))
        return original_forward(self, x)

    @functools.wraps(original_forward)
    def forward(self, x):
        return run_with_shared_overlap(self, x, _mlp_body)

    setattr(forward, _FUSED_FORWARD_ATTR, True)
    patch_layer_forward(mlp_cls, forward)


@functools.cache
def _direct_flash_backend(impl: str):
    """Cache the resolved dense and varlen FlashAttention callables and supported flags per implementation name."""
    (flash_fn, varlen_fn, *_), (process_fn, _) = flash_utils.lazy_import_flash_attention(impl)
    supports = getattr(process_fn, "keywords", None)
    supports = supports.get("supports_mapping") if isinstance(supports, dict) else None
    if not isinstance(supports, dict):
        return None
    return (
        flash_fn,
        varlen_fn,
        bool(supports.get("dropout_p")),
        bool(supports.get("deterministic")),
        bool(supports.get("max_seqlen_q")),
    )


def _is_single_dense_varlen(kwargs: dict, batch_size: int, seq_length: int) -> bool:
    """True when ``kwargs`` carries Halo's single-row ``[0, seq_length]`` varlen markers for an unpacked B=1 batch."""
    cu_q = kwargs.get("cu_seq_lens_q")
    cu_k = kwargs.get("cu_seq_lens_k")
    max_q = kwargs.get("max_length_q")
    max_k = kwargs.get("max_length_k")
    return (
        batch_size == 1
        and isinstance(cu_q, torch.Tensor)
        and isinstance(cu_k, torch.Tensor)
        and cu_q.ndim == 1
        and cu_q.numel() == 2
        and cu_k.ndim == 1
        and cu_k.numel() == 2
        and isinstance(max_q, int)
        and isinstance(max_k, int)
        and max_q == seq_length
        and max_k == seq_length
    )


def _extract_varlen_bounds(kwargs: dict):
    """Return ``(cu_q, cu_k, max_q, max_k)`` when ``kwargs`` holds valid int32 CUDA varlen markers, else ``None``."""
    cu_q = kwargs.get("cu_seq_lens_q")
    cu_k = kwargs.get("cu_seq_lens_k")
    max_q = kwargs.get("max_length_q")
    max_k = kwargs.get("max_length_k")
    if (
        isinstance(cu_q, torch.Tensor)
        and isinstance(cu_k, torch.Tensor)
        and cu_q.ndim == 1
        and cu_k.ndim == 1
        and cu_q.numel() >= 2
        and cu_k.numel() >= 2
        and cu_q.dtype == torch.int32
        and cu_k.dtype == torch.int32
        and cu_q.is_cuda
        and cu_k.is_cuda
        and isinstance(max_q, int)
        and isinstance(max_k, int)
    ):
        return cu_q, cu_k, max_q, max_k
    return None


def _resolve_direct_flash(
    module,
    attn_impl: str,
    attention_mask: torch.Tensor | None,
    batch_size: int,
    seq_length: int,
    hidden_states: torch.Tensor,
    kwargs: dict,
):
    """Return ``(flash_fn, call_kwargs, is_varlen)`` to call dense or varlen BSHD FlashAttention directly on unmasked
    rows, skipping transformers' per-layer wrapper chain and six BSHD<->BHSD transposes per NoPE attention layer."""
    if (
        attention_mask is not None
        or not hidden_states.is_cuda
        or hidden_states.dtype not in (torch.bfloat16, torch.float16)
        or (module.training and module.attention_dropout != 0.0)
        or attn_impl not in _DIRECT_FLASH_IMPLS
    ):
        return None
    has_varlen_keys = False
    if kwargs:
        if kwargs.get("output_attentions"):
            return None
        for key in kwargs:
            if key not in _ALLOWED_DIRECT_FLASH_KWARGS:
                return None
            if key in _SINGLE_DOC_VARLEN_KWARGS:
                has_varlen_keys = True
    if nemotron_modeling.ALL_ATTENTION_FUNCTIONS.get_interface(attn_impl, None) is not flash_attention_forward:
        return None
    backend = _direct_flash_backend(attn_impl)
    if backend is None:
        return None
    flash_fn, varlen_fn, supports_dropout, supports_deterministic, supports_max_seqlen = backend
    call_kwargs = {"causal": module.is_causal, "softmax_scale": module.scaling}
    if supports_dropout:
        call_kwargs["dropout_p"] = 0.0
    if supports_deterministic:
        call_kwargs["deterministic"] = flash_attention_deterministic()

    if has_varlen_keys:
        if _is_single_dense_varlen(kwargs, batch_size, seq_length):
            return flash_fn, call_kwargs, False
        bounds = _extract_varlen_bounds(kwargs)
        if varlen_fn is None or bounds is None:
            return None
        cu_q, cu_k, max_q, max_k = bounds
        call_kwargs["cu_seqlens_q"] = cu_q
        call_kwargs["cu_seqlens_k"] = cu_k
        if supports_max_seqlen:
            call_kwargs["max_seqlen_q"] = max_q
            call_kwargs["max_seqlen_k"] = max_k
        return varlen_fn, call_kwargs, True

    position_ids = kwargs.get("position_ids")
    if position_ids is not None and flash_utils._is_packed_sequence(position_ids, batch_size):
        if varlen_fn is None:
            return None
        (cu_q, cu_k), (max_q, max_k) = flash_utils.prepare_fa_kwargs_from_position_ids(position_ids)
        call_kwargs["cu_seqlens_q"] = cu_q
        call_kwargs["cu_seqlens_k"] = cu_k
        if supports_max_seqlen:
            call_kwargs["max_seqlen_q"] = max_q
            call_kwargs["max_seqlen_k"] = max_k
        return varlen_fn, call_kwargs, True

    if kwargs.get("seq_idx") is not None:
        return None
    return flash_fn, call_kwargs, False


def _try_alias_cat3_dim0_no_grad(w1: torch.Tensor, w2: torch.Tensor, w3: torch.Tensor) -> torch.Tensor | None:
    """Zero-copy dim-0 concatenation view under ``no_grad`` when three 2-D weights sit back-to-back in FSDP2's buffer."""
    if (
        torch.is_grad_enabled()
        or not (w1.is_contiguous() and w2.is_contiguous() and w3.is_contiguous())
        or w1.ndim != 2
        or w2.ndim != 2
        or w3.ndim != 2
        or w1.shape[1] != w2.shape[1]
        or w1.shape[1] != w3.shape[1]
        or w1.dtype != w2.dtype
        or w1.dtype != w3.dtype
        or w1.device != w2.device
        or w1.device != w3.device
    ):
        return None
    storage = w1.untyped_storage()
    s_ptr = storage.data_ptr()
    if (
        s_ptr != w2.untyped_storage().data_ptr()
        or s_ptr != w3.untyped_storage().data_ptr()
        or w1.data_ptr() + w1.nbytes != w2.data_ptr()
        or w2.data_ptr() + w2.nbytes != w3.data_ptr()
    ):
        return None
    out = torch.empty((0,), dtype=w1.dtype, device=w1.device)
    out.set_(
        storage,
        w1.storage_offset(),
        (w1.shape[0] + w2.shape[0] + w3.shape[0], w1.shape[1]),
        (w1.shape[1], 1),
    )
    return out


class _FusedNoPEQKVLinear(torch.autograd.Function):
    """Plain bias-free QKV projections whose backward folds ``d_h_q + d_h_k + d_h_v`` into two cuBLAS ``beta=1``
    ``addmm`` epilogues, saving both ``aten::add`` kernels and two full hidden-state HBM passes per attention layer."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, w_q: torch.Tensor, w_k: torch.Tensor, w_v: torch.Tensor):
        w_qkv = _try_alias_cat3_dim0_no_grad(w_q, w_k, w_v)
        if w_qkv is not None:
            qkv = F.linear(x, w_qkv)
            dq_d, dk_d = w_q.shape[0], w_k.shape[0]
            q = qkv[..., :dq_d]
            k = qkv[..., dq_d : dq_d + dk_d]
            v = qkv[..., dq_d + dk_d :]
        else:
            q = F.linear(x, w_q)
            k = F.linear(x, w_k)
            v = F.linear(x, w_v)
        ctx.save_for_backward(x, w_q, w_k, w_v)
        return q, k, v

    @staticmethod
    @once_differentiable
    def backward(ctx, dq: torch.Tensor, dk: torch.Tensor, dv: torch.Tensor):
        x, w_q, w_k, w_v = ctx.saved_tensors
        hidden = x.shape[-1]
        x2d = x.reshape(-1, hidden)
        dq2d = dq.reshape(-1, w_q.shape[0])
        dk2d = dk.reshape(-1, w_k.shape[0])
        dv2d = dv.reshape(-1, w_v.shape[0])
        need_x = ctx.needs_input_grad[0]
        need_wq = ctx.needs_input_grad[1]
        need_wk = ctx.needs_input_grad[2]
        need_wv = ctx.needs_input_grad[3]
        fuse_kv = (
            (need_x or (need_wk and need_wv))
            and w_k.dtype == w_v.dtype == dk2d.dtype == dv2d.dtype
            and 2 * (w_k.shape[0] + w_v.shape[0]) <= hidden
        )
        w_kv: torch.Tensor | None = None
        if fuse_kv and need_x:
            w_kv = try_alias_cat_dim0_no_grad(w_k, w_v)
            if w_kv is None and x2d.nbytes >= _NOPE_KV_CAT_MIN_X_BYTES and x2d.nbytes >= 4 * (w_k.nbytes + w_v.nbytes):
                w_kv = torch.cat((w_k, w_v), dim=0)
            if w_kv is None:
                fuse_kv = False
        elif fuse_kv and not (x2d.nbytes >= _NOPE_KV_CAT_MIN_X_BYTES and x2d.nbytes >= 4 * (w_k.nbytes + w_v.nbytes)):
            fuse_kv = False
        dx: torch.Tensor | None = None
        dw_q = torch.mm(dq2d.t(), x2d) if need_wq else None
        if fuse_kv:
            g_kv = torch.cat((dk2d, dv2d), dim=1)
            if need_x:
                assert w_kv is not None
                dx = torch.mm(dq2d, w_q)
                torch.addmm(dx, g_kv, w_kv, out=dx)
                dx = dx.view_as(x)
            if need_wk and need_wv:
                dw_kv = torch.mm(g_kv.t(), x2d)
                dk_dim = w_k.shape[0]
                dw_k = dw_kv[:dk_dim].contiguous()
                dw_v = dw_kv[dk_dim:].contiguous()
            else:
                dw_k = torch.mm(dk2d.t(), x2d) if need_wk else None
                dw_v = torch.mm(dv2d.t(), x2d) if need_wv else None
            return dx, dw_q, dw_k, dw_v
        if need_x:
            dx = torch.mm(dq2d, w_q)
            torch.addmm(dx, dk2d, w_k, out=dx)
            torch.addmm(dx, dv2d, w_v, out=dx)
            dx = dx.view_as(x)
        dw_k = torch.mm(dk2d.t(), x2d) if need_wk else None
        dw_v = torch.mm(dv2d.t(), x2d) if need_wv else None
        return dx, dw_q, dw_k, dw_v


class _FusedNoPEQKVLoRA(torch.autograd.Function):
    """Fused bias-free frozen-base PEFT LoRA QKV projections folding all 6 ``dx`` terms via cuBLAS ``addmm_``."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        wq: torch.Tensor,
        aq: torch.Tensor,
        bq: torch.Tensor,
        sq: float,
        wk: torch.Tensor,
        ak: torch.Tensor,
        bk: torch.Tensor,
        sk: float,
        wv: torch.Tensor,
        av: torch.Tensor,
        bv: torch.Tensor,
        sv: float,
        compute_dtype: torch.dtype,
        res_2d: torch.Tensor | None,
        norm_w: torch.Tensor | None,
        rstd: torch.Tensor | None,
    ):
        with torch.autocast("cuda", enabled=False):
            x_2d = _as_contiguous_2d(x, compute_dtype)
            wq_c = wq if wq.dtype == compute_dtype else wq.to(compute_dtype)
            wk_c = wk if wk.dtype == compute_dtype else wk.to(compute_dtype)
            wv_c = wv if wv.dtype == compute_dtype else wv.to(compute_dtype)
            aq_c = aq if aq.dtype == compute_dtype else aq.to(compute_dtype)
            ak_c = ak if ak.dtype == compute_dtype else ak.to(compute_dtype)
            av_c = av if av.dtype == compute_dtype else av.to(compute_dtype)
            bq_c = bq if bq.dtype == compute_dtype else bq.to(compute_dtype)
            bk_c = bk if bk.dtype == compute_dtype else bk.to(compute_dtype)
            bv_c = bv if bv.dtype == compute_dtype else bv.to(compute_dtype)
            a_cat = torch.cat((aq_c, ak_c, av_c), dim=0)
            rq, rk, rv = aq_c.shape[0], ak_c.shape[0], av_c.shape[0]
            h_all = torch.mm(x_2d, a_cat.t())
            hq, hk, hv = h_all.split((rq, rk, rv), dim=-1)
            if x_2d.shape[0] >= _LORA_FIRST_MIN_ROWS:
                q_2d = _scaled_mm(hq, bq_c.t(), sq)
                q_2d.addmm_(x_2d, wq_c.t())
                k_2d = _scaled_mm(hk, bk_c.t(), sk)
                k_2d.addmm_(x_2d, wk_c.t())
                v_2d = _scaled_mm(hv, bv_c.t(), sv)
                v_2d.addmm_(x_2d, wv_c.t())
            else:
                q_2d = torch.mm(x_2d, wq_c.t())
                q_2d.addmm_(hq, bq_c.t(), alpha=sq)
                k_2d = torch.mm(x_2d, wk_c.t())
                k_2d.addmm_(hk, bk_c.t(), alpha=sk)
                v_2d = torch.mm(x_2d, wv_c.t())
                v_2d.addmm_(hv, bv_c.t(), alpha=sv)
        need_x = ctx.needs_input_grad[0]
        need_a = ctx.needs_input_grad[2] or ctx.needs_input_grad[6] or ctx.needs_input_grad[10]
        use_norm_src = need_a and res_2d is not None and norm_w is not None and rstd is not None
        if use_norm_src and x.is_cuda:
            cur_stream = torch.cuda.current_stream(x.device)
            res_2d.record_stream(cur_stream)
            rstd.record_stream(cur_stream)
        ctx.save_for_backward(
            None if (use_norm_src or not need_a) else x_2d,
            hq if ctx.needs_input_grad[3] else None,
            hk if ctx.needs_input_grad[7] else None,
            hv if ctx.needs_input_grad[11] else None,
            wq_c if need_x else None,
            wk_c if need_x else None,
            wv_c if need_x else None,
            a_cat if need_x else None,
            bq_c if (need_x or ctx.needs_input_grad[2]) else None,
            bk_c if (need_x or ctx.needs_input_grad[6]) else None,
            bv_c if (need_x or ctx.needs_input_grad[10]) else None,
            res_2d if use_norm_src else None,
            norm_w if use_norm_src else None,
            rstd if use_norm_src else None,
        )
        ctx.meta = (
            x.shape,
            x.dtype,
            aq.dtype,
            bq.dtype,
            sq,
            ak.dtype,
            bk.dtype,
            sk,
            av.dtype,
            bv.dtype,
            sv,
            compute_dtype,
            (rq, rk, rv),
        )
        lead = x.shape[:-1]
        return q_2d.view(*lead, wq.shape[0]), k_2d.view(*lead, wk.shape[0]), v_2d.view(*lead, wv.shape[0])

    @staticmethod
    @once_differentiable
    def backward(ctx, dq: torch.Tensor, dk: torch.Tensor, dv: torch.Tensor):
        x_2d, hq, hk, hv, wq_c, wk_c, wv_c, a_cat, bq_c, bk_c, bv_c, res_2d, norm_w, rstd = ctx.saved_tensors
        x_shape, x_dtype, aq_dt, bq_dt, sq, ak_dt, bk_dt, sk, av_dt, bv_dt, sv, compute_dtype, ranks = ctx.meta
        need_x = ctx.needs_input_grad[0]
        need_aq, need_bq = ctx.needs_input_grad[2], ctx.needs_input_grad[3]
        need_ak, need_bk = ctx.needs_input_grad[6], ctx.needs_input_grad[7]
        need_av, need_bv = ctx.needs_input_grad[10], ctx.needs_input_grad[11]
        with torch.autocast("cuda", enabled=False):
            dq2 = dq.reshape(-1, dq.shape[-1])
            dk2 = dk.reshape(-1, dk.shape[-1])
            dv2 = dv.reshape(-1, dv.shape[-1])
            if dq2.dtype != compute_dtype:
                dq2 = dq2.to(compute_dtype)
            if dk2.dtype != compute_dtype:
                dk2 = dk2.to(compute_dtype)
            if dv2.dtype != compute_dtype:
                dv2 = dv2.to(compute_dtype)
            dq2 = dq2.contiguous()
            dk2 = dk2.contiguous()
            dv2 = dv2.contiguous()
            gb_q = gb_k = gb_v = ga_q = ga_k = ga_v = dx = None
            if need_bq:
                if sq == 1.0:
                    gb_q = _mm_out_dtype(dq2.t(), hq, bq_dt)
                else:
                    t = _scaled_mm(dq2.t(), hq, sq)
                    gb_q = t if t.dtype == bq_dt else t.to(bq_dt)
            if need_bk:
                if sk == 1.0:
                    gb_k = _mm_out_dtype(dk2.t(), hk, bk_dt)
                else:
                    t = _scaled_mm(dk2.t(), hk, sk)
                    gb_k = t if t.dtype == bk_dt else t.to(bk_dt)
            if need_bv:
                if sv == 1.0:
                    gb_v = _mm_out_dtype(dv2.t(), hv, bv_dt)
                else:
                    t = _scaled_mm(dv2.t(), hv, sv)
                    gb_v = t if t.dtype == bv_dt else t.to(bv_dt)
            dh_q = dh_k = dh_v = None
            if need_x or need_aq:
                dh_q = _scaled_mm(dq2, bq_c, sq)
            if need_x or need_ak:
                dh_k = _scaled_mm(dk2, bk_c, sk)
            if need_x or need_av:
                dh_v = _scaled_mm(dv2, bv_c, sv)
            dh_cat = (
                torch.cat((dh_q, dh_k, dh_v), dim=1)
                if (dh_q is not None and dh_k is not None and dh_v is not None)
                else None
            )
            if (
                (need_aq or need_ak or need_av)
                and x_2d is None
                and res_2d is not None
                and norm_w is not None
                and rstd is not None
            ):
                if res_2d.is_cuda:
                    cur_stream = torch.cuda.current_stream(res_2d.device)
                    res_2d.record_stream(cur_stream)
                    rstd.record_stream(cur_stream)
                x_2d = rms_norm_scale_with_rstd(res_2d, norm_w, rstd, casting_mode="gemma")
                if x_2d.dtype != compute_dtype:
                    x_2d = x_2d.to(compute_dtype)
            if dh_cat is not None and need_aq and need_ak and need_av and aq_dt == ak_dt == av_dt:
                ga_all = _mm_out_dtype(dh_cat.t(), x_2d, aq_dt)
                ga_q, ga_k, ga_v = (p.contiguous() for p in ga_all.split(ranks, dim=0))
            else:
                if need_aq:
                    ga_q = _mm_out_dtype(dh_q.t(), x_2d, aq_dt)
                if need_ak:
                    ga_k = _mm_out_dtype(dh_k.t(), x_2d, ak_dt)
                if need_av:
                    ga_v = _mm_out_dtype(dh_v.t(), x_2d, av_dt)
            if need_x:
                if dh_cat is not None and dq2.shape[0] >= _LORA_FIRST_MIN_ROWS:
                    gx = torch.mm(dh_cat, a_cat)
                    gx.addmm_(dq2, wq_c)
                    gx.addmm_(dk2, wk_c)
                    gx.addmm_(dv2, wv_c)
                else:
                    gx = torch.mm(dq2, wq_c)
                    gx.addmm_(dk2, wk_c)
                    gx.addmm_(dv2, wv_c)
                    if dh_cat is not None:
                        gx.addmm_(dh_cat, a_cat)
                dx = (gx if gx.dtype == x_dtype else gx.to(x_dtype)).view(x_shape)
        return dx, None, ga_q, gb_q, None, None, ga_k, gb_k, None, None, ga_v, gb_v, None, None, None, None, None


class _ReplayNoPEQKVLoRA(torch.autograd.Function):
    """Pass-2 zero-GEMM replay for :class:`_FusedNoPEQKVLoRA`."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        wq: torch.Tensor,
        aq: torch.Tensor,
        bq: torch.Tensor,
        sq: float,
        wk: torch.Tensor,
        ak: torch.Tensor,
        bk: torch.Tensor,
        sk: float,
        wv: torch.Tensor,
        av: torch.Tensor,
        bv: torch.Tensor,
        sv: float,
        compute_dtype: torch.dtype,
        saved_payload: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ):
        q_s, k_s, v_s, hq_s, hk_s, hv_s = saved_payload
        need_x = ctx.needs_input_grad[0]
        need_a = ctx.needs_input_grad[2] or ctx.needs_input_grad[6] or ctx.needs_input_grad[10]
        with torch.autocast("cuda", enabled=False):
            x_2d = _as_contiguous_2d(x, compute_dtype) if need_a else None
            wq_c = (wq if wq.dtype == compute_dtype else wq.to(compute_dtype)) if need_x else None
            wk_c = (wk if wk.dtype == compute_dtype else wk.to(compute_dtype)) if need_x else None
            wv_c = (wv if wv.dtype == compute_dtype else wv.to(compute_dtype)) if need_x else None
            a_cat = None
            if need_x:
                aq_c = aq if aq.dtype == compute_dtype else aq.to(compute_dtype)
                ak_c = ak if ak.dtype == compute_dtype else ak.to(compute_dtype)
                av_c = av if av.dtype == compute_dtype else av.to(compute_dtype)
                a_cat = torch.cat((aq_c, ak_c, av_c), dim=0)
            bq_c = (
                (bq if bq.dtype == compute_dtype else bq.to(compute_dtype))
                if (need_x or ctx.needs_input_grad[2])
                else None
            )
            bk_c = (
                (bk if bk.dtype == compute_dtype else bk.to(compute_dtype))
                if (need_x or ctx.needs_input_grad[6])
                else None
            )
            bv_c = (
                (bv if bv.dtype == compute_dtype else bv.to(compute_dtype))
                if (need_x or ctx.needs_input_grad[10])
                else None
            )
        ctx.save_for_backward(
            x_2d,
            hq_s.detach() if ctx.needs_input_grad[3] else None,
            hk_s.detach() if ctx.needs_input_grad[7] else None,
            hv_s.detach() if ctx.needs_input_grad[11] else None,
            wq_c,
            wk_c,
            wv_c,
            a_cat,
            bq_c,
            bk_c,
            bv_c,
            None,
            None,
            None,
        )
        ctx.meta = (
            x.shape,
            x.dtype,
            aq.dtype,
            bq.dtype,
            sq,
            ak.dtype,
            bk.dtype,
            sk,
            av.dtype,
            bv.dtype,
            sv,
            compute_dtype,
            (aq.shape[0], ak.shape[0], av.shape[0]),
        )
        qv, kv, vv = q_s.detach(), k_s.detach(), v_s.detach()
        return qv.view_as(qv), kv.view_as(kv), vv.view_as(vv)

    @staticmethod
    @once_differentiable
    def backward(ctx, dq: torch.Tensor, dk: torch.Tensor, dv: torch.Tensor):
        return (*_FusedNoPEQKVLoRA.backward(ctx, dq, dk, dv)[:14], None)


def _can_use_fused_qkv_linear(module, hidden_states: torch.Tensor) -> bool:
    q_proj, k_proj, v_proj = module.q_proj, module.k_proj, module.v_proj
    return (
        type(q_proj) is nn.Linear
        and type(k_proj) is nn.Linear
        and type(v_proj) is nn.Linear
        and q_proj.bias is None
        and k_proj.bias is None
        and v_proj.bias is None
        and not (_has_module_hooks(q_proj) or _has_module_hooks(k_proj) or _has_module_hooks(v_proj))
        and q_proj.weight.dtype == hidden_states.dtype
        and k_proj.weight.dtype == hidden_states.dtype
        and v_proj.weight.dtype == hidden_states.dtype
        and not (torch.is_autocast_enabled() and hidden_states.dtype != torch.get_autocast_dtype("cuda"))
        and type(q_proj.weight.data) is torch.Tensor
        and type(k_proj.weight.data) is torch.Tensor
        and type(v_proj.weight.data) is torch.Tensor
    )


def _patch_attention_direct_flash() -> None:
    """Direct BSHD FlashAttention (dense and packed varlen) for ``NemotronHAttention`` (NoPE) on unmasked CUDA rows."""
    attn_cls = nemotron_modeling.NemotronHAttention
    if getattr(attn_cls.forward, _FUSED_FORWARD_ATTR, False):
        return
    original_forward = attn_cls.forward

    @functools.wraps(original_forward)
    def forward(self, hidden_states, attention_mask=None, cache=None, **kwargs):
        if cache is None and "past_key_values" not in kwargs:
            batch_size, seq_len = hidden_states.shape[:2]
            direct = _resolve_direct_flash(
                self,
                self.config._attn_implementation,
                attention_mask,
                batch_size,
                seq_len,
                hidden_states,
                kwargs,
            )
            if direct is not None:
                input_shape = hidden_states.shape[:-1]
                precomp_qkv = getattr(_nemotron_precomp_tls, "qkv", None)
                if precomp_qkv is not None and precomp_qkv[0] == id(self):
                    _nemotron_precomp_tls.qkv = None
                    qkv_packed = precomp_qkv[1]
                    q_raw, k_raw, v_raw = qkv_packed.split(
                        (self.q_proj.weight.shape[0], self.k_proj.weight.shape[0], self.v_proj.weight.shape[0]),
                        dim=-1,
                    )
                elif _can_use_fused_qkv_linear(self, hidden_states):
                    w_q, w_k, w_v = self.q_proj.weight, self.k_proj.weight, self.v_proj.weight
                    scope = active_recompute_scope()
                    n_tokens = hidden_states.numel() // hidden_states.shape[-1] if hidden_states.ndim >= 2 else 0
                    qkv_slot = (
                        scope.slot(self, "nope_qkv_replay")
                        if (
                            scope is not None
                            and scope.is_reentrant
                            and scope.grad_enabled
                            and n_tokens >= _NEMOTRON_LINEAR_REPLAY_MIN_TOKENS
                            and uses_mamba2_replay()
                            and is_plain_replay_linear(self.q_proj, hidden_states)
                            and is_plain_replay_linear(self.k_proj, hidden_states)
                            and is_plain_replay_linear(self.v_proj, hidden_states)
                            and not torch.compiler.is_compiling()
                            and not torch.is_inference_mode_enabled()
                        )
                        else None
                    )
                    if not torch.is_grad_enabled():
                        w_qkv = _try_alias_cat3_dim0_no_grad(w_q, w_k, w_v)
                        if w_qkv is not None:
                            qkv = F.linear(hidden_states, w_qkv)
                            dq_d, dk_d = w_q.shape[0], w_k.shape[0]
                            q_raw = qkv[..., :dq_d]
                            k_raw = qkv[..., dq_d : dq_d + dk_d]
                            v_raw = qkv[..., dq_d + dk_d :]
                        else:
                            q_raw, k_raw, v_raw = (
                                F.linear(hidden_states, w_q),
                                F.linear(hidden_states, w_k),
                                F.linear(hidden_states, w_v),
                            )
                        if qkv_slot is not None and scope is not None and not scope.is_recompute:
                            qkv_bytes = q_raw.nbytes + k_raw.nbytes + v_raw.nbytes
                            margins = getattr(_nemotron_replay_tls, "margins", None)
                            qkv_margin = margins["tier4"] if margins is not None else 0
                            qkv_lease = _reserve_nemotron_replay_bytes(
                                hidden_states.device, qkv_bytes, reserve_margin_bytes=qkv_margin
                            )
                            if qkv_lease is not None:
                                qkv_slot["qkv"] = (q_raw.detach(), k_raw.detach(), v_raw.detach(), qkv_lease)
                    else:
                        replayed_qkv = None
                        if qkv_slot is not None and scope is not None and scope.is_recompute:
                            entry = qkv_slot.pop("qkv", None)
                            if entry is not None:
                                q_s, k_s, v_s, qkv_lease = entry
                                if qkv_lease is not None:
                                    qkv_lease.release()
                                if (
                                    q_s.shape == (*input_shape, w_q.shape[0])
                                    and k_s.shape == (*input_shape, w_k.shape[0])
                                    and v_s.shape == (*input_shape, w_v.shape[0])
                                    and q_s.dtype == hidden_states.dtype
                                    and q_s.device == hidden_states.device
                                ):
                                    replayed_qkv = ReplayTripleLinear.apply(
                                        hidden_states, w_q, w_k, w_v, q_s, k_s, v_s
                                    )
                        if replayed_qkv is not None:
                            q_raw, k_raw, v_raw = replayed_qkv
                        else:
                            q_raw, k_raw, v_raw = _FusedNoPEQKVLinear.apply(hidden_states, w_q, w_k, w_v)
                else:
                    lq = _extract_fusable_lora_linear(self.q_proj, hidden_states)
                    lk = _extract_fusable_lora_linear(self.k_proj, hidden_states) if lq is not None else None
                    lv = _extract_fusable_lora_linear(self.v_proj, hidden_states) if lk is not None else None
                    if lq is not None and lk is not None and lv is not None and lq[4] == lk[4] == lv[4]:
                        wq, aq, bq, sq, cdt = lq
                        wk, ak, bk, sk, _ = lk
                        wv, av, bv, sv, _ = lv
                        scope = active_recompute_scope()
                        n_tokens = hidden_states.numel() // hidden_states.shape[-1] if hidden_states.ndim >= 2 else 0
                        qkv_slot = (
                            scope.slot(self, "nope_qkv_lora_replay")
                            if (
                                scope is not None
                                and scope.is_reentrant
                                and scope.grad_enabled
                                and n_tokens >= _NEMOTRON_LINEAR_REPLAY_MIN_TOKENS
                                and uses_mamba2_replay()
                                and not torch.compiler.is_compiling()
                                and not torch.is_inference_mode_enabled()
                            )
                            else None
                        )
                        if not torch.is_grad_enabled():
                            q_raw, k_raw, v_raw, hq, hk, hv = _run_fused_qkv_lora_fwd_no_grad(
                                hidden_states, wq, aq, bq, sq, wk, ak, bk, sk, wv, av, bv, sv, cdt
                            )
                            if qkv_slot is not None and scope is not None and not scope.is_recompute:
                                prev_qkv = qkv_slot.pop("lora_qkv", None)
                                if prev_qkv is not None and prev_qkv[-1] is not None:
                                    prev_qkv[-1].release()
                                qkv_bytes = (
                                    q_raw.nbytes + k_raw.nbytes + v_raw.nbytes + hq.nbytes + hk.nbytes + hv.nbytes
                                )
                                margins = getattr(_nemotron_replay_tls, "margins", None)
                                qkv_margin = margins["tier4"] if margins is not None else 0
                                qkv_lease = _reserve_nemotron_replay_bytes(
                                    hidden_states.device, qkv_bytes, reserve_margin_bytes=qkv_margin
                                )
                                if qkv_lease is not None:
                                    qkv_slot["lora_qkv"] = (
                                        (
                                            q_raw.detach(),
                                            k_raw.detach(),
                                            v_raw.detach(),
                                            hq.detach(),
                                            hk.detach(),
                                            hv.detach(),
                                        ),
                                        (sq, sk, sv, cdt),
                                        qkv_lease,
                                    )
                        else:
                            replayed_qkv = None
                            if qkv_slot is not None and scope is not None and scope.is_recompute:
                                entry = qkv_slot.pop("lora_qkv", None)
                                if entry is not None:
                                    payload, saved_meta, qkv_lease = entry
                                    if qkv_lease is not None:
                                        qkv_lease.release()
                                    q_s, k_s, v_s, hq_s, hk_s, hv_s = payload
                                    if (
                                        not torch.is_anomaly_enabled()
                                        and (
                                            hidden_states.requires_grad
                                            or aq.requires_grad
                                            or bq.requires_grad
                                            or ak.requires_grad
                                            or bk.requires_grad
                                            or av.requires_grad
                                            or bv.requires_grad
                                        )
                                        and saved_meta == (sq, sk, sv, cdt)
                                        and q_s.shape == (*input_shape, wq.shape[0])
                                        and k_s.shape == (*input_shape, wk.shape[0])
                                        and v_s.shape == (*input_shape, wv.shape[0])
                                        and hq_s.shape == (n_tokens, aq.shape[0])
                                        and hk_s.shape == (n_tokens, ak.shape[0])
                                        and hv_s.shape == (n_tokens, av.shape[0])
                                        and q_s.device == hidden_states.device
                                        and q_s.dtype == cdt
                                    ):
                                        replayed_qkv = _ReplayNoPEQKVLoRA.apply(
                                            hidden_states,
                                            wq,
                                            aq,
                                            bq,
                                            sq,
                                            wk,
                                            ak,
                                            bk,
                                            sk,
                                            wv,
                                            av,
                                            bv,
                                            sv,
                                            cdt,
                                            payload,
                                        )
                            if replayed_qkv is not None:
                                q_raw, k_raw, v_raw = replayed_qkv
                            else:
                                norm_src = _pop_nemotron_norm_src(hidden_states)
                                if norm_src is not None:
                                    q_raw, k_raw, v_raw = _FusedNoPEQKVLoRA.apply(
                                        hidden_states, wq, aq, bq, sq, wk, ak, bk, sk, wv, av, bv, sv, cdt, *norm_src
                                    )
                                else:
                                    q_raw, k_raw, v_raw = _FusedNoPEQKVLoRA.apply(
                                        hidden_states,
                                        wq,
                                        aq,
                                        bq,
                                        sq,
                                        wk,
                                        ak,
                                        bk,
                                        sk,
                                        wv,
                                        av,
                                        bv,
                                        sv,
                                        cdt,
                                        None,
                                        None,
                                        None,
                                    )
                    else:
                        q_raw, k_raw, v_raw = (
                            self.q_proj(hidden_states),
                            self.k_proj(hidden_states),
                            self.v_proj(hidden_states),
                        )
                flash_fn, call_kwargs, is_varlen = direct
                if is_varlen:
                    total_tokens = batch_size * seq_len
                    query_states = q_raw.reshape(total_tokens, -1, self.head_dim)
                    key_states = k_raw.reshape(total_tokens, -1, self.head_dim)
                    value_states = v_raw.reshape(total_tokens, -1, self.head_dim)
                    attn_output = run_replayed_direct_flash(
                        self,
                        self.config._attn_implementation,
                        flash_fn,
                        query_states,
                        key_states,
                        value_states,
                        call_kwargs,
                    )
                else:
                    hidden_shape = (*input_shape, -1, self.head_dim)
                    query_states = q_raw.reshape(hidden_shape)
                    key_states = k_raw.reshape(hidden_shape)
                    value_states = v_raw.reshape(hidden_shape)
                    attn_output = run_replayed_direct_flash(
                        self,
                        self.config._attn_implementation,
                        flash_fn,
                        query_states,
                        key_states,
                        value_states,
                        call_kwargs,
                    )
                attn_output = attn_output.reshape(*input_shape, -1)
                if not attn_output.is_contiguous():
                    attn_output = attn_output.contiguous()
                return _linear_or_skip_recompute_with_lora(self.o_proj, attn_output), None
        return original_forward(self, hidden_states, attention_mask=attention_mask, cache=cache, **kwargs)

    setattr(forward, _FUSED_FORWARD_ATTR, True)
    patch_layer_forward(attn_cls, forward)


def _patch_recurrent_attention_mask() -> None:
    """Memoize ``create_recurrent_attention_mask`` on all-ones 2-D masks so ``NemotronHModel.forward`` does not run an
    unmemoized ``torch.all(attention_mask == 1)`` sync behind the ``embeddings`` FSDP2 all-gather."""
    original = nemotron_modeling.create_recurrent_attention_mask
    if getattr(original, _FUSED_FORWARD_ATTR, False):
        return

    @torch.compiler.disable
    @functools.wraps(original)
    def memoized(config, inputs_embeds, attention_mask, cache=None, **kwargs):
        past_key_values = kwargs.get("past_key_values")
        if (
            cache is None
            and past_key_values is None
            and attention_mask is not None
            and torch.is_tensor(attention_mask)
            and attention_mask.ndim == 2
            and attention_mask.shape[1] == inputs_embeds.shape[1]
            and is_memoized_all_ones_mask(attention_mask)
        ):
            return None
        if cache is None and "past_key_values" in kwargs:
            result = original(config, inputs_embeds, attention_mask, **kwargs)
        else:
            result = original(config, inputs_embeds, attention_mask, cache=cache, **kwargs)
        if (
            result is None
            and cache is None
            and past_key_values is None
            and attention_mask is not None
            and torch.is_tensor(attention_mask)
            and attention_mask.ndim == 2
            and attention_mask.shape[1] == inputs_embeds.shape[1]
        ):
            mark_all_ones_mask(attention_mask)
        return result

    setattr(memoized, _FUSED_FORWARD_ATTR, True)
    nemotron_modeling.create_recurrent_attention_mask = memoized


@functools.cache
def _device_total_memory(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).total_memory


def _is_rng_free_block(block: nn.Module) -> bool:
    if torch.nn.modules.module._global_forward_hooks or torch.nn.modules.module._global_forward_pre_hooks:
        return False
    mixer = getattr(block, "mixer", None)
    if getattr(mixer, "attention_dropout", 0.0) != 0 or getattr(mixer, "router_jitter_noise", 0.0) != 0:
        return False
    for mod in block.modules():
        if isinstance(mod, nn.modules.dropout._DropoutNd) and mod.p > 0:
            return False
        if getattr(mod, "stochastic_rounding", False):
            return False
        for hook_map in (mod._forward_hooks, mod._forward_pre_hooks):
            for hook in hook_map.values():
                if is_non_chaining_hook(hook):
                    return False
    return True


def _install_rng_free_ckpt(block: nn.Module) -> None:
    """Wrap an RNG-free ``NemotronHBlock``'s default checkpoint callable with ``preserve_rng_state=False`` so
    reentrant GC skips 104 per-step CPU/CUDA RNG state saves/restores without overriding explicit caller kwargs."""
    if torch.compiler.is_compiling() or not getattr(block, "gradient_checkpointing", False):
        return
    ckpt = getattr(block, "_gradient_checkpointing_func", None)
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
    if not is_default_ckpt or not _is_rng_free_block(block):
        return

    @functools.wraps(ckpt)
    def _ckpt_no_rng(*args, **kwargs):
        if (
            "preserve_rng_state" not in kwargs
            and not torch.nn.modules.module._global_forward_hooks
            and not torch.nn.modules.module._global_forward_pre_hooks
            and has_only_chaining_safe_hooks(block)
        ):
            kwargs["preserve_rng_state"] = False
        return ckpt(*args, **kwargs)

    if hasattr(ckpt, "_ep_scoped"):
        _ckpt_no_rng._ep_scoped = ckpt._ep_scoped
    setattr(_ckpt_no_rng, _NO_RNG_CKPT_ATTR, True)
    block._gradient_checkpointing_func = _ckpt_no_rng


def _can_fuse_residual_norm(norm: nn.Module, residual: torch.Tensor, delta: torch.Tensor) -> bool:
    if not isinstance(norm, nemotron_modeling.NemotronHRMSNorm):
        return False
    weight = getattr(norm, "weight", None)
    if (
        weight is None
        or _has_module_hooks(norm)
        or residual.dtype != delta.dtype
        or residual.dtype != weight.dtype
        or residual.shape != delta.shape
    ):
        return False
    return supports_residual_add_rms_norm(residual, weight, casting_mode="gemma")


def _can_chain_inter_layer_residuals(layers: nn.ModuleList, hidden_states: torch.Tensor) -> bool:
    """True when chaining ``(residual, mixer_out)`` across interior checkpointed boundaries fits comfortably in VRAM."""
    n_ckpt = (
        sum(1 for layer in layers[1:] if getattr(layer, "gradient_checkpointing", False))
        if torch.is_grad_enabled()
        else 0
    )
    if n_ckpt == 0:
        return True
    extra_bytes = n_ckpt * hidden_states.numel() * hidden_states.element_size()
    dev_idx = hidden_states.device.index or 0
    try:
        total_mem = _device_total_memory(dev_idx)
        reserved = torch.cuda.memory_reserved(dev_idx)
        allocated = torch.cuda.memory_allocated(dev_idx)
    except RuntimeError:
        return False
    if total_mem - allocated < extra_bytes + _INTER_LAYER_CHAIN_MIN_FREE_BYTES:
        return False
    if extra_bytes > min(total_mem // 10, _INTER_LAYER_CHAIN_MAX_EXTRA_BYTES):
        return False
    if reserved < total_mem // 2:
        return (total_mem - allocated) >= extra_bytes + _INTER_LAYER_CHAIN_STEP1_MIN_FREE_BYTES
    return (total_mem - reserved) >= extra_bytes + _INTER_LAYER_CHAIN_STEP2_MARGIN_BYTES


def _can_skip_recompute_terminal(
    block: nn.Module, cache, use_cache: bool, kwargs: dict, *, scope=None
) -> tuple[bool, int]:
    """Whether ``block`` is in a scoped reentrant checkpoint recompute whose output tensor is discarded by autograd,
    paired with the ``id()`` of the terminal ``nn.Linear`` eligible to skip its forward GEMM (or ``0``)."""
    if scope is None:
        scope = active_recompute_scope()
    if (
        scope is None
        or not scope.is_recompute
        or not scope.is_reentrant
        or not block.training
        or not torch.is_grad_enabled()
        or not getattr(block, "gradient_checkpointing", False)
        or not getattr(getattr(block, "_gradient_checkpointing_func", None), "_ep_scoped", False)
        or cache is not None
        or use_cache
        or "past_key_values" in kwargs
        or "cache_params" in kwargs
        or kwargs.get("output_hidden_states")
        or kwargs.get("output_attentions")
        or kwargs.get("output_router_logits")
        or getattr(getattr(block, "config", None), "output_hidden_states", False)
        or getattr(getattr(block, "config", None), "output_attentions", False)
        or getattr(getattr(block, "config", None), "output_router_logits", False)
        or torch.compiler.is_compiling()
        or torch.is_anomaly_enabled()
        or not has_only_chaining_safe_hooks(block)
        or not has_only_chaining_safe_hooks(block.mixer)
    ):
        return False, 0

    mixer = block.mixer
    target: nn.Module | None = None
    if isinstance(mixer, nemotron_modeling.NemotronHMamba2Mixer):
        target = getattr(mixer, "out_proj", None)
    elif isinstance(mixer, nemotron_modeling.NemotronHAttention):
        target = getattr(mixer, "o_proj", None)
    elif isinstance(mixer, nemotron_modeling.NemotronHMLP):
        target = getattr(mixer, "down_proj", None)
    elif (
        type(mixer).__name__ in ("EPNemotronHMoELayer", "NemotronHMoE")
        and not hasattr(mixer, "shared_expert_gate")
        and getattr(mixer, "_output_scale", 1.0) == 1.0
    ):
        shared = getattr(mixer, "shared_experts", None)
        if isinstance(shared, nemotron_modeling.NemotronHMLP) and not _has_module_hooks(shared):
            target = getattr(shared, "down_proj", None)

    if target is not None and (
        (
            type(target) is nn.Linear
            and "forward" not in target.__dict__
            and target.bias is None
            and not _has_module_hooks(target)
        )
        or _is_candidate_lora_terminal(target)
    ):
        return True, id(target)
    return True, 0


def _latent_skip_linear_forward(self: nn.Linear, x: torch.Tensor) -> torch.Tensor:
    state = getattr(_nemotron_latent_skip_tls, "state", None)
    if state is None:
        return nn.Linear.forward(self, x)
    mod_id = id(self)
    is_fc1 = mod_id == state["fc1_id"]
    if not is_fc1 and mod_id != state["fc2_id"]:
        return nn.Linear.forward(self, x)
    w = self.weight
    if (
        self.bias is not None
        or _has_module_hooks(self)
        or type(x) is not torch.Tensor
        or type(w) not in (torch.Tensor, nn.Parameter)
        or hasattr(w, "_local_tensor")
        or type(w.data) is not torch.Tensor
        or not x.is_cuda
        or not w.is_cuda
        or w.device != x.device
        or w.dtype != x.dtype
        or not w.is_contiguous()
        or w.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or (torch.is_autocast_enabled("cuda") and w.dtype != torch.get_autocast_dtype("cuda"))
        or not torch.is_grad_enabled()
        or not (x.requires_grad or w.requires_grad)
        or torch.compiler.is_compiling()
        or torch.is_anomaly_enabled()
        or is_cuda_stream_capturing()
    ):
        return nn.Linear.forward(self, x)
    if is_fc1:
        return SkipFwdLinearZeroAlloc.apply(x, w)
    return SkipFwdLinear.apply(x, w)


setattr(_latent_skip_linear_forward, _LATENT_SKIP_FWD_ATTR, True)


def _ensure_latent_skip_linear(linear: nn.Module | None, ref_tensor: torch.Tensor) -> bool:
    """Idempotently install the deepcopy-safe bound Pass-2 zero-VRAM skip forward on a plain MoE latent projection."""
    if linear is None:
        return False
    if getattr(linear.forward, _LATENT_SKIP_FWD_ATTR, False):
        return True
    if not is_plain_replay_linear(linear, ref_tensor):
        return False
    linear.forward = MethodType(_latent_skip_linear_forward, linear)
    return True


def _can_fuse_unchained_norm(norm: nn.Module, x: torch.Tensor) -> bool:
    return (
        isinstance(norm, nemotron_modeling.NemotronHRMSNorm)
        and "forward" not in vars(norm)
        and not _has_module_hooks(norm)
        and x.dtype == norm.weight.dtype
        and norm.weight.shape == (x.shape[-1],)
        and supports_fused_rms_norm(x, norm.weight)
        and uses_fused_rms_norm(x, norm.weight, casting_mode="gemma")
    )


def _can_fuse_norm_in_proj(block: nn.Module, hidden_states: torch.Tensor, attention_mask, cache, kwargs: dict) -> bool:
    mixer = block.mixer
    return (
        block.block_type == "linear_attention"
        and type(mixer) is nemotron_modeling.NemotronHMamba2Mixer
        and "forward" not in vars(mixer)
        and getattr(type(mixer).forward, _FUSED_FORWARD_ATTR, False)
        and not _has_module_hooks(mixer)
        and isinstance(mixer.conv1d, nn.Conv1d)
        and not hasattr(mixer.conv1d, "_hf_hook")
        and attention_mask is None
        and cache is None
        and "cache_params" not in kwargs
        and nemotron_modeling.mamba2_chunk_scan is _document_chunk_scan
        and nemotron_modeling.mamba2_split_conv1d_scan_combined is _no_fused_scan
        and uses_mamba2_ssd_kernel()
        and hidden_states.dtype in _WARM_DTYPES
        and is_plain_replay_linear(mixer.in_proj, hidden_states)
        and mixer.in_proj.weight.shape[1] == hidden_states.shape[-1]
    )


def _can_fuse_norm_qkv(
    block: nn.Module,
    hidden_states: torch.Tensor,
    attention_mask,
    cache,
    position_ids,
    use_cache: bool,
    kwargs: dict,
) -> bool:
    mixer = block.mixer
    if (
        block.block_type != "full_attention"
        or type(mixer) is not nemotron_modeling.NemotronHAttention
        or "forward" in vars(mixer)
        or not getattr(type(mixer).forward, _FUSED_FORWARD_ATTR, False)
        or _has_module_hooks(mixer)
        or cache is not None
        or use_cache
        or "past_key_values" in kwargs
        or not _can_use_fused_qkv_linear(mixer, hidden_states)
        or not (
            is_plain_replay_linear(mixer.q_proj, hidden_states)
            and is_plain_replay_linear(mixer.k_proj, hidden_states)
            and is_plain_replay_linear(mixer.v_proj, hidden_states)
        )
    ):
        return False
    attn_kwargs = {**kwargs, "position_ids": position_ids, "use_cache": use_cache}
    return (
        _resolve_direct_flash(
            mixer,
            mixer.config._attn_implementation,
            attention_mask,
            hidden_states.shape[0],
            hidden_states.shape[1],
            hidden_states,
            attn_kwargs,
        )
        is not None
    )


def _patch_block_and_model() -> None:
    """Fuse chained ``prev_res + prev_mixer_out`` with ``NemotronHBlock.norm`` and ``NemotronHModel.norm_f``,
    install ``preserve_rng_state=False`` on RNG-free checkpointed blocks, and skip redundant mask creation."""
    block_cls = nemotron_modeling.NemotronHBlock
    if not getattr(block_cls.forward, _FUSED_FORWARD_ATTR, False):
        orig_block_forward = block_cls.forward

        def _block_forward_impl(
            self,
            hidden_states,
            cache=None,
            attention_mask=None,
            position_ids=None,
            use_cache=False,
            prev_mixer_out=None,
            **kwargs,
        ):
            return_residual_pair = kwargs.pop("_return_residual_pair", False)
            layer_in = hidden_states
            scope = active_recompute_scope()
            unckpt_norm_drop = (
                (scope is None or is_adaptive_probe_active())
                and torch.is_grad_enabled()
                and hidden_states.is_cuda
                and (
                    (hidden_states.numel() // hidden_states.shape[-1]) >= _NEMOTRON_RECOMPUTE_DROP_MIN_TOKENS
                    or is_adaptive_probe_active()
                )
                and not torch.compiler.is_compiling()
                and not torch.is_inference_mode_enabled()
                and not torch.is_anomaly_enabled()
            )
            precomp_in_proj: torch.Tensor | None = None
            precomp_qkv: torch.Tensor | None = None
            norm_src_entry = None
            if prev_mixer_out is not None:
                if _can_fuse_residual_norm(self.norm, hidden_states, prev_mixer_out):
                    if unckpt_norm_drop and _can_fuse_norm_in_proj(self, hidden_states, attention_mask, cache, kwargs):
                        residual, precomp_in_proj = fused_residual_add_rms_norm_stacked_linear(
                            hidden_states,
                            prev_mixer_out,
                            self.norm.weight,
                            self.norm.variance_epsilon,
                            (self.mixer.in_proj.weight,),
                            casting_mode="gemma",
                        )
                        hidden_states = residual
                    elif unckpt_norm_drop and _can_fuse_norm_qkv(
                        self, hidden_states, attention_mask, cache, position_ids, use_cache, kwargs
                    ):
                        residual, precomp_qkv = fused_residual_add_rms_norm_stacked_linear(
                            hidden_states,
                            prev_mixer_out,
                            self.norm.weight,
                            self.norm.variance_epsilon,
                            (self.mixer.q_proj.weight, self.mixer.k_proj.weight, self.mixer.v_proj.weight),
                            casting_mode="gemma",
                        )
                        hidden_states = residual
                    elif unckpt_norm_drop:
                        rstd_slot: dict[str, torch.Tensor] = {}
                        residual, hidden_states = residual_add_rms_norm(
                            hidden_states,
                            prev_mixer_out,
                            self.norm.weight,
                            self.norm.variance_epsilon,
                            casting_mode="gemma",
                            rstd_slot=rstd_slot,
                        )
                        if "rstd" in rstd_slot and residual.is_contiguous():
                            norm_src_entry = (
                                hidden_states.data_ptr(),
                                hidden_states._version,
                                residual.detach().reshape(-1, residual.shape[-1]),
                                self.norm.weight,
                                rstd_slot["rstd"],
                                hidden_states.dtype,
                            )
                    else:
                        n_tokens_norm = (
                            hidden_states.numel() // hidden_states.shape[-1]
                            if hidden_states.ndim >= 2 and hidden_states.shape[-1] > 0
                            else 0
                        )
                        can_norm_replay = (
                            scope is not None
                            and scope.is_reentrant
                            and scope.grad_enabled
                            and uses_mamba2_replay()
                            and n_tokens_norm >= _NEMOTRON_LINEAR_REPLAY_MIN_TOKENS
                            and not torch.compiler.is_compiling()
                            and not torch.is_inference_mode_enabled()
                            and not torch.is_anomaly_enabled()
                            and not (hidden_states.is_cuda and is_cuda_stream_capturing())
                        )
                        norm_slot = scope.slot(self, "nemotron_norm_replay") if can_norm_replay else None
                        replayed_norm = False
                        if norm_slot is not None and scope.is_recompute and torch.is_grad_enabled():
                            norm_entry = norm_slot.pop("chained_norm", None)
                            if norm_entry is not None:
                                saved_res, saved_norm_out, saved_rstd, norm_lease = norm_entry
                                if norm_lease is not None:
                                    norm_lease.release()
                                if (
                                    saved_res.shape == hidden_states.shape
                                    and saved_res.dtype == hidden_states.dtype
                                    and saved_res.device == hidden_states.device
                                    and saved_rstd.shape == (n_tokens_norm,)
                                    and saved_rstd.dtype == torch.float32
                                    and saved_rstd.device == hidden_states.device
                                    and (
                                        hidden_states.requires_grad
                                        or prev_mixer_out.requires_grad
                                        or self.norm.weight.requires_grad
                                    )
                                ):
                                    if (
                                        saved_norm_out is not None
                                        and saved_norm_out.shape == hidden_states.shape
                                        and saved_norm_out.dtype == hidden_states.dtype
                                        and saved_norm_out.device == hidden_states.device
                                    ):
                                        residual, hidden_states = replay_residual_add_rms_norm_full(
                                            hidden_states,
                                            prev_mixer_out,
                                            self.norm.weight,
                                            saved_res,
                                            saved_norm_out,
                                            saved_rstd,
                                            casting_mode="gemma",
                                        )
                                    else:
                                        residual, hidden_states = replay_residual_add_rms_norm(
                                            hidden_states,
                                            prev_mixer_out,
                                            self.norm.weight,
                                            saved_res,
                                            saved_rstd,
                                            casting_mode="gemma",
                                        )
                                    replayed_norm = True
                        if not replayed_norm:
                            if norm_slot is not None and not scope.is_recompute and not torch.is_grad_enabled():
                                prev_n = norm_slot.pop("chained_norm", None)
                                if prev_n is not None and prev_n[-1] is not None:
                                    prev_n[-1].release()
                                residual, hidden_states, norm_rstd = residual_add_rms_norm_with_rstd(
                                    hidden_states,
                                    prev_mixer_out,
                                    self.norm.weight,
                                    self.norm.variance_epsilon,
                                    casting_mode="gemma",
                                )
                                margins = getattr(_nemotron_replay_tls, "margins", None)
                                full_norm_margin = margins["tier5"] if margins is not None else 0
                                norm_lease = _reserve_nemotron_replay_bytes(
                                    residual.device,
                                    residual.nbytes + hidden_states.nbytes + norm_rstd.nbytes,
                                    reserve_margin_bytes=full_norm_margin,
                                )
                                if norm_lease is not None:
                                    norm_slot["chained_norm"] = (
                                        residual.detach(),
                                        hidden_states.detach(),
                                        norm_rstd.detach(),
                                        norm_lease,
                                    )
                                else:
                                    norm_margin = margins["tier4"] if margins is not None else 0
                                    norm_lease = _reserve_nemotron_replay_bytes(
                                        residual.device,
                                        residual.nbytes + norm_rstd.nbytes,
                                        reserve_margin_bytes=norm_margin,
                                    )
                                    if norm_lease is not None:
                                        norm_slot["chained_norm"] = (
                                            residual.detach(),
                                            None,
                                            norm_rstd.detach(),
                                            norm_lease,
                                        )
                            else:
                                residual, hidden_states = residual_add_rms_norm(
                                    hidden_states,
                                    prev_mixer_out,
                                    self.norm.weight,
                                    self.norm.variance_epsilon,
                                    casting_mode="gemma",
                                )
                else:
                    residual = hidden_states + prev_mixer_out
                    norm_dtype = self.norm.weight.dtype
                    hidden_states = self.norm(
                        residual if residual.dtype == norm_dtype else residual.to(dtype=norm_dtype)
                    )
            else:
                norm_dtype = self.norm.weight.dtype
                norm_in = hidden_states if hidden_states.dtype == norm_dtype else hidden_states.to(dtype=norm_dtype)
                if unckpt_norm_drop and _can_fuse_unchained_norm(self.norm, hidden_states):
                    if _can_fuse_norm_in_proj(self, hidden_states, attention_mask, cache, kwargs):
                        residual, precomp_in_proj = fused_rms_norm_stacked_linear(
                            hidden_states,
                            self.norm.weight,
                            self.norm.variance_epsilon,
                            (self.mixer.in_proj.weight,),
                            casting_mode="gemma",
                        )
                        hidden_states = residual
                    elif _can_fuse_norm_qkv(
                        self, hidden_states, attention_mask, cache, position_ids, use_cache, kwargs
                    ):
                        residual, precomp_qkv = fused_rms_norm_stacked_linear(
                            hidden_states,
                            self.norm.weight,
                            self.norm.variance_epsilon,
                            (self.mixer.q_proj.weight, self.mixer.k_proj.weight, self.mixer.v_proj.weight),
                            casting_mode="gemma",
                        )
                        hidden_states = residual
                    else:
                        rstd_slot = {}
                        hidden_states, residual = fused_rms_norm_with_residual(
                            hidden_states,
                            self.norm.weight,
                            self.norm.variance_epsilon,
                            casting_mode="gemma",
                            rstd_slot=rstd_slot,
                        )
                        if "rstd" in rstd_slot and residual.is_contiguous():
                            norm_src_entry = (
                                hidden_states.data_ptr(),
                                hidden_states._version,
                                residual.detach().reshape(-1, residual.shape[-1]),
                                self.norm.weight,
                                rstd_slot["rstd"],
                                hidden_states.dtype,
                            )
                else:
                    n_tokens_norm = (
                        norm_in.numel() // norm_in.shape[-1] if norm_in.ndim >= 2 and norm_in.shape[-1] > 0 else 0
                    )
                    can_unchained_replay = (
                        scope is not None
                        and scope.is_reentrant
                        and scope.grad_enabled
                        and uses_mamba2_replay()
                        and n_tokens_norm >= _NEMOTRON_LINEAR_REPLAY_MIN_TOKENS
                        and hidden_states.dtype == norm_dtype
                        and _can_fuse_unchained_norm(self.norm, norm_in)
                        and not torch.compiler.is_compiling()
                        and not torch.is_inference_mode_enabled()
                        and not torch.is_anomaly_enabled()
                        and not (norm_in.is_cuda and is_cuda_stream_capturing())
                    )
                    u_slot = scope.slot(self, "nemotron_unchained_norm_replay") if can_unchained_replay else None
                    replayed_u = False
                    if u_slot is not None and scope.is_recompute and torch.is_grad_enabled():
                        u_entry = u_slot.pop("unchained_rstd", None)
                        if u_entry is not None:
                            saved_rstd, u_lease = u_entry
                            if u_lease is not None:
                                u_lease.release()
                            if (
                                saved_rstd.shape == (n_tokens_norm,)
                                and saved_rstd.dtype == torch.float32
                                and saved_rstd.device == norm_in.device
                                and (norm_in.requires_grad or self.norm.weight.requires_grad)
                            ):
                                hidden_states, residual = replay_fused_rms_norm_with_residual(
                                    norm_in, self.norm.weight, saved_rstd, casting_mode="gemma"
                                )
                                replayed_u = True
                    if not replayed_u:
                        if u_slot is not None and not scope.is_recompute and not torch.is_grad_enabled():
                            prev_u = u_slot.pop("unchained_rstd", None)
                            if prev_u is not None and prev_u[-1] is not None:
                                prev_u[-1].release()
                            residual = hidden_states
                            hidden_states, u_rstd = fused_rms_norm_with_rstd(
                                norm_in, self.norm.weight, self.norm.variance_epsilon, casting_mode="gemma"
                            )
                            u_lease = _reserve_nemotron_replay_bytes(
                                norm_in.device, u_rstd.nbytes, reserve_margin_bytes=0
                            )
                            if u_lease is not None:
                                u_slot["unchained_rstd"] = (u_rstd.detach(), u_lease)
                        else:
                            residual = hidden_states
                            hidden_states = self.norm(norm_in)
            skip_terminal, skip_linear_id = (
                _can_skip_recompute_terminal(self, cache, use_cache, kwargs, scope=scope)
                if (scope is not None and scope.is_recompute)
                else (False, 0)
            )
            prev_skip_id = set_recompute_skip_target_id(skip_linear_id) if skip_linear_id else 0
            prev_precomp_in = getattr(_nemotron_precomp_tls, "in_proj", None)
            prev_precomp_qkv = getattr(_nemotron_precomp_tls, "qkv", None)
            prev_norm_src = getattr(_nemotron_norm_src_tls, "src", None)
            if precomp_in_proj is not None:
                _nemotron_precomp_tls.in_proj = (id(self.mixer), precomp_in_proj)
            if precomp_qkv is not None:
                _nemotron_precomp_tls.qkv = (id(self.mixer), precomp_qkv)
            if norm_src_entry is not None:
                _nemotron_norm_src_tls.src = norm_src_entry
            try:
                if self.block_type == "linear_attention":
                    hidden_states = self.mixer(
                        hidden_states,
                        cache=cache,
                        attention_mask=attention_mask,
                        **kwargs,
                    )
                elif self.block_type == "full_attention":
                    hidden_states, _ = self.mixer(
                        hidden_states=hidden_states,
                        cache=cache,
                        attention_mask=attention_mask,
                        position_ids=position_ids,
                        use_cache=use_cache,
                        **kwargs,
                    )
                else:
                    latent_skip_state = None
                    if (
                        scope is not None
                        and scope.is_recompute
                        and scope.is_reentrant
                        and scope.grad_enabled
                        and type(self.mixer).__name__ in ("EPNemotronHMoELayer", "NemotronHMoE")
                        and not torch.compiler.is_compiling()
                        and not torch.is_anomaly_enabled()
                        and not torch.is_inference_mode_enabled()
                        and (not hidden_states.is_cuda or not is_cuda_stream_capturing())
                        and has_only_chaining_safe_hooks(self)
                        and has_only_chaining_safe_hooks(self.mixer)
                    ):
                        dispatcher = getattr(self.mixer, "dispatcher", None)
                        fc1_proj = getattr(self.mixer, "fc1_latent_proj", None)
                        fc2_proj = getattr(self.mixer, "fc2_latent_proj", None)
                        fc1_ok = (
                            getattr(self.mixer, "ep_size", 1) > 1
                            and getattr(self.mixer, "expert_tp_size", 1) == 1
                            and dispatcher is not None
                            and not getattr(dispatcher, "_noop", True)
                            and _ensure_latent_skip_linear(fc1_proj, hidden_states)
                        )
                        fc2_ok = (
                            skip_terminal
                            and not hasattr(self.mixer, "shared_expert_gate")
                            and getattr(self.mixer, "_output_scale", 1.0) == 1.0
                            and _ensure_latent_skip_linear(fc2_proj, hidden_states)
                        )
                        if fc1_ok or fc2_ok:
                            latent_skip_state = {
                                "fc1_id": id(fc1_proj) if fc1_ok else 0,
                                "fc2_id": id(fc2_proj) if fc2_ok else 0,
                            }
                    gmm_slot = (
                        scope.slot(self, "gmm_replay")
                        if (
                            scope is not None
                            and scope.is_reentrant
                            and scope.grad_enabled
                            and uses_direct_flash_replay()
                            and hidden_states.shape[0] * hidden_states.shape[1] >= _NEMOTRON_GMM_REPLAY_MIN_TOKENS
                            and getattr(self.mixer, "ep_size", 1) > 1
                            and getattr(self.mixer, "_use_grouped_mm", False)
                            and getattr(getattr(self.mixer, "expert_lora_dropout", None), "p", 0.0) == 0.0
                            and not torch.compiler.is_compiling()
                            and not torch.is_inference_mode_enabled()
                            and (not hidden_states.is_cuda or not is_cuda_stream_capturing())
                        )
                        else None
                    )
                    prev_latent_skip = getattr(_nemotron_latent_skip_tls, "state", None)
                    if latent_skip_state is not None:
                        _nemotron_latent_skip_tls.state = latent_skip_state
                    shared_mod = getattr(self.mixer, "shared_experts", None)
                    can_overlap_shared = (
                        shared_mod is not None
                        and getattr(self.mixer, "ep_size", 1) > 1
                        and not hasattr(self.mixer, "shared_expert_gate")
                        and supports_shared_experts_overlap(
                            shared_mod, hidden_states, expected_types=(nemotron_modeling.NemotronHMLP,)
                        )
                    )
                    is_recomp_bwd = (
                        can_overlap_shared
                        and scope is not None
                        and scope.is_recompute
                        and scope.is_reentrant
                        and torch.is_grad_enabled()
                    )
                    is_prelaunch_fwd = can_overlap_shared and (
                        scope is None or (scope.is_reentrant and not scope.is_recompute)
                    )
                    sync_t = (
                        layer_in if layer_in.requires_grad else (residual if residual.requires_grad else hidden_states)
                    )
                    try:
                        with scoped_shared_overlap(
                            shared_mod if can_overlap_shared else None,
                            hidden_states,
                            sync_t,
                            is_prelaunch_fwd=is_prelaunch_fwd,
                            is_recomp_bwd=is_recomp_bwd,
                        ):
                            if gmm_slot is not None and scope is not None:
                                margins = getattr(_nemotron_replay_tls, "margins", None)
                                up_margin = (
                                    margins["tier2"] if margins is not None else _MOE_GMM_REPLAY_RESERVE_MARGIN_BYTES
                                )
                                down_margin = (
                                    margins["tier4"] if margins is not None else _MOE_GMM_REPLAY_RESERVE_MARGIN_BYTES
                                )

                                def _reserve_gmm(
                                    call_idx: int,
                                    dev: torch.device,
                                    nbytes: int,
                                    _up: int = up_margin,
                                    _down: int = down_margin,
                                ):
                                    return _reserve_nemotron_replay_bytes(
                                        dev, nbytes, reserve_margin_bytes=_up if call_idx == 0 else _down
                                    )

                                with grouped_mm_output_replay(
                                    gmm_slot,
                                    is_recompute=scope.is_recompute,
                                    call_reserve_fn=_reserve_gmm,
                                ):
                                    hidden_states = self.mixer(hidden_states)
                            else:
                                hidden_states = self.mixer(hidden_states)
                    finally:
                        if latent_skip_state is not None:
                            _nemotron_latent_skip_tls.state = prev_latent_skip
            finally:
                if precomp_in_proj is not None:
                    _nemotron_precomp_tls.in_proj = prev_precomp_in
                if precomp_qkv is not None:
                    _nemotron_precomp_tls.qkv = prev_precomp_qkv
                if norm_src_entry is not None:
                    _nemotron_norm_src_tls.src = prev_norm_src
                if skip_linear_id:
                    set_recompute_skip_target_id(prev_skip_id)

            if return_residual_pair:
                return residual, hidden_states
            return add_or_skip_recompute(residual, hidden_states, skip_terminal=skip_terminal)

        @takes_legacy_cache_names
        @functools.wraps(orig_block_forward)
        def block_forward(
            self,
            hidden_states,
            cache=None,
            attention_mask=None,
            position_ids=None,
            use_cache=False,
            prev_mixer_out=None,
            **kwargs,
        ):
            cap_owned = begin_cuda_capture_scope(isinstance(hidden_states, torch.Tensor) and hidden_states.is_cuda)
            try:
                return _block_forward_impl(
                    self,
                    hidden_states,
                    cache=cache,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    use_cache=use_cache,
                    prev_mixer_out=prev_mixer_out,
                    **kwargs,
                )
            finally:
                end_cuda_capture_scope(cap_owned)

        setattr(block_forward, _FUSED_FORWARD_ATTR, True)
        patch_layer_forward(block_cls, block_forward)

    model_cls = nemotron_modeling.NemotronHModel
    if not getattr(model_cls.forward, _FUSED_FORWARD_ATTR, False):
        orig_model_forward = model_cls.forward

        @takes_legacy_cache_names
        @functools.wraps(orig_model_forward)
        def model_forward(
            self,
            input_ids=None,
            inputs_embeds=None,
            position_ids=None,
            cache=None,
            use_cache=None,
            attention_mask=None,
            **kwargs,
        ):
            effective_use_cache = getattr(self.config, "use_cache", False) if use_cache is None else use_cache
            return_dict = kwargs.get("return_dict")
            effective_return_dict = getattr(self.config, "return_dict", True) if return_dict is None else return_dict
            if (
                cache is not None
                or effective_use_cache
                or not effective_return_dict
                or isinstance(attention_mask, dict)
                or kwargs.get("output_hidden_states")
                or kwargs.get("output_attentions")
                or kwargs.get("output_router_logits")
                or getattr(self.config, "output_hidden_states", False)
                or getattr(self.config, "output_attentions", False)
                or getattr(self.config, "output_router_logits", False)
                or (input_ids is None) ^ (inputs_embeds is not None)
                or torch.compiler.is_compiling()
            ):
                return orig_model_forward(
                    self,
                    input_ids=input_ids,
                    inputs_embeds=inputs_embeds,
                    position_ids=position_ids,
                    cache=cache,
                    use_cache=use_cache,
                    attention_mask=attention_mask,
                    **kwargs,
                )

            if inputs_embeds is None:
                inputs_embeds = self.embeddings(input_ids)
            hidden_states = inputs_embeds

            if position_ids is None:
                position_ids = torch.arange(hidden_states.shape[1], device=hidden_states.device).unsqueeze(0)
                mark_unpacked_position_ids(position_ids)

            attn_impl = getattr(self.config, "_attn_implementation", None)
            if attn_impl in _DIRECT_FLASH_IMPLS and (
                attention_mask is None or is_memoized_all_ones_mask(attention_mask)
            ):
                causal_mask_mapping = {"full_attention": None, "linear_attention": None}
            else:
                mask_kwargs = {
                    "config": self.config,
                    "inputs_embeds": inputs_embeds,
                    "attention_mask": attention_mask,
                    "cache": cache,
                    "position_ids": position_ids,
                }
                causal_mask_mapping = {
                    "full_attention": nemotron_modeling.create_causal_mask(**mask_kwargs),
                    "linear_attention": nemotron_modeling.create_recurrent_attention_mask(**mask_kwargs),
                }

            layers = self.layers
            n_layers = len(layers)
            grad_enabled = torch.is_grad_enabled()
            can_chain = (
                n_layers > 0
                and hidden_states.is_cuda
                and all(
                    isinstance(layer, nemotron_modeling.NemotronHBlock)
                    and getattr(type(layer).forward, _FUSED_FORWARD_ATTR, False)
                    and has_only_chaining_safe_hooks(layer)
                    for layer in layers
                )
            )
            # Probe eligibility on a zero-copy 1-D view of hidden_states so FSDP2-sharded layer weights (unsharded
            # only inside each layer's pre-forward hook) do not falsely disable inter-layer chaining.
            norm_probe = (
                hidden_states.reshape(-1, hidden_states.shape[-1])[0]
                if hidden_states.ndim >= 2 and hidden_states.numel() > 0
                else None
            )
            chain_interior = (
                can_chain
                and n_layers > 1
                and norm_probe is not None
                and isinstance(layers[1].norm, nemotron_modeling.NemotronHRMSNorm)
                and not _has_module_hooks(layers[1].norm)
                and supports_residual_add_rms_norm(hidden_states, norm_probe, casting_mode="gemma")
                and _can_chain_inter_layer_residuals(layers, hidden_states)
            )
            chain_final = can_chain and _can_fuse_residual_norm(self.norm_f, hidden_states, hidden_states)

            mixer_sig = (
                tuple(id(getattr(blk, "mixer", None)) for blk in layers),
                tuple(bool(getattr(blk, "gradient_checkpointing", False)) for blk in layers),
            )
            cached_suffix = getattr(self, _NEMOTRON_SUFFIX_COUNTS_ATTR, None)
            if cached_suffix is None or cached_suffix[0] != mixer_sig:
                rem_mamba = [0] * (n_layers + 1)
                rem_ep_moe = [0] * (n_layers + 1)
                rem_shared_up = [0] * (n_layers + 1)
                mamba_sample = None
                ep_moe_sample = None
                shared_up_sample = None
                for idx in range(n_layers - 1, -1, -1):
                    blk = layers[idx]
                    bt = getattr(blk, "block_type", None)
                    mixer = getattr(blk, "mixer", None)
                    is_ckpt = bool(getattr(blk, "gradient_checkpointing", False))
                    is_mamba = bt == "linear_attention"
                    is_ep_moe = (
                        bt not in ("linear_attention", "full_attention")
                        and getattr(mixer, "ep_size", 1) > 1
                        and getattr(mixer, "_use_grouped_mm", False)
                    )
                    shared_mod = getattr(mixer, "shared_experts", None)
                    up_mod = (
                        shared_mod
                        if isinstance(shared_mod, nemotron_modeling.NemotronHMLP)
                        else (mixer if isinstance(mixer, nemotron_modeling.NemotronHMLP) else None)
                    )
                    if is_mamba and mamba_sample is None:
                        mamba_sample = mixer
                    if is_ep_moe and ep_moe_sample is None:
                        ep_moe_sample = mixer
                    if up_mod is not None and shared_up_sample is None:
                        shared_up_sample = up_mod
                    rem_mamba[idx] = rem_mamba[idx + 1] + (1 if (is_ckpt and is_mamba) else 0)
                    rem_ep_moe[idx] = rem_ep_moe[idx + 1] + (1 if (is_ckpt and is_ep_moe) else 0)
                    rem_shared_up[idx] = rem_shared_up[idx + 1] + (1 if (is_ckpt and up_mod is not None) else 0)
                cached_suffix = (
                    mixer_sig,
                    rem_mamba,
                    rem_ep_moe,
                    rem_shared_up,
                    mamba_sample,
                    ep_moe_sample,
                    shared_up_sample,
                )
                setattr(self, _NEMOTRON_SUFFIX_COUNTS_ATTR, cached_suffix)
            _, rem_mamba, rem_ep_moe, rem_shared_up, mamba_sample, ep_moe_sample, shared_up_sample = cached_suffix

            lean_b = 0
            in_proj_b = 0
            gmm_up_b = 0
            gmm_down_b = 0
            shared_up_b = 0
            if grad_enabled and hidden_states.is_cuda and hidden_states.ndim == 3 and hidden_states.numel() > 0:
                bsz, slen, hdim = hidden_states.shape
                elem = hidden_states.element_size()
                if mamba_sample is not None and hasattr(mamba_sample, "num_heads"):
                    lean_b = _mamba2_core_lean_replay_bytes(
                        bsz,
                        slen,
                        mamba_sample.num_heads,
                        mamba_sample.head_dim,
                        mamba_sample.ssm_state_size,
                        mamba_sample.chunk_size,
                        mamba_sample.norm.group_size,
                        hidden_states.dtype,
                    )
                    in_proj_mod = getattr(mamba_sample, "in_proj", None)
                    in_proj_out = int(getattr(in_proj_mod, "out_features", 0) or 0)
                    if in_proj_out > 0:
                        in_proj_b = bsz * slen * in_proj_out * elem
                if ep_moe_sample is not None:
                    top_k = int(
                        getattr(ep_moe_sample, "top_k", 0) or getattr(self.config, "num_experts_per_tok", 0) or 0
                    )
                    moe_inter = int(getattr(self.config, "moe_intermediate_size", 0) or 0)
                    etp = max(1, int(getattr(ep_moe_sample, "expert_tp_size", 1) or 1))
                    if top_k > 0 and moe_inter > 0:
                        gmm_up_b = bsz * slen * top_k * (moe_inter // etp) * elem
                    if top_k > 0 and hdim > 0:
                        gmm_down_b = bsz * slen * top_k * hdim * elem
                if shared_up_sample is not None:
                    up_proj = getattr(shared_up_sample, "up_proj", None)
                    shared_inter = int(
                        getattr(up_proj, "out_features", 0)
                        or getattr(self.config, "moe_shared_expert_intermediate_size", 0)
                        or 0
                    )
                    if shared_inter > 0:
                        shared_up_b = bsz * slen * shared_inter * elem

            step_margins = {"tier2": 0, "tier3": 0, "tier4": 0, "tier5": 0}
            prev_margins = getattr(_nemotron_replay_tls, "margins", None)
            _nemotron_replay_tls.margins = step_margins
            prev_mixer_out: torch.Tensor | None = None
            cap_owned = begin_cuda_capture_scope(hidden_states.is_cuda)
            try:
                for layer_idx, mixer_block in enumerate(layers):
                    if grad_enabled and getattr(mixer_block, "gradient_checkpointing", False):
                        _install_rng_free_ckpt(mixer_block)
                    t1_rem = rem_mamba[layer_idx + 1] * lean_b
                    # Order replay tiers strictly by ms/GiB ROI:
                    # T1: Mamba lean (7.2) > T2: gmm_up (5.5) > T3: in_proj/shared_up (4.3)
                    # > T4: gmm_down/NoPE QKV (3.6) > T5: Mamba full upgrade / chained norm_out (0.7).
                    t3_base = t1_rem + rem_ep_moe[layer_idx] * gmm_up_b
                    t4_base = (
                        t1_rem
                        + rem_ep_moe[layer_idx + 1] * gmm_up_b
                        + rem_mamba[layer_idx] * in_proj_b
                        + rem_shared_up[layer_idx] * shared_up_b
                    )
                    step_margins["tier2"] = t1_rem
                    step_margins["tier3"] = t3_base
                    step_margins["tier4"] = t4_base
                    step_margins["tier5"] = t4_base + rem_ep_moe[layer_idx + 1] * gmm_down_b
                    is_last = layer_idx == n_layers - 1
                    return_pair = chain_final if is_last else chain_interior
                    layer_mask = causal_mask_mapping.get(mixer_block.block_type)
                    if prev_mixer_out is not None:
                        # Pass prev_mixer_out positionally so reentrant checkpoint saves and differentiates both.
                        out = mixer_block(
                            hidden_states,
                            cache,
                            layer_mask,
                            position_ids,
                            False,
                            prev_mixer_out,
                            _return_residual_pair=return_pair,
                            **kwargs,
                        )
                    elif return_pair:
                        out = mixer_block(
                            hidden_states,
                            attention_mask=layer_mask,
                            position_ids=position_ids,
                            cache=cache,
                            use_cache=False,
                            _return_residual_pair=True,
                            **kwargs,
                        )
                    else:
                        out = mixer_block(
                            hidden_states,
                            attention_mask=layer_mask,
                            position_ids=position_ids,
                            cache=cache,
                            use_cache=False,
                            **kwargs,
                        )
                    if return_pair:
                        hidden_states, prev_mixer_out = out
                    else:
                        hidden_states, prev_mixer_out = out, None
            finally:
                end_cuda_capture_scope(cap_owned)
                _nemotron_replay_tls.margins = prev_margins

            if prev_mixer_out is not None:
                if _can_fuse_residual_norm(self.norm_f, hidden_states, prev_mixer_out):
                    _, hidden_states = residual_add_rms_norm(
                        hidden_states,
                        prev_mixer_out,
                        self.norm_f.weight,
                        self.norm_f.variance_epsilon,
                        casting_mode="gemma",
                    )
                else:
                    hidden_states = self.norm_f(hidden_states + prev_mixer_out)
            else:
                hidden_states = self.norm_f(hidden_states)

            return nemotron_modeling.MoeModelOutputWithPast(
                last_hidden_state=hidden_states,
                cache=None,
            )

        setattr(model_forward, _FUSED_FORWARD_ATTR, True)
        patch_layer_forward(model_cls, model_forward)


def _warm_nemotron_h_kernels(model: nn.Module) -> None:
    """Compile Mamba-2 SSD, causal conv1d, grouped gated RMSNorm, large gemma RMSNorm, and ``relu2`` Triton kernels
    for every CUDA layout ``model`` holds. Rank-local, no collective."""
    if not torch.cuda.is_available():
        return
    mixer_cls = nemotron_modeling.NemotronHMamba2Mixer
    norm_cls = nemotron_modeling.NemotronHRMSNormGated
    rms_cls = nemotron_modeling.NemotronHRMSNorm
    mlp_cls = nemotron_modeling.NemotronHMLP

    ssd_layouts: set[tuple] = set()
    conv_layouts: set[tuple] = set()
    norm_layouts: set[tuple] = set()
    rms_layouts: set[tuple] = set()
    relu2_layouts: set[tuple] = set()

    bf16_ok = torch.cuda.is_bf16_supported()
    for module in model.modules():
        if isinstance(module, mixer_cls):
            dev = module.conv1d.weight.device
            dtype = module.conv1d.weight.dtype
            if dev.type == "cuda" and dtype in _WARM_DTYPES:
                if uses_mamba2_ssd_kernel():
                    dims = (
                        module.num_heads,
                        module.head_dim,
                        module.n_groups,
                        module.ssm_state_size,
                        module.chunk_size,
                    )
                    ssd_layouts.add((dev, dtype, *dims))
                    if dtype == torch.float32 and bf16_ok:
                        ssd_layouts.add((dev, torch.bfloat16, *dims))
                if uses_fused_causal_conv1d_kernel():
                    has_bias = module.conv1d.bias is not None
                    conv_layouts.add((dev, dtype, dtype, module.conv_dim, has_bias, module.activation))
                    if dtype == torch.float32 and bf16_ok:
                        conv_layouts.add((dev, torch.bfloat16, dtype, module.conv_dim, has_bias, module.activation))
                        conv_layouts.add(
                            (dev, torch.bfloat16, torch.bfloat16, module.conv_dim, has_bias, module.activation)
                        )
        elif isinstance(module, norm_cls) and uses_grouped_gated_rmsnorm_kernel():
            dev = module.weight.device
            w_dtype = module.weight.dtype
            if dev.type == "cuda" and w_dtype in _WARM_DTYPES:
                norm_dims = (module.weight.shape[0], module.group_size, module.variance_epsilon)
                norm_layouts.add((dev, w_dtype, w_dtype, *norm_dims))
                if w_dtype == torch.float32 and bf16_ok:
                    norm_layouts.add((dev, torch.bfloat16, w_dtype, *norm_dims))
                    norm_layouts.add((dev, torch.bfloat16, torch.bfloat16, *norm_dims))
        elif isinstance(module, rms_cls):
            dev = module.weight.device
            w_dtype = module.weight.dtype
            if dev.type == "cuda" and w_dtype in _WARM_DTYPES:
                rms_dims = (module.weight.shape[0], module.variance_epsilon)
                rms_layouts.add((dev, w_dtype, w_dtype, *rms_dims))
                if w_dtype == torch.float32 and bf16_ok:
                    rms_layouts.add((dev, torch.bfloat16, w_dtype, *rms_dims))
                    rms_layouts.add((dev, torch.bfloat16, torch.bfloat16, *rms_dims))
        elif isinstance(module, mlp_cls) and uses_fused_relu2_kernel():
            dev = module.up_proj.weight.device
            dtype = module.up_proj.weight.dtype
            if dev.type == "cuda" and dtype in _WARM_DTYPES and is_relu2_activation(getattr(module, "act_fn", None)):
                relu2_layouts.add((dev, dtype))
                if dtype == torch.float32 and bf16_ok:
                    relu2_layouts.add((dev, torch.bfloat16))

    for layout in sorted(ssd_layouts, key=str):
        warm_mamba2_ssd_kernels(*layout)
    for dev, x_dtype, w_dtype, conv_dim, has_bias, activation in sorted(conv_layouts, key=str):
        warm_causal_conv1d_kernels(dev, x_dtype, w_dtype, conv_dim, has_bias=has_bias, activation=activation)
    for layout in sorted(norm_layouts, key=str):
        warm_grouped_gated_rmsnorm_kernels(*layout)
    for dev, x_dtype, w_dtype, hidden, eps in sorted(rms_layouts, key=str):
        # 32 rows ensures n_ctas >= 2 so rms_norm.reduce_dw_part compiles at startup (zero mid-run compiles).
        x = torch.zeros((32, hidden), device=dev, dtype=x_dtype, requires_grad=True)
        w = torch.ones((hidden,), device=dev, dtype=w_dtype, requires_grad=True)
        if supports_fused_rms_norm(x, w):
            with torch.no_grad():
                fused_rms_norm(x, w, eps, casting_mode="gemma")
                _, rstd_u = fused_rms_norm_with_rstd(x, w, eps, casting_mode="gemma")
            out = fused_rms_norm(x, w, eps, casting_mode="gemma")
            torch.autograd.grad(out, (x, w), torch.ones_like(out))
            out_u, res_u = replay_fused_rms_norm_with_residual(x, w, rstd_u, casting_mode="gemma")
            torch.autograd.grad(out_u.sum() + res_u.sum(), (x, w))
            if x_dtype == w_dtype:
                r = torch.zeros((32, hidden), device=dev, dtype=x_dtype, requires_grad=True)
                d = torch.zeros((32, hidden), device=dev, dtype=x_dtype, requires_grad=True)
                with torch.no_grad():
                    residual_add_rms_norm(r, d, w, eps, casting_mode="gemma")
                    res_s, _, rstd_s = residual_add_rms_norm_with_rstd(r, d, w, eps, casting_mode="gemma")
                res_out, norm_out = residual_add_rms_norm(r, d, w, eps, casting_mode="gemma")
                torch.autograd.grad(res_out.sum() + norm_out.sum(), (r, d, w))
                res_r, norm_r = replay_residual_add_rms_norm(r, d, w, res_s, rstd_s, casting_mode="gemma")
                torch.autograd.grad(res_r.sum() + norm_r.sum(), (r, d, w))
                _, norm_only = residual_add_rms_norm(r, d, w, eps, casting_mode="gemma")
                torch.autograd.grad(norm_only.sum(), (r, d, w))
                lin_w = torch.ones((64, hidden), device=dev, dtype=x_dtype, requires_grad=True)
                res_s1, out_s1 = fused_rms_norm_stacked_linear(x, w, eps, (lin_w,), casting_mode="gemma")
                torch.autograd.grad(res_s1.sum() + out_s1.sum(), (x, w, lin_w))
                res_s2, out_s2 = fused_residual_add_rms_norm_stacked_linear(
                    r, d, w, eps, (lin_w,), casting_mode="gemma"
                )
                torch.autograd.grad(res_s2.sum() + out_s2.sum(), (r, d, w, lin_w))
                with torch.no_grad():
                    rms_norm_scale_with_rstd(x, w, rstd_u, casting_mode="gemma")
    for device, dtype in sorted(relu2_layouts, key=str):
        warm_relu2_kernels(device, dtype)


def _composite_output_embeddings(self) -> nn.Module:
    return self.language_model.get_output_embeddings()


def _set_composite_output_embeddings(self, new_embeddings: nn.Module) -> None:
    self.language_model.set_output_embeddings(new_embeddings)


def set_composite_head_accessors(module: ModuleType) -> None:
    """On the composite ``module`` defines, transformers' or the release's own file an export carries. Upstream's
    accessors look for ``lm_head`` on the composite, which holds it under ``language_model``: a reader would find no
    head, and a resize would grow the embedding alone."""
    composite = getattr(module, NEMOTRON_H_COMPOSITE_CLASS, None)
    if isinstance(composite, type):
        composite.get_output_embeddings = _composite_output_embeddings
        composite.set_output_embeddings = _set_composite_output_embeddings


# At import, as a tool resizing a checkpoint takes no family patch.
set_composite_head_accessors(omni_modeling)


def apply_nemotron_h_patches() -> None:
    if nemotron_modeling.mamba2_chunk_scan is _document_chunk_scan:
        return
    patch = "apply_nemotron_h_patches"
    verify_upstream_parameters(
        nemotron_modeling.mamba2_chunk_scan,
        (
            "hidden_states",
            "dt",
            "A",
            "B",
            "C",
            "chunk_size",
            "D",
            "dt_bias",
            "initial_states",
            "dt_softplus",
            "dt_limit",
            "return_final_states",
            "kwargs",
        ),
        patch,
    )
    mixer_cls = nemotron_modeling.NemotronHMamba2Mixer
    verify_upstream_parameters(mixer_cls.__init__, ("self", "config", "layer_idx", "initialize_mixer_weights"), patch)
    verify_upstream_parameters(
        mixer_cls.forward, ("self", "hidden_states", "cache", "attention_mask", "kwargs"), patch
    )
    verify_upstream_parameters(
        nemotron_modeling.NemotronHRMSNormGated.forward, ("self", "hidden_states", "gate"), patch
    )
    verify_upstream_parameters(nemotron_modeling.NemotronHMLP.forward, ("self", "x"), patch)
    verify_upstream_parameters(
        nemotron_modeling.NemotronHAttention.forward,
        ("self", "hidden_states", "attention_mask", "cache", "kwargs"),
        patch,
    )
    verify_upstream_parameters(
        nemotron_modeling.create_recurrent_attention_mask,
        ("config", "inputs_embeds", "attention_mask", "cache", "past_key_values", "kwargs"),
        patch,
    )
    verify_upstream_parameters(
        nemotron_modeling.NemotronHBlock.forward,
        ("self", "hidden_states", "cache", "attention_mask", "position_ids", "use_cache", "kwargs"),
        patch,
    )
    verify_upstream_parameters(
        nemotron_modeling.NemotronHModel.forward,
        ("self", "input_ids", "inputs_embeds", "position_ids", "cache", "use_cache", "attention_mask", "kwargs"),
        patch,
    )
    verify_upstream_parameters(radio_modeling.RadioLayerScale.__init__, ("self", "config"), patch)
    peft_mamba_check = _require_peft_mamba_target_check()
    verify_upstream_parameters(peft_mamba_check, ("peft_config", "model", "target_name"), patch)
    nemotron_modeling.mamba2_chunk_scan = _document_chunk_scan
    nemotron_modeling.mamba2_split_conv1d_scan_combined = _no_fused_scan
    _patch_mamba_mixer()
    _patch_gated_rms_norm()
    _patch_mlp_relu2()
    _patch_attention_direct_flash()
    _patch_recurrent_attention_mask()
    _patch_block_and_model()
    _patch_radio_layer_scale()
    _patch_peft_mamba_target_check(peft_mamba_check)
    register_kernel_warmup(_warm_nemotron_h_kernels)
    if is_global_main_process():
        logger.info(
            "Patched Nemotron-H's Mamba scan (fused conv1d+SSD+gated-RMSNorm on CUDA), grouped gated RMSNorm, relu2 "
            "MLP, direct BSHD FlashAttention, memoized recurrent mask, time-step limit, Radio's lambda1, and PEFT's "
            "Mamba target check to admit out_proj"
        )
