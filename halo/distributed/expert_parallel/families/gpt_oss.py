"""EP layer for GptOss MoE (interleaved fused experts with bias)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase
from halo.distributed.expert_parallel.moe_layer.routing import fp32_router_linear
from halo.kernels.fused_glu import GluCombine, fused_glu_enabled
from halo.kernels.moe_glu_down import fused_moe_interleaved_glu_down, fused_moe_separate_glu_down
from halo.models.moe.balancing import BALANCING_BIASES_ATTR
from halo.models.moe.expert_layout import split_interleaved_gate_up
from halo.models.moe.family_specs import GPT_OSS


class EPGptOssMoELayer(EPMoELayerBase):
    HF_MODULE_NAMES = ("GptOssMLP",)
    FAMILY = GPT_OSS

    SUPPORTS_BIAS_BALANCING = True
    _SUPPORTS_COMBINE_REPLAY_SKIP = True

    _ROUTER_ATTR = "router"

    def _adopt_expert_compute(self, original_layer: nn.Module, experts: nn.Module) -> None:
        """GptOss latches its own interleaved clamped-SwiGLU combine instead of an activation. ``alpha`` and ``limit``
        are attributes, since a substituted default corrupts every expert's clamp."""
        self._gptoss_glu = GluCombine.gptoss(experts.alpha, experts.limit)

    def _adopt_expert_params(self, experts: nn.Module, weights_already_sharded: bool = False):
        """``gate_up_proj`` stays in its native interleaved ``[E, H, 2M]`` layout outside ETP (both grouped GEMM and
        the per-expert loop read it directly, with no de-interleave at load or re-interleave on export). ETP shards
        the de-interleaved halves apart so each rank owns a contiguous slice of the intermediate dim."""
        self._require_fused_experts(experts)
        start, end = self._local_expert_range(weights_already_sharded)

        if self.expert_tp_size > 1:
            self._adopt_expert_params_tp(experts, start, end)
            return

        self.gate_up_proj = nn.Parameter(experts.gate_up_proj.data[start:end].clone())
        if getattr(experts, "gate_up_proj_bias", None) is not None:
            self.gate_up_proj_bias = nn.Parameter(experts.gate_up_proj_bias.data[start:end].clone())

        self.down_proj = nn.Parameter(experts.down_proj.data[start:end].clone())
        if getattr(experts, "down_proj_bias", None) is not None:
            self.down_proj_bias = nn.Parameter(experts.down_proj_bias.data[start:end].clone())

    def _adopt_expert_params_tp(self, experts: nn.Module, start: int, end: int):
        """ETP-sharded params: de-interleave gate_up, shard the intermediate dim; ``down_proj`` shards on dim 1."""
        tp_rank = self.expert_tp_rank

        # [E, H, 2M] → two [E, H, M]; the biases likewise [E, 2M] → two [E, M].
        gate, up = split_interleaved_gate_up(experts.gate_up_proj.data[start:end])
        self.gate_proj = nn.Parameter(self._etp_narrow(gate.contiguous(), 2).clone())
        self.up_proj = nn.Parameter(self._etp_narrow(up.contiguous(), 2).clone())

        if getattr(experts, "gate_up_proj_bias", None) is not None:
            gate_bias, up_bias = split_interleaved_gate_up(experts.gate_up_proj_bias.data[start:end])
            self.gate_proj_bias = nn.Parameter(self._etp_narrow(gate_bias.contiguous(), 1).clone())
            self.up_proj_bias = nn.Parameter(self._etp_narrow(up_bias.contiguous(), 1).clone())

        full_down = experts.down_proj.data[start:end]
        self.down_proj = nn.Parameter(self._etp_narrow(full_down, 1).clone())

        if getattr(experts, "down_proj_bias", None) is not None and tp_rank == 0:
            self.down_proj_bias = nn.Parameter(experts.down_proj_bias.data[start:end].clone())

    def _glu_combine_name(self) -> str:
        """Never reaches the base GLU seam; every path calls its latched combine, eager under ``HALO_FUSED_GLU=0``."""
        return self._gptoss_glu.name if fused_glu_enabled() else "eager"

    def _gate_weights_at(self, router_logits: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        """``GptOssTopKRouter`` weights at ``indices``: the softmax over the selected logits."""
        return F.softmax(router_logits.float().gather(-1, indices), dim=-1)

    def _route_with_bias(self, flat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Balanced routing through the adopted native ``router.bias``, entering via ``F.linear`` as at serving, so
        selection is the native top-k over bias-inclusive logits."""
        use_fp32 = self._fp32_router_input
        active = self._resolve_active_router_module(unshard=True) or self.router
        bias = getattr(active, "bias", None)
        weight = active.weight
        if use_fp32:
            logits = fp32_router_linear(flat, weight, bias)
        else:
            logits = F.linear(flat, weight, bias if bias is None else bias.to(flat.dtype))
        experts, weights = self._biased_route(logits)
        return logits, weights, experts.long()

    def forward(self, hidden_states: torch.Tensor, **kwargs) -> tuple[torch.Tensor, torch.Tensor]:
        B, S, H = hidden_states.shape
        input_dtype = hidden_states.dtype
        flat = hidden_states.view(-1, H)

        bias = getattr(self, BALANCING_BIASES_ATTR, None)
        with torch.amp.autocast("cuda", enabled=False):
            if bias is not None:
                logits, weights, experts = self._route_with_bias(flat)
            else:
                router_out = self.router(self._router_input(flat))
                if not (isinstance(router_out, tuple) and len(router_out) == 3):
                    raise RuntimeError(
                        f"GptOss router returned {type(router_out)} (expected a 3-tuple of "
                        f"logits/scores/indices) — transformers changed the router contract; "
                        f"update EPGptOssMoELayer."
                    )
                logits, weights, experts = router_out
                experts, weights = self._replay_router_choice(logits, experts.long(), weights.float())

        result = self._dispatch_compute_combine(flat, experts, weights, input_dtype)
        return result.view(B, S, H), logits.to(input_dtype)

    def _expert_forward(self, idx: int, x: torch.Tensor) -> torch.Tensor:
        """One local expert from this rank's layout: ETP keeps gate/up de-interleaved, every other mode interleaved."""
        if self.expert_tp_size > 1:
            gated = self._gptoss_glu(
                self._proj_with_bias(idx, x, "gate_proj"), self._proj_with_bias(idx, x, "up_proj")
            )
        else:
            gated = self._gptoss_glu(*split_interleaved_gate_up(self._proj_with_bias(idx, x, "gate_up_proj")))
        return self._proj_with_bias(idx, gated, "down_proj")

    def _proj_with_bias(self, idx: int, x: torch.Tensor, weight_attr: str) -> torch.Tensor:
        out = self._expert_proj_single(idx, x, weight_attr)
        bias = getattr(self, f"{weight_attr}_bias", None)
        return out if bias is None else out + bias[idx]

    def _grouped_down_bias(self, out_dtype: torch.dtype) -> torch.Tensor | None:
        bias = getattr(self, "down_proj_bias", None)
        return None if bias is None else bias.to(out_dtype)

    def _grouped_expert_ffn(
        self,
        sorted_tokens: torch.Tensor,
        offs: torch.Tensor,
        sorted_expert_ids: torch.Tensor,
        output_dtype: torch.dtype,
        *,
        recv_counts: tuple[int, ...] | None = None,
    ) -> torch.Tensor:
        """Two grouped GEMM calls (interleaved ``gate_up_proj`` + ``down_proj``) with biases fused into Triton GLU
        and unpermute; under ETP, separate ``gate_proj``/``up_proj`` projections still fuse their biases into GLU."""
        if self.expert_tp_size > 1:
            gate = self._expert_proj(sorted_tokens, "gate_proj", offs, output_dtype, recv_counts=recv_counts)
            up = self._expert_proj(sorted_tokens, "up_proj", offs, output_dtype, recv_counts=recv_counts)
            del sorted_tokens
            gate_bias = getattr(self, "gate_proj_bias", None)
            up_bias = getattr(self, "up_proj_bias", None)
            gb_cast = None if gate_bias is None else gate_bias.to(output_dtype)
            ub_cast = None if up_bias is None else up_bias.to(output_dtype)
            down_ops = self._resolve_fused_down_operands(gate, output_dtype) if fused_glu_enabled() else None
            if down_ops is not None:
                down_w, down_la, down_lb, lora_scale = down_ops
                return fused_moe_separate_glu_down(
                    gate,
                    up,
                    down_w,
                    offs,
                    self._gptoss_glu,
                    gate_bias=gb_cast,
                    up_bias=ub_cast,
                    eids=sorted_expert_ids,
                    recv_counts=recv_counts,
                    down_lora_a=down_la,
                    down_lora_b=down_lb,
                    lora_scaling=lora_scale,
                )
            gated = self._gptoss_glu.with_bias(
                gate,
                up,
                gate_bias=gb_cast,
                up_bias=ub_cast,
                eids=sorted_expert_ids,
                offs=offs,
            )
            del gate, up
        else:
            gate_up = self._expert_proj(sorted_tokens, "gate_up_proj", offs, output_dtype, recv_counts=recv_counts)
            del sorted_tokens
            gate_up_bias = getattr(self, "gate_up_proj_bias", None)
            bias_cast = None if gate_up_bias is None else gate_up_bias.to(output_dtype)
            down_ops = self._resolve_fused_down_operands(gate_up, output_dtype) if fused_glu_enabled() else None
            if down_ops is not None:
                down_w, down_la, down_lb, lora_scale = down_ops
                return fused_moe_interleaved_glu_down(
                    gate_up,
                    down_w,
                    offs,
                    self._gptoss_glu,
                    bias=bias_cast,
                    eids=sorted_expert_ids,
                    recv_counts=recv_counts,
                    down_lora_a=down_la,
                    down_lora_b=down_lb,
                    lora_scaling=lora_scale,
                )
            gated = self._gptoss_glu.interleaved(
                gate_up,
                bias=bias_cast,
                eids=sorted_expert_ids,
                offs=offs,
            )
            del gate_up
        return self._expert_proj(gated.to(output_dtype), "down_proj", offs, output_dtype, recv_counts=recv_counts)

    def _warm_expert_activation(self, gate_up: torch.Tensor) -> torch.Tensor:
        """Warm the exact GLU variant the compute path runs, matching its operand layout and bias flag."""
        if self._use_grouped_mm:
            experts = getattr(self, "experts_per_rank", 1)
            eids = torch.zeros(gate_up.shape[0], device=gate_up.device, dtype=torch.long)
            offs = torch.full((experts,), gate_up.shape[0], device=gate_up.device, dtype=torch.int32)
            if self.expert_tp_size > 1:
                gate, up = (half.contiguous() for half in gate_up.chunk(2, dim=-1))
                gate_bias = getattr(self, "gate_proj_bias", None)
                up_bias = getattr(self, "up_proj_bias", None)
                return self._gptoss_glu.with_bias(
                    gate,
                    up,
                    gate_bias=None if gate_bias is None else gate_bias.to(gate_up.dtype),
                    up_bias=None if up_bias is None else up_bias.to(gate_up.dtype),
                    eids=eids,
                    offs=offs,
                )
            bias = getattr(self, "gate_up_proj_bias", None)
            return self._gptoss_glu.interleaved(
                gate_up, bias=None if bias is None else bias.to(gate_up.dtype), eids=eids, offs=offs
            )
        if self.expert_tp_size > 1:
            gate, up = (half.contiguous() for half in gate_up.chunk(2, dim=-1))
            return self._gptoss_glu(gate, up)
        gate, up = split_interleaved_gate_up(gate_up)
        return self._gptoss_glu(gate, up)
