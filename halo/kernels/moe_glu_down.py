"""Fused MoE activation + ``down_proj`` grouped-GEMM autograd functions.

Drops saving ``act [N, M]`` across backward for all EP MoE families (packed GLU, separate GLU / ETP, interleaved GLU
with optional per-expert bias, and gateless ReLU^2) by recomputing ``act`` in-place over ``d_act`` inside the
activation backward kernel (zero extra HBM reads of ``gate_up``, zero extra GEMM FLOPs, zero extra temp buffers)."""

from __future__ import annotations

import torch
from torch.autograd.function import once_differentiable

from halo.kernels.fused_glu import (
    GluCombine,
    as_rows_2d,
    glu_backward,
    glu_forward,
    glu_interleaved_backward,
    glu_interleaved_forward,
)
from halo.kernels.grouped_mm import (
    grouped_mm_backward_dw,
    grouped_mm_backward_dx,
    grouped_mm_forward_no_grad,
    pop_grouped_mm_replay_output,
)
from halo.kernels.moe_permute import sum_by_expert_offs
from halo.kernels.relu2 import relu2_backward, relu2_forward


def _run_down_fwd_with_optional_lora(
    act: torch.Tensor,
    down_w: torch.Tensor,
    offs: torch.Tensor | None,
    recv_counts: tuple[int, ...] | None,
    down_lora_a: torch.Tensor | None,
    down_lora_b: torch.Tensor | None,
    lora_scaling: float,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    out = grouped_mm_forward_no_grad(act, down_w, offs=offs, recv_counts=recv_counts)
    h_lora: torch.Tensor | None = None
    if down_lora_a is not None and down_lora_b is not None:
        h_lora = grouped_mm_forward_no_grad(act, down_lora_a, offs=offs, recv_counts=None)
        lora_out = grouped_mm_forward_no_grad(h_lora, down_lora_b, offs=offs, recv_counts=None)
        out = out + lora_scaling * lora_out
    return out, h_lora


def _compute_down_dact_and_lora_b(
    go: torch.Tensor,
    down_w: torch.Tensor,
    offs: torch.Tensor | None,
    recv_counts: tuple[int, ...] | None,
    h_lora: torch.Tensor | None,
    down_lora_a: torch.Tensor | None,
    down_lora_b: torch.Tensor | None,
    lora_scaling: float,
    *,
    need_dact: bool,
    need_lora_a: bool,
    need_lora_b: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    d_h: torch.Tensor | None = None
    d_lora_b: torch.Tensor | None = None
    if down_lora_a is not None and down_lora_b is not None:
        if need_lora_b and h_lora is not None:
            raw_dlb = grouped_mm_backward_dw(h_lora, down_lora_b, go, offs=offs, allow_async_dw=False)
            d_lora_b = None if raw_dlb is None else raw_dlb * lora_scaling
        if need_dact or need_lora_a:
            d_h = grouped_mm_backward_dx(go, down_lora_b, offs=offs, recv_counts=None)
            if lora_scaling != 1.0:
                d_h = d_h * lora_scaling
    d_act: torch.Tensor | None = None
    if need_dact:
        d_act = grouped_mm_backward_dx(go, down_w, offs=offs, recv_counts=recv_counts)
        if d_h is not None and down_lora_a is not None:
            d_act.add_(grouped_mm_backward_dx(d_h, down_lora_a, offs=offs, recv_counts=None))
    return d_act, d_h, d_lora_b


def _compute_down_dws(
    act: torch.Tensor,
    go: torch.Tensor,
    down_w: torch.Tensor,
    offs: torch.Tensor | None,
    recv_counts: tuple[int, ...] | None,
    allow_async_dw: bool,
    defer_first: bool,
    d_h: torch.Tensor | None,
    down_lora_a: torch.Tensor | None,
    *,
    need_w: bool,
    need_lora_a: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    d_down_w: torch.Tensor | None = None
    d_lora_a: torch.Tensor | None = None
    if need_w:
        d_down_w = grouped_mm_backward_dw(
            act,
            down_w,
            go,
            offs=offs,
            recv_counts=recv_counts,
            allow_async_dw=allow_async_dw,
            defer_first=defer_first,
        )
    if need_lora_a and down_lora_a is not None and d_h is not None:
        d_lora_a = grouped_mm_backward_dw(act, down_lora_a, d_h, offs=offs, allow_async_dw=False)
    return d_down_w, d_lora_a


class _FusedMoEPackedGluDown(torch.autograd.Function):
    """Packed ``[gate | up]`` GLU + ``down_proj`` grouped GEMM dropping saved ``act [N, M]``."""

    @staticmethod
    def forward(
        ctx,
        gate_up: torch.Tensor,
        down_w: torch.Tensor,
        offs: torch.Tensor | None,
        combine: GluCombine,
        recv_counts: tuple[int, ...] | None,
        allow_async_dw: bool,
        down_lora_a: torch.Tensor | None,
        down_lora_b: torch.Tensor | None,
        lora_scaling: float,
        saved_out: torch.Tensor | None,
    ) -> torch.Tensor:
        ctx.set_materialize_grads(False)
        if offs is not None and offs.dtype != torch.int32:
            offs = offs.to(torch.int32)
        gu_2d = as_rows_2d(gate_up)
        n_rows, doubled = gu_2d.shape
        width = doubled // 2
        has_lora = down_lora_a is not None and down_lora_b is not None
        h_lora: torch.Tensor | None = None
        if saved_out is not None and not has_lora:
            out = saved_out.detach()
            if out.is_cuda:
                out.record_stream(torch.cuda.current_stream(out.device))
            out = out.view_as(out)
        elif n_rows == 0:
            out = torch.empty((0, down_w.shape[-1]), device=gu_2d.device, dtype=gu_2d.dtype)
            if has_lora and down_lora_a is not None:
                h_lora = torch.empty((0, down_lora_a.shape[-1]), device=gu_2d.device, dtype=gu_2d.dtype)
        else:
            act = glu_forward(gu_2d[:, :width], gu_2d[:, width:], combine)
            out, h_lora = _run_down_fwd_with_optional_lora(
                act, down_w, offs, recv_counts, down_lora_a, down_lora_b, lora_scaling
            )
            del act
        ctx.save_for_backward(
            gu_2d,
            down_w,
            offs,
            h_lora if (has_lora and down_lora_b is not None and down_lora_b.requires_grad) else None,
            down_lora_a if has_lora else None,
            down_lora_b if has_lora else None,
        )
        ctx.meta = (gate_up.shape, combine, recv_counts, allow_async_dw, lora_scaling, n_rows, width)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor | None):
        need_gu, need_w = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        need_la, need_lb = ctx.needs_input_grad[6], ctx.needs_input_grad[7]
        if grad_out is None or not (need_gu or need_w or need_la or need_lb):
            return (None,) * 10
        gu_2d, down_w, offs, h_lora, down_lora_a, down_lora_b = ctx.saved_tensors
        orig_shape, combine, recv_counts, allow_async_dw, lora_scaling, n_rows, width = ctx.meta
        if n_rows == 0:
            return (
                torch.zeros(orig_shape, device=gu_2d.device, dtype=gu_2d.dtype) if need_gu else None,
                torch.zeros_like(down_w) if need_w else None,
                None,
                None,
                None,
                None,
                torch.zeros_like(down_lora_a) if (need_la and down_lora_a is not None) else None,
                torch.zeros_like(down_lora_b) if (need_lb and down_lora_b is not None) else None,
                None,
                None,
            )
        go = grad_out if grad_out.dtype == down_w.dtype else grad_out.to(down_w.dtype)
        need_act_for_dw = need_w or need_la
        d_act, d_h, d_lora_b = _compute_down_dact_and_lora_b(
            go,
            down_w,
            offs,
            recv_counts,
            h_lora,
            down_lora_a,
            down_lora_b,
            lora_scaling,
            need_dact=need_gu,
            need_lora_a=need_la,
            need_lora_b=need_lb,
        )
        d_gu: torch.Tensor | None = None
        d_down_w: torch.Tensor | None = None
        d_lora_a: torch.Tensor | None = None
        if need_gu:
            assert d_act is not None
            d_gu_2d = torch.empty_like(gu_2d, memory_format=torch.contiguous_format)
            act_buf = glu_backward(
                gu_2d[:, :width],
                gu_2d[:, width:],
                d_act,
                d_gu_2d[:, :width],
                d_gu_2d[:, width:],
                combine,
                emit_act_inplace=need_act_for_dw,
            )
            d_gu = d_gu_2d.view(orig_shape)
            if need_act_for_dw:
                d_down_w, d_lora_a = _compute_down_dws(
                    act_buf,
                    go,
                    down_w,
                    offs,
                    recv_counts,
                    allow_async_dw,
                    True,
                    d_h,
                    down_lora_a,
                    need_w=need_w,
                    need_lora_a=need_la,
                )
            del d_act, act_buf
        elif need_act_for_dw:
            act = glu_forward(gu_2d[:, :width], gu_2d[:, width:], combine)
            d_down_w, d_lora_a = _compute_down_dws(
                act,
                go,
                down_w,
                offs,
                recv_counts,
                allow_async_dw,
                False,
                d_h,
                down_lora_a,
                need_w=need_w,
                need_lora_a=need_la,
            )
            del act
        return d_gu, d_down_w, None, None, None, None, d_lora_a, d_lora_b, None, None


class _FusedMoESeparateGluDown(torch.autograd.Function):
    """Separate ``gate``/``up`` GLU (with optional per-expert biases) + ``down_proj`` dropping saved ``act [N, M]``."""

    @staticmethod
    def forward(
        ctx,
        gate: torch.Tensor,
        up: torch.Tensor,
        down_w: torch.Tensor,
        offs: torch.Tensor | None,
        combine: GluCombine,
        gate_bias: torch.Tensor | None,
        up_bias: torch.Tensor | None,
        eids: torch.Tensor | None,
        recv_counts: tuple[int, ...] | None,
        allow_async_dw: bool,
        down_lora_a: torch.Tensor | None,
        down_lora_b: torch.Tensor | None,
        lora_scaling: float,
        saved_out: torch.Tensor | None,
    ) -> torch.Tensor:
        ctx.set_materialize_grads(False)
        if (gate_bias is None) != (up_bias is None):
            raise ValueError("fused_moe_separate_glu_down requires both gate_bias and up_bias or neither.")
        if gate_bias is not None:
            if eids is None or offs is None:
                raise ValueError("fused_moe_separate_glu_down requires eids and offs when biases are provided.")
            gate_bias = gate_bias.contiguous()
            up_bias = up_bias.contiguous()
            eids = eids.contiguous()
        if offs is not None and offs.dtype != torch.int32:
            offs = offs.to(torch.int32)
        g_2d, u_2d = as_rows_2d(gate), as_rows_2d(up)
        n_rows = g_2d.shape[0]
        has_lora = down_lora_a is not None and down_lora_b is not None
        h_lora: torch.Tensor | None = None
        if saved_out is not None and not has_lora:
            out = saved_out.detach()
            if out.is_cuda:
                out.record_stream(torch.cuda.current_stream(out.device))
            out = out.view_as(out)
        elif n_rows == 0:
            out = torch.empty((0, down_w.shape[-1]), device=g_2d.device, dtype=g_2d.dtype)
            if has_lora and down_lora_a is not None:
                h_lora = torch.empty((0, down_lora_a.shape[-1]), device=g_2d.device, dtype=g_2d.dtype)
        else:
            act = glu_forward(g_2d, u_2d, combine, gate_bias=gate_bias, up_bias=up_bias, eids=eids)
            out, h_lora = _run_down_fwd_with_optional_lora(
                act, down_w, offs, recv_counts, down_lora_a, down_lora_b, lora_scaling
            )
            del act
        ctx.save_for_backward(
            g_2d,
            u_2d,
            down_w,
            offs,
            gate_bias,
            up_bias,
            eids,
            h_lora if (has_lora and down_lora_b is not None and down_lora_b.requires_grad) else None,
            down_lora_a if has_lora else None,
            down_lora_b if has_lora else None,
        )
        ctx.meta = (gate.shape, combine, recv_counts, allow_async_dw, lora_scaling, n_rows)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor | None):
        need_g, need_u, need_w = ctx.needs_input_grad[0], ctx.needs_input_grad[1], ctx.needs_input_grad[2]
        need_gb, need_ub = ctx.needs_input_grad[5], ctx.needs_input_grad[6]
        need_la, need_lb = ctx.needs_input_grad[10], ctx.needs_input_grad[11]
        if grad_out is None or not (need_g or need_u or need_w or need_gb or need_ub or need_la or need_lb):
            return (None,) * 14
        g_2d, u_2d, down_w, offs, gate_bias, up_bias, eids, h_lora, down_lora_a, down_lora_b = ctx.saved_tensors
        orig_shape, combine, recv_counts, allow_async_dw, lora_scaling, n_rows = ctx.meta
        if n_rows == 0:
            return (
                torch.zeros(orig_shape, device=g_2d.device, dtype=g_2d.dtype) if need_g else None,
                torch.zeros(orig_shape, device=u_2d.device, dtype=u_2d.dtype) if need_u else None,
                torch.zeros_like(down_w) if need_w else None,
                None,
                None,
                torch.zeros_like(gate_bias) if (need_gb and gate_bias is not None) else None,
                torch.zeros_like(up_bias) if (need_ub and up_bias is not None) else None,
                None,
                None,
                None,
                torch.zeros_like(down_lora_a) if (need_la and down_lora_a is not None) else None,
                torch.zeros_like(down_lora_b) if (need_lb and down_lora_b is not None) else None,
                None,
                None,
            )
        go = grad_out if grad_out.dtype == down_w.dtype else grad_out.to(down_w.dtype)
        need_glu_bwd = need_g or need_u or need_gb or need_ub
        need_act_for_dw = need_w or need_la
        d_act, d_h, d_lora_b = _compute_down_dact_and_lora_b(
            go,
            down_w,
            offs,
            recv_counts,
            h_lora,
            down_lora_a,
            down_lora_b,
            lora_scaling,
            need_dact=need_glu_bwd,
            need_lora_a=need_la,
            need_lora_b=need_lb,
        )
        d_g: torch.Tensor | None = None
        d_u: torch.Tensor | None = None
        d_gb: torch.Tensor | None = None
        d_ub: torch.Tensor | None = None
        d_down_w: torch.Tensor | None = None
        d_lora_a: torch.Tensor | None = None
        if need_glu_bwd:
            assert d_act is not None
            d_g_2d = torch.empty_like(g_2d, memory_format=torch.contiguous_format)
            d_u_2d = torch.empty_like(u_2d, memory_format=torch.contiguous_format)
            act_buf = glu_backward(
                g_2d,
                u_2d,
                d_act,
                d_g_2d,
                d_u_2d,
                combine,
                gate_bias=gate_bias,
                up_bias=up_bias,
                eids=eids,
                emit_act_inplace=need_act_for_dw,
            )
            if need_gb and gate_bias is not None:
                assert offs is not None
                d_gb = sum_by_expert_offs(d_g_2d, offs, eids=eids, out_dtype=gate_bias.dtype)
            if need_ub and up_bias is not None:
                assert offs is not None
                d_ub = sum_by_expert_offs(d_u_2d, offs, eids=eids, out_dtype=up_bias.dtype)
            if need_g:
                d_g = d_g_2d.view(orig_shape)
            if need_u:
                d_u = d_u_2d.view(orig_shape)
            if need_act_for_dw:
                d_down_w, d_lora_a = _compute_down_dws(
                    act_buf,
                    go,
                    down_w,
                    offs,
                    recv_counts,
                    allow_async_dw,
                    need_g or need_u,
                    d_h,
                    down_lora_a,
                    need_w=need_w,
                    need_lora_a=need_la,
                )
            del d_act, act_buf
        elif need_act_for_dw:
            act = glu_forward(g_2d, u_2d, combine, gate_bias=gate_bias, up_bias=up_bias, eids=eids)
            d_down_w, d_lora_a = _compute_down_dws(
                act,
                go,
                down_w,
                offs,
                recv_counts,
                allow_async_dw,
                False,
                d_h,
                down_lora_a,
                need_w=need_w,
                need_lora_a=need_la,
            )
            del act
        return d_g, d_u, d_down_w, None, None, d_gb, d_ub, None, None, None, d_lora_a, d_lora_b, None, None


class _FusedMoEInterleavedGluDown(torch.autograd.Function):
    """Interleaved ``[g0, u0, ...]`` GLU (with optional per-expert bias) + ``down_proj`` dropping saved ``act``."""

    @staticmethod
    def forward(
        ctx,
        gate_up: torch.Tensor,
        down_w: torch.Tensor,
        offs: torch.Tensor | None,
        combine: GluCombine,
        bias: torch.Tensor | None,
        eids: torch.Tensor | None,
        recv_counts: tuple[int, ...] | None,
        allow_async_dw: bool,
        down_lora_a: torch.Tensor | None,
        down_lora_b: torch.Tensor | None,
        lora_scaling: float,
        saved_out: torch.Tensor | None,
    ) -> torch.Tensor:
        ctx.set_materialize_grads(False)
        if bias is not None:
            if eids is None or offs is None:
                raise ValueError("fused_moe_interleaved_glu_down requires eids and offs when bias is provided.")
            bias = bias.contiguous()
            eids = eids.contiguous()
        if offs is not None and offs.dtype != torch.int32:
            offs = offs.to(torch.int32)
        gu_2d = as_rows_2d(gate_up)
        n_rows = gu_2d.shape[0]
        has_lora = down_lora_a is not None and down_lora_b is not None
        h_lora: torch.Tensor | None = None
        if saved_out is not None and not has_lora:
            out = saved_out.detach()
            if out.is_cuda:
                out.record_stream(torch.cuda.current_stream(out.device))
            out = out.view_as(out)
        elif n_rows == 0:
            out = torch.empty((0, down_w.shape[-1]), device=gu_2d.device, dtype=gu_2d.dtype)
            if has_lora and down_lora_a is not None:
                h_lora = torch.empty((0, down_lora_a.shape[-1]), device=gu_2d.device, dtype=gu_2d.dtype)
        else:
            act = glu_interleaved_forward(gu_2d, combine, bias=bias, eids=eids)
            out, h_lora = _run_down_fwd_with_optional_lora(
                act, down_w, offs, recv_counts, down_lora_a, down_lora_b, lora_scaling
            )
            del act
        ctx.save_for_backward(
            gu_2d,
            down_w,
            offs,
            bias,
            eids,
            h_lora if (has_lora and down_lora_b is not None and down_lora_b.requires_grad) else None,
            down_lora_a if has_lora else None,
            down_lora_b if has_lora else None,
        )
        ctx.meta = (gate_up.shape, combine, recv_counts, allow_async_dw, lora_scaling, n_rows)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor | None):
        need_gu, need_w = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        need_b = ctx.needs_input_grad[4]
        need_la, need_lb = ctx.needs_input_grad[8], ctx.needs_input_grad[9]
        if grad_out is None or not (need_gu or need_w or need_b or need_la or need_lb):
            return (None,) * 12
        gu_2d, down_w, offs, bias, eids, h_lora, down_lora_a, down_lora_b = ctx.saved_tensors
        orig_shape, combine, recv_counts, allow_async_dw, lora_scaling, n_rows = ctx.meta
        if n_rows == 0:
            return (
                torch.zeros(orig_shape, device=gu_2d.device, dtype=gu_2d.dtype) if need_gu else None,
                torch.zeros_like(down_w) if need_w else None,
                None,
                None,
                torch.zeros_like(bias) if (need_b and bias is not None) else None,
                None,
                None,
                None,
                torch.zeros_like(down_lora_a) if (need_la and down_lora_a is not None) else None,
                torch.zeros_like(down_lora_b) if (need_lb and down_lora_b is not None) else None,
                None,
                None,
            )
        go = grad_out if grad_out.dtype == down_w.dtype else grad_out.to(down_w.dtype)
        need_glu_bwd = need_gu or need_b
        need_act_for_dw = need_w or need_la
        d_act, d_h, d_lora_b = _compute_down_dact_and_lora_b(
            go,
            down_w,
            offs,
            recv_counts,
            h_lora,
            down_lora_a,
            down_lora_b,
            lora_scaling,
            need_dact=need_glu_bwd,
            need_lora_a=need_la,
            need_lora_b=need_lb,
        )
        d_gu: torch.Tensor | None = None
        d_b: torch.Tensor | None = None
        d_down_w: torch.Tensor | None = None
        d_lora_a: torch.Tensor | None = None
        if need_glu_bwd:
            assert d_act is not None
            d_gu_2d = torch.empty_like(gu_2d, memory_format=torch.contiguous_format)
            act_buf = glu_interleaved_backward(
                gu_2d,
                d_act,
                d_gu_2d,
                combine,
                bias=bias,
                eids=eids,
                emit_act_inplace=need_act_for_dw,
            )
            if need_b and bias is not None:
                assert offs is not None
                d_b = sum_by_expert_offs(d_gu_2d, offs, eids=eids, out_dtype=bias.dtype)
            if need_gu:
                d_gu = d_gu_2d.view(orig_shape)
            if need_act_for_dw:
                d_down_w, d_lora_a = _compute_down_dws(
                    act_buf,
                    go,
                    down_w,
                    offs,
                    recv_counts,
                    allow_async_dw,
                    need_gu,
                    d_h,
                    down_lora_a,
                    need_w=need_w,
                    need_lora_a=need_la,
                )
            del d_act, act_buf
        elif need_act_for_dw:
            act = glu_interleaved_forward(gu_2d, combine, bias=bias, eids=eids)
            d_down_w, d_lora_a = _compute_down_dws(
                act,
                go,
                down_w,
                offs,
                recv_counts,
                allow_async_dw,
                False,
                d_h,
                down_lora_a,
                need_w=need_w,
                need_lora_a=need_la,
            )
            del act
        return d_gu, d_down_w, None, None, d_b, None, None, None, d_lora_a, d_lora_b, None, None


class _FusedMoEReLU2Down(torch.autograd.Function):
    """Gateless ``relu(up)^2`` + ``down_proj`` grouped GEMM dropping saved ``act [N, M]`` (Nemotron-H)."""

    @staticmethod
    def forward(
        ctx,
        up: torch.Tensor,
        down_w: torch.Tensor,
        offs: torch.Tensor | None,
        recv_counts: tuple[int, ...] | None,
        allow_async_dw: bool,
        down_lora_a: torch.Tensor | None,
        down_lora_b: torch.Tensor | None,
        lora_scaling: float,
        saved_out: torch.Tensor | None,
    ) -> torch.Tensor:
        ctx.set_materialize_grads(False)
        if offs is not None and offs.dtype != torch.int32:
            offs = offs.to(torch.int32)
        up_c = up.contiguous()
        n_rows = up_c.shape[0]
        has_lora = down_lora_a is not None and down_lora_b is not None
        h_lora: torch.Tensor | None = None
        if saved_out is not None and not has_lora:
            out = saved_out.detach()
            if out.is_cuda:
                out.record_stream(torch.cuda.current_stream(out.device))
            out = out.view_as(out)
        elif n_rows == 0:
            out = torch.empty((0, down_w.shape[-1]), device=up_c.device, dtype=up_c.dtype)
            if has_lora and down_lora_a is not None:
                h_lora = torch.empty((0, down_lora_a.shape[-1]), device=up_c.device, dtype=up_c.dtype)
        else:
            up_c, act = relu2_forward(up_c)
            out, h_lora = _run_down_fwd_with_optional_lora(
                act, down_w, offs, recv_counts, down_lora_a, down_lora_b, lora_scaling
            )
            del act
        ctx.save_for_backward(
            up_c,
            down_w,
            offs,
            h_lora if (has_lora and down_lora_b is not None and down_lora_b.requires_grad) else None,
            down_lora_a if has_lora else None,
            down_lora_b if has_lora else None,
        )
        ctx.meta = (up.shape, recv_counts, allow_async_dw, lora_scaling, n_rows)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor | None):
        need_up, need_w = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        need_la, need_lb = ctx.needs_input_grad[5], ctx.needs_input_grad[6]
        if grad_out is None or not (need_up or need_w or need_la or need_lb):
            return (None,) * 9
        up_c, down_w, offs, h_lora, down_lora_a, down_lora_b = ctx.saved_tensors
        orig_shape, recv_counts, allow_async_dw, lora_scaling, n_rows = ctx.meta
        if n_rows == 0:
            return (
                torch.zeros(orig_shape, device=up_c.device, dtype=up_c.dtype) if need_up else None,
                torch.zeros_like(down_w) if need_w else None,
                None,
                None,
                None,
                torch.zeros_like(down_lora_a) if (need_la and down_lora_a is not None) else None,
                torch.zeros_like(down_lora_b) if (need_lb and down_lora_b is not None) else None,
                None,
                None,
            )
        go = grad_out if grad_out.dtype == down_w.dtype else grad_out.to(down_w.dtype)
        need_act_for_dw = need_w or need_la
        d_act, d_h, d_lora_b = _compute_down_dact_and_lora_b(
            go,
            down_w,
            offs,
            recv_counts,
            h_lora,
            down_lora_a,
            down_lora_b,
            lora_scaling,
            need_dact=need_up,
            need_lora_a=need_la,
            need_lora_b=need_lb,
        )
        d_up: torch.Tensor | None = None
        d_down_w: torch.Tensor | None = None
        d_lora_a: torch.Tensor | None = None
        if need_up:
            assert d_act is not None
            d_up_c = torch.empty_like(up_c, memory_format=torch.contiguous_format)
            act_buf = relu2_backward(d_act, up_c, d_up_c, emit_act_inplace=need_act_for_dw)
            d_up = d_up_c.view(orig_shape)
            if need_act_for_dw:
                d_down_w, d_lora_a = _compute_down_dws(
                    act_buf,
                    go,
                    down_w,
                    offs,
                    recv_counts,
                    allow_async_dw,
                    True,
                    d_h,
                    down_lora_a,
                    need_w=need_w,
                    need_lora_a=need_la,
                )
            del d_act, act_buf
        elif need_act_for_dw:
            _, act = relu2_forward(up_c)
            d_down_w, d_lora_a = _compute_down_dws(
                act,
                go,
                down_w,
                offs,
                recv_counts,
                allow_async_dw,
                False,
                d_h,
                down_lora_a,
                need_w=need_w,
                need_lora_a=need_la,
            )
            del act
        return d_up, d_down_w, None, None, None, d_lora_a, d_lora_b, None, None


def fused_moe_packed_glu_down(
    gate_up: torch.Tensor,
    down_w: torch.Tensor,
    offs: torch.Tensor | None,
    combine: GluCombine,
    *,
    recv_counts: tuple[int, ...] | None = None,
    down_lora_a: torch.Tensor | None = None,
    down_lora_b: torch.Tensor | None = None,
    lora_scaling: float = 1.0,
) -> torch.Tensor:
    """Fused packed ``[gate | up]`` GLU + ``down_proj`` grouped GEMM dropping saved ``act [N, M]``."""
    has_lora = down_lora_a is not None and down_lora_b is not None
    saved_out = (
        None
        if has_lora
        else pop_grouped_mm_replay_output(
            (gate_up.shape[0], gate_up.shape[-1] // 2), down_w, gate_up.dtype, gate_up.device, recv_counts=recv_counts
        )
    )
    return _FusedMoEPackedGluDown.apply(
        gate_up,
        down_w,
        offs,
        combine,
        recv_counts,
        recv_counts is not None,
        down_lora_a,
        down_lora_b,
        lora_scaling,
        saved_out,
    )


def fused_moe_separate_glu_down(
    gate: torch.Tensor,
    up: torch.Tensor,
    down_w: torch.Tensor,
    offs: torch.Tensor | None,
    combine: GluCombine,
    *,
    gate_bias: torch.Tensor | None = None,
    up_bias: torch.Tensor | None = None,
    eids: torch.Tensor | None = None,
    recv_counts: tuple[int, ...] | None = None,
    down_lora_a: torch.Tensor | None = None,
    down_lora_b: torch.Tensor | None = None,
    lora_scaling: float = 1.0,
) -> torch.Tensor:
    """Fused separate ``gate``/``up`` GLU (optional biases) + ``down_proj`` grouped GEMM dropping saved ``act``."""
    has_lora = down_lora_a is not None and down_lora_b is not None
    saved_out = (
        None
        if has_lora
        else pop_grouped_mm_replay_output(tuple(gate.shape), down_w, gate.dtype, gate.device, recv_counts=recv_counts)
    )
    return _FusedMoESeparateGluDown.apply(
        gate,
        up,
        down_w,
        offs,
        combine,
        gate_bias,
        up_bias,
        eids,
        recv_counts,
        recv_counts is not None,
        down_lora_a,
        down_lora_b,
        lora_scaling,
        saved_out,
    )


def fused_moe_interleaved_glu_down(
    gate_up: torch.Tensor,
    down_w: torch.Tensor,
    offs: torch.Tensor | None,
    combine: GluCombine,
    *,
    bias: torch.Tensor | None = None,
    eids: torch.Tensor | None = None,
    recv_counts: tuple[int, ...] | None = None,
    down_lora_a: torch.Tensor | None = None,
    down_lora_b: torch.Tensor | None = None,
    lora_scaling: float = 1.0,
) -> torch.Tensor:
    """Fused interleaved ``[g0, u0, ...]`` GLU (optional bias) + ``down_proj`` grouped GEMM dropping saved ``act``."""
    has_lora = down_lora_a is not None and down_lora_b is not None
    saved_out = (
        None
        if has_lora
        else pop_grouped_mm_replay_output(
            (gate_up.shape[0], gate_up.shape[-1] // 2), down_w, gate_up.dtype, gate_up.device, recv_counts=recv_counts
        )
    )
    return _FusedMoEInterleavedGluDown.apply(
        gate_up,
        down_w,
        offs,
        combine,
        bias,
        eids,
        recv_counts,
        recv_counts is not None,
        down_lora_a,
        down_lora_b,
        lora_scaling,
        saved_out,
    )


def fused_moe_relu2_down(
    up: torch.Tensor,
    down_w: torch.Tensor,
    offs: torch.Tensor | None,
    *,
    recv_counts: tuple[int, ...] | None = None,
    down_lora_a: torch.Tensor | None = None,
    down_lora_b: torch.Tensor | None = None,
    lora_scaling: float = 1.0,
) -> torch.Tensor:
    """Fused gateless ``relu(up)^2`` + ``down_proj`` grouped GEMM dropping saved ``act [N, M]``."""
    has_lora = down_lora_a is not None and down_lora_b is not None
    saved_out = (
        None
        if has_lora
        else pop_grouped_mm_replay_output(tuple(up.shape), down_w, up.dtype, up.device, recv_counts=recv_counts)
    )
    return _FusedMoEReLU2Down.apply(
        up,
        down_w,
        offs,
        recv_counts,
        recv_counts is not None,
        down_lora_a,
        down_lora_b,
        lora_scaling,
        saved_out,
    )
