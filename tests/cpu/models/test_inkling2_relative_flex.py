"""``inkling2_relative_flex`` off CUDA: its block mask against the dense mask it stands for, its logits against the
eager path on padded and packed rows, KV-cache decoding, the warm-up's coverage of the first training and scoring
rows, the family's short convolutions on packed rows, and the resolver's choice of the kernel."""

from __future__ import annotations

import contextlib
import functools
import re
import types
from unittest import mock

import pytest
import torch
import torch.nn as nn
import torch.utils._pytree as pytree
import torch.utils.checkpoint
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import triton
from peft import LoraConfig, inject_adapter_in_model
from torch.nn.attention import flex_attention as flex_attention_module
from torch.nn.attention.flex_attention import create_block_mask, create_mask, flex_attention
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from halo.kernels import inkling2_attention as attention_kernel
from halo.kernels.inkling2_attention import (
    _inkling2_attn_bwd_dkv_kernel,
    _inkling2_attn_bwd_dq_dbias_kernel,
    _inkling2_attn_fwd_kernel,
    _resolve_bwd_dkv_config,
    _resolve_bwd_dq_config,
    _resolve_dkv_split_g,
    _resolve_factorized_chunks,
    _resolve_fwd_config,
    resolve_kv_q_end,
    should_factorize_relative_bias,
    supports_factorized_inkling2_attention,
    supports_fused_inkling2_attention,
)
from halo.model_loading.parallel import whole_model
from halo.models.attention import inkling2_relative_flex as kernel
from halo.models.attention import selection
from halo.models.attention.gpt_oss_sinks import SinksPolicy
from halo.models.attention.inkling2_relative_flex import (
    INKLING2_RELATIVE_FLEX,
    register_inkling2_relative_flex,
    warm_inkling2_relative_flex_kernels,
)
from halo.models.attention.selection import _TOOLKIT_ATTENTION_REGISTRARS, resolve_attn_implementation
from halo.models.families import inkling2 as inkling2_family
from halo.models.families.inkling2 import UPSTREAM_GET_RELATIVE_DISTANCE, apply_inkling2_patches
from halo.models.gradient_checkpointing import RecomputeScope
from halo.models.introspection.loops import layer_passes
from halo.models.moe.family_specs import MOE_FAMILY_SPECS, find_moe_family_spec
from tests.common.composite_rows import composite_model_and_rows
from tests.common.flex_sliding import no_device_check
from tests.common.inkling2 import excite_messages
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

# Past the tiny config's 16-token window and relative extent.
LENGTH = 48
DOCUMENTS = (20, 33, 11)
TOLERANCE = 2e-4


@pytest.fixture(autouse=True)
def patched_family():
    apply_inkling2_patches()
    register_inkling2_relative_flex()


@pytest.fixture
def fresh_dynamo():
    torch._dynamo.reset()
    yield
    torch._dynamo.reset()


# Inkling 2, and Inkling-2-Mini, whose looped layers call the kernel once per pass.
FAMILIES = ("inkling2_text", "inkling2_loop_text")


def _model(dtype: torch.dtype = torch.float32, family: str = "inkling2_text"):
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES[family])
    excite_messages(model)
    return model.to(dtype)


def _layer_calls(model) -> int:
    return sum(layer_passes(model.config))


def _ids(model, *shape, seed: int = 1) -> torch.Tensor:
    return torch.randint(3, model.config.vocab_size, shape, generator=torch.Generator().manual_seed(seed))


def _packed_positions(documents=DOCUMENTS) -> torch.Tensor:
    return torch.cat([torch.arange(n) for n in documents]).unsqueeze(0)


@contextlib.contextmanager
def kernel_on_cpu(calls: list | None = None):
    """The kernel on Dynamo's eager backend, which a CPU runs, with FlexAttention's refusal of a CPU backward lifted.
    ``calls`` receives the ``(queries, keys)`` of each compiled call."""
    compiled = torch.compile(flex_attention, dynamic=True, backend="aot_eager")

    def traced(query, key, value, **kwargs):
        if calls is not None:
            calls.append((query.shape[2], key.shape[2]))
        return compiled(query, key, value, **kwargs)

    with (
        mock.patch.object(flex_attention_module, "_validate_device", no_device_check),
        mock.patch.object(kernel, "_compiled_flex", traced),
    ):
        yield


def _logits(model, attn_implementation: str, input_ids, **kwargs) -> torch.Tensor:
    model.config._attn_implementation = attn_implementation
    with torch.no_grad():
        return model(input_ids=input_ids, use_cache=False, **kwargs).logits


def _gap(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a - b).abs().max() / b.abs().max()).item()


def _dense_reference(position_ids, padding_mask, window, batch, length) -> torch.Tensor:
    """``[batch, q_len, kv_len]``, written over the document index of each token as the eager mask reads it."""
    documents = (position_ids.expand(batch, -1) == 0).cumsum(dim=-1)
    index = torch.arange(length)
    keep = (index[:, None] >= index[None, :]) & (documents[:, :, None] == documents[:, None, :])
    if window is not None:
        keep = keep & (index[:, None] - index[None, :] < window)
    if padding_mask is not None:
        keep = keep & padding_mask.bool()[:, None, :]
    return keep


def _left_padded(batch: int, length: int) -> torch.Tensor:
    mask = torch.ones(batch, length, dtype=torch.long)
    mask[-1, :37] = 0
    return mask


def _right_padded(batch: int, length: int) -> torch.Tensor:
    mask = torch.ones(batch, length, dtype=torch.long)
    mask[0, -150:] = 0
    return mask


# Past FlexAttention's 128-token tile, so the block layout has full, partial and empty blocks.
_MASK_LENGTH = 520
_MASK_CASES = {
    "one document": (torch.arange(_MASK_LENGTH).unsqueeze(0), None, None, 1),
    "window": (torch.arange(_MASK_LENGTH).unsqueeze(0), None, 300, 1),
    "packed row": (_packed_positions((260, 219, 41)), None, None, 1),
    "packed row, window": (_packed_positions((260, 219, 41)), None, 300, 1),
    "left padding": (torch.arange(_MASK_LENGTH).unsqueeze(0), _left_padded(2, _MASK_LENGTH), None, 2),
    "right padding, window": (torch.arange(_MASK_LENGTH).unsqueeze(0), _right_padded(2, _MASK_LENGTH), 300, 2),
}


@pytest.mark.parametrize("case", list(_MASK_CASES))
def test_the_block_mask_is_the_dense_mask_of_the_documents_window_and_padding(case):
    position_ids, padding_mask, window, batch = _MASK_CASES[case]
    reference = _dense_reference(position_ids, padding_mask, window, batch, _MASK_LENGTH)

    def reference_mod(b, h, q_idx, kv_idx):
        return reference[b, q_idx, kv_idx]

    expected = create_block_mask(reference_mod, B=batch, H=None, Q_LEN=_MASK_LENGTH, KV_LEN=_MASK_LENGTH, device="cpu")
    block_masks = kernel._row_block_masks(position_ids, padding_mask, window, batch, _MASK_LENGTH)
    assert len(block_masks) == batch
    for row, block_mask in enumerate(block_masks):
        per_score = create_mask(block_mask.mask_mod, 1, 1, _MASK_LENGTH, _MASK_LENGTH, device="cpu")
        assert torch.equal(per_score[0, 0], reference[row])
        assert torch.equal(block_mask.to_dense()[0], expected.to_dense()[row])
        assert torch.equal(block_mask.kv_num_blocks[0], expected.kv_num_blocks[row])
        assert torch.equal(block_mask.full_kv_num_blocks[0], expected.full_kv_num_blocks[row])
    assert expected.full_kv_num_blocks.sum() > 0, "premise: the case has full blocks"


def test_a_row_shorter_than_two_tiles_pads_with_tokens_that_reach_themselves_alone():
    length, padded = 40, kernel._MIN_ROW_LENGTH
    (block_mask,) = kernel._row_block_masks(_packed_positions((25, 15)), None, 10, 1, length)
    per_score = create_mask(block_mask.mask_mod, 1, 1, padded, padded, device="cpu")[0, 0]
    reference = _dense_reference(_packed_positions((25, 15)), None, 10, 1, length)[0]
    assert torch.equal(per_score[:length, :length], reference)
    assert not per_score[:length, length:].any() and not per_score[length:, :length].any()
    assert torch.equal(per_score[length:, length:], torch.eye(padded - length, dtype=torch.bool))


def test_one_forward_builds_each_block_mask_once():
    position_ids = _packed_positions()
    first = kernel._row_block_masks(position_ids, None, 16, 1, sum(DOCUMENTS))
    assert kernel._row_block_masks(position_ids, None, 16, 1, sum(DOCUMENTS)) is first
    assert kernel._row_block_masks(position_ids, None, None, 1, sum(DOCUMENTS)) is not first


@pytest.mark.parametrize("block_n", [32, 64])
@pytest.mark.parametrize("case", list(_MASK_CASES))
def test_triton_kv_q_end_bounds_every_reachable_query(case, block_n):
    position_ids, _, window, batch = _MASK_CASES[case]
    first = kernel._first_keys(position_ids, window, batch, _MASK_LENGTH)
    kv_q_end = resolve_kv_q_end(first, block_n)
    reference = _dense_reference(position_ids, None, window, batch, _MASK_LENGTH)
    num_blocks = (first.shape[1] + block_n - 1) // block_n
    assert kv_q_end.shape == (batch, num_blocks)
    for b in range(batch):
        for blk in range(num_blocks):
            k0, k1 = blk * block_n, min((blk + 1) * block_n, _MASK_LENGTH)
            q_end = int(kv_q_end[b, blk].item())
            # Every query at or past q_end must have zero reach into [k0, k1).
            assert not reference[b, q_end:, k0:k1].any(), f"missed reachable query in block {blk}"
            # Tightness: when q_end > k0, query q_end - 1 must have first <= k1 - 1.
            if q_end > k0:
                assert first[b, q_end - 1].item() <= k1 - 1


def test_should_factorize_relative_bias_threshold():
    # 4096 tokens x 48 heads x 1024 extent x bf16 = 384 MiB stays dense; 8192 (768 MiB), 16384, and B=2@4096 factorize.
    assert not should_factorize_relative_bias(1, 48, 4096, 1024, 2)
    assert should_factorize_relative_bias(1, 48, 8192, 1024, 2)
    assert should_factorize_relative_bias(1, 48, 16384, 1024, 2)
    assert should_factorize_relative_bias(2, 48, 4096, 1024, 2)


def test_triton_attention_schedule_caches_and_guard_rejects_cpu(monkeypatch):
    position_ids = _packed_positions()
    first, valid, kv_q_end = kernel._triton_attention_schedule(position_ids, None, 16, 1, sum(DOCUMENTS), 64)
    again = kernel._triton_attention_schedule(position_ids, None, 16, 1, sum(DOCUMENTS), 64)
    assert again[0] is first and again[1] is valid and again[2] is kv_q_end
    mask = torch.ones(1, sum(DOCUMENTS), dtype=torch.long)
    masked = kernel._triton_attention_schedule(position_ids, mask, 16, 1, sum(DOCUMENTS), 64)
    assert masked[1] is not None and masked[1].dtype == torch.int8
    q = torch.zeros(1, 4, 8, 16)
    k = torch.zeros(1, 2, 8, 16)
    b = torch.zeros(1, 4, 8, 8)
    s = torch.zeros(1, 4, 8, 1)
    assert not supports_fused_inkling2_attention(q, k, k, b, s)
    g = torch.zeros(1, 8, 4, 16)
    assert not supports_fused_inkling2_attention(q, k, k, b, s, output_gate=g)
    r = torch.zeros(1, 4, 8, 4)
    p = torch.zeros(4, 8)
    assert not supports_factorized_inkling2_attention(q, k, k, r, p, s, output_gate=g)
    monkeypatch.setenv("HALO_INKLING2_TRITON_ATTN", "0")
    assert not supports_fused_inkling2_attention(q, k, k, b, s)


def test_output_gate_attention_guard_and_cpu_flex_parity():
    model = _model()
    attn = model.model.layers[0].self_attn
    x = torch.zeros(1, 8, model.config.hidden_size)
    assert not inkling2_family._supports_fused_attention_gate(attn, x, cache=None)
    assert inkling2_family._extract_shared_proj_spec(attn.sink_proj, x) is None
    # Direct output_gate on inkling2_relative_flex_attention matches ungated * sigmoid(gate) on CPU FlexAttention.
    gen = torch.Generator().manual_seed(7)
    q = torch.randn(1, 4, 16, 16, generator=gen, requires_grad=True)
    k = torch.randn(1, 2, 16, 16, generator=gen, requires_grad=True)
    v = torch.randn(1, 2, 16, 16, generator=gen, requires_grad=True)
    bias = torch.randn(1, 4, 16, 8, generator=gen, requires_grad=True)
    sinks = torch.randn(1, 4, 16, 1, generator=gen, requires_grad=True)
    gate = torch.randn(1, 16, 4, 16, generator=gen, requires_grad=True)
    dy = torch.randn(1, 16, 4, 16, generator=gen)
    pos = torch.arange(16).unsqueeze(0)
    with kernel_on_cpu():
        out_fused, _ = kernel.inkling2_relative_flex_attention(
            attn,
            q,
            k,
            v,
            None,
            scaling=0.25,
            sliding_window=8,
            position_bias=bias,
            sinks=sinks,
            position_ids=pos,
            output_gate=gate,
        )
        out_fused.backward(dy)
        fused_grads = (
            q.grad.clone(),
            k.grad.clone(),
            v.grad.clone(),
            None if bias.grad is None else bias.grad.clone(),
            sinks.grad.clone(),
            gate.grad.clone(),
        )
        for t in (q, k, v, bias, sinks, gate):
            t.grad = None
        out_plain, _ = kernel.inkling2_relative_flex_attention(
            attn, q, k, v, None, scaling=0.25, sliding_window=8, position_bias=bias, sinks=sinks, position_ids=pos
        )
        out_ref = (out_plain.float() * torch.sigmoid(gate.float())).to(out_plain.dtype)
        out_ref.backward(dy)
        ref_grads = (q.grad, k.grad, v.grad, bias.grad, sinks.grad, gate.grad)
    torch.testing.assert_close(out_fused, out_ref, rtol=1e-5, atol=1e-5)
    for got, ref in zip(fused_grads, ref_grads, strict=True):
        assert (got is None) == (ref is None)
        if got is not None and ref is not None:
            torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-5)


def test_a_padded_batch_matches_eager():
    model = _model()
    input_ids = _ids(model, 2, LENGTH)
    attention_mask = torch.ones_like(input_ids)
    attention_mask[1, :7] = 0
    eager = _logits(model, "eager", input_ids, attention_mask=attention_mask)
    calls: list = []
    with kernel_on_cpu(calls):
        flex = _logits(model, INKLING2_RELATIVE_FLEX, input_ids, attention_mask=attention_mask)
    assert len(calls) == 2 * model.config.num_hidden_layers, "one call per row and layer"
    real = attention_mask.bool()
    assert _gap(flex[real], eager[real]) < TOLERANCE


def test_an_uncached_forward_builds_no_dense_relative_distance():
    """transformers 5.24 builds two int64 ``[q_len, kv_len]`` distance matrices per forward, of which the kernel reads
    the shape alone: every layer gets a zero-stride view."""
    bias_cls = inkling2_modeling.Inkling2RelativePositionBias
    patched, seen = bias_cls.forward, []

    def recording(self, hidden_states, relative_distance, position_ids):
        seen.append(relative_distance)
        return patched(self, hidden_states, relative_distance, position_ids)

    model = _model()
    with mock.patch.object(bias_cls, "forward", recording), kernel_on_cpu():
        _logits(model, INKLING2_RELATIVE_FLEX, _ids(model, 1, LENGTH))
    assert len(seen) == model.config.num_hidden_layers
    assert all(d.shape == (LENGTH, LENGTH) and d.untyped_storage().nbytes() == d.element_size() for d in seen)


def test_the_eager_bias_rebuilds_the_distances_upstream_builds():
    model = _model()
    input_ids = _ids(model, 2, LENGTH)
    patched = _logits(model, "eager", input_ids)
    with mock.patch.object(inkling2_modeling, "get_relative_distance", UPSTREAM_GET_RELATIVE_DISTANCE):
        upstream = _logits(model, "eager", input_ids)
    torch.testing.assert_close(patched, upstream, rtol=0, atol=0)


def test_an_image_row_runs_its_vision_tower_on_the_eager_attention():
    """The composite's vision config takes the kernel's name with the text config, and its attention passes no
    relative bias or sinks."""
    torch.manual_seed(0)
    model, image_row, _ = composite_model_and_rows("inkling2")
    model.eval()
    row = {key: value for key, value in image_row.items() if key != "labels"}
    input_ids = row.pop("input_ids")
    eager = _logits(model, "eager", input_ids, **row)
    assert model.config.vision_config._attn_implementation == "eager"
    calls: list = []
    with kernel_on_cpu(calls):
        flex = _logits(model, INKLING2_RELATIVE_FLEX, input_ids, **row)
    assert model.config.vision_config._attn_implementation == INKLING2_RELATIVE_FLEX
    assert len(calls) == model.config.text_config.num_hidden_layers, "the text layers alone reach the kernel"
    assert _gap(flex, eager) < TOLERANCE


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("attn_implementation", ["eager", INKLING2_RELATIVE_FLEX])
def test_a_packed_row_scores_each_document_as_that_document_alone(attn_implementation, family):
    """On eager the attention reads the documents off its own mask, so the row isolates through the convolution
    patches alone."""
    model = _model(family=family)
    input_ids = _ids(model, 1, sum(DOCUMENTS), seed=2)
    with kernel_on_cpu():
        packed = _logits(model, attn_implementation, input_ids, position_ids=_packed_positions())
        alone = torch.cat(
            [_logits(model, attn_implementation, document) for document in input_ids.split(DOCUMENTS, dim=1)], dim=1
        )
        crossed = _logits(model, attn_implementation, input_ids)
    assert _gap(packed, alone) < TOLERANCE
    assert _gap(crossed, alone) > 100 * TOLERANCE, "premise: the row read as one document differs"


@pytest.mark.parametrize("family", FAMILIES)
def test_packed_gradients_are_the_documents_alone_on_eager(family):
    """The convolution patches carry the gradient of each document to its own tokens only."""
    model = _model(family=family)
    model.config._attn_implementation = "eager"
    input_ids = _ids(model, 1, sum(DOCUMENTS), seed=2)

    def gradients(ids, **kwargs) -> dict[str, torch.Tensor]:
        model.zero_grad(set_to_none=True)
        model(input_ids=ids, use_cache=False, **kwargs).logits.float().square().mean(-1).sum().backward()
        return {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}

    packed = gradients(input_ids, position_ids=_packed_positions())
    alone: dict[str, torch.Tensor] = {}
    for document in input_ids.split(DOCUMENTS, dim=1):
        for name, grad in gradients(document).items():
            alone[name] = alone.get(name, 0) + grad
    assert packed.keys() == alone.keys()
    for name, grad in alone.items():
        gap = ((packed[name] - grad).abs().max() / grad.abs().max().clamp(min=1e-6)).item()
        assert gap < TOLERANCE, f"{name}: {gap:.2e}"


@pytest.mark.parametrize("attn_implementation", ["eager", INKLING2_RELATIVE_FLEX])
def test_a_batch_whose_rows_restart_is_refused(attn_implementation):
    """The kernel isolates each row's documents, the short convolutions those of one ``[1, N]`` row only."""
    model = _model()
    input_ids = _ids(model, 2, sum(DOCUMENTS))
    with kernel_on_cpu(), pytest.raises(ValueError, match=r"position_ids of shape \(2, 64\) restart inside a row"):
        _logits(model, attn_implementation, input_ids, position_ids=_packed_positions().expand(2, -1).contiguous())


def test_a_batch_with_one_document_per_row_runs_with_per_row_positions():
    model = _model()
    input_ids = _ids(model, 2, LENGTH)
    position_ids = torch.arange(LENGTH).unsqueeze(0).expand(2, -1).contiguous()
    with kernel_on_cpu():
        with_positions = _logits(model, INKLING2_RELATIVE_FLEX, input_ids, position_ids=position_ids)
        without = _logits(model, INKLING2_RELATIVE_FLEX, input_ids)
    assert torch.equal(with_positions, without)


def test_generation_decodes_on_the_eager_attention():
    """The prefill is a full-sequence forward on the kernel; each decode step has one query over the cached keys."""
    model = _model().eval()
    input_ids = _ids(model, 2, 30)
    attention_mask = torch.ones_like(input_ids)
    attention_mask[1, :5] = 0
    new_tokens = 8

    def generate(attn_implementation: str) -> torch.Tensor:
        model.config._attn_implementation = attn_implementation
        return model.generate(
            input_ids,
            attention_mask=attention_mask,
            max_new_tokens=new_tokens,
            min_new_tokens=new_tokens,
            do_sample=False,
            pad_token_id=0,
        )

    eager = generate("eager")
    calls: list = []
    with kernel_on_cpu(calls):
        flex = generate(INKLING2_RELATIVE_FLEX)
    assert flex.shape == (2, 30 + new_tokens)
    assert torch.equal(flex, eager)
    prefill = [(kernel._MIN_ROW_LENGTH,) * 2] * (2 * model.config.num_hidden_layers)
    assert calls == prefill, "the prefill alone runs the compiled kernel, each row padded past one tile"


def _train_only_output_projections(model) -> None:
    """The first layer's attention inputs then require no gradient while grad mode is on."""
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.endswith("o_proj.linear.weight"))


@pytest.mark.usefixtures("fresh_dynamo")
@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("frozen", [False, True], ids=["full", "output projections only"])
def test_a_warmed_model_compiles_nothing_on_its_first_rows(frozen, family):
    """Training and scoring, on a packed ``[1, N]`` row and on a padded ``[B, L]`` batch."""
    model = _model(torch.bfloat16, family).train()
    model.config._attn_implementation = INKLING2_RELATIVE_FLEX
    if frozen:
        _train_only_output_projections(model)
    padded_ids = _ids(model, 3, 200)
    attention_mask = torch.ones_like(padded_ids)
    attention_mask[1, :9] = 0
    rows = (
        {"input_ids": _ids(model, 1, 301, seed=2), "position_ids": _packed_positions((150, 111, 40))},
        {"input_ids": padded_ids, "attention_mask": attention_mask},
        {"input_ids": _ids(model, 1, 77, seed=3)},
    )
    calls: list = []
    with kernel_on_cpu(calls):
        warm_inkling2_relative_flex_kernels(model, dtype=torch.bfloat16, device=torch.device("cpu"))
        # Sliding and full layers share the tiny config's heads and relative extent: one signature, training and
        # forward-only.
        assert len(calls) == 2
        with mock.patch.object(torch._dynamo.config, "error_on_recompile", True):
            for row in rows:
                for train in (True, False):
                    calls.clear()
                    with torch.set_grad_enabled(train):
                        logits = model(**row, use_cache=False).logits
                    if train:
                        logits.float().square().mean().backward()
                    assert len(calls) == row["input_ids"].shape[0] * _layer_calls(model)


def test_the_warmup_skips_a_model_on_another_attention():
    model = _model()
    model.config._attn_implementation = "eager"
    with mock.patch.object(kernel, "inkling2_relative_flex_attention", side_effect=AssertionError("warmed")):
        warm_inkling2_relative_flex_kernels(model, dtype=torch.float32, device=torch.device("cpu"))
        model.config._attn_implementation = INKLING2_RELATIVE_FLEX
        with pytest.raises(AssertionError, match="warmed"):
            warm_inkling2_relative_flex_kernels(model, dtype=torch.float32, device=torch.device("cpu"))


def test_every_load_warms_the_kernel_behind_the_fence(monkeypatch):
    warmed = []
    monkeypatch.setattr(whole_model, "get_global_world_size", lambda: 2)
    monkeypatch.setattr(whole_model, "barrier_on_exit", lambda _: contextlib.nullcontext())
    for other in (
        "warm_fa4_kernels",
        "warm_flex_sliding_kernels",
        "warm_masked_matmul_kernels",
        "_warm_frozen_bank_kernels",
    ):
        monkeypatch.setattr(whole_model, other, lambda *args, **kwargs: None)
    monkeypatch.setattr(
        whole_model, "warm_inkling2_relative_flex_kernels", lambda model, *, dtype: warmed.append((model, dtype))
    )
    whole_model.warm_attention_kernels("model", dtype=torch.bfloat16)
    assert warmed == [("model", torch.bfloat16)]


def test_every_spec_kernel_has_its_registrar():
    named = {spec.toolkit_attention for spec in MOE_FAMILY_SPECS if spec.toolkit_attention}
    assert named == set(_TOOLKIT_ATTENTION_REGISTRARS)
    assert find_moe_family_spec("inkling2_text").toolkit_attention == INKLING2_RELATIVE_FLEX
    for name, register in _TOOLKIT_ATTENTION_REGISTRARS.items():
        assert register() == name


def _resolve(monkeypatch, pinned: str | None, *, cuda: bool) -> str:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(selection, "_detect_attention_impl", lambda: "flash_attention_2")
    config = _model().config
    return resolve_attn_implementation(config, pinned, torch.bfloat16, sinks_policy=SinksPolicy.LIVE)


@pytest.mark.parametrize(
    ("pinned", "cuda", "expected"),
    [
        (None, True, INKLING2_RELATIVE_FLEX),
        (INKLING2_RELATIVE_FLEX, True, INKLING2_RELATIVE_FLEX),
        ("sdpa", True, INKLING2_RELATIVE_FLEX),
        ("eager", True, "eager"),
        (None, False, "eager"),
        ("sdpa", False, "eager"),
        (INKLING2_RELATIVE_FLEX, False, "eager"),
    ],
)
def test_the_family_resolves_to_its_kernel_on_cuda_unless_eager_is_pinned(monkeypatch, pinned, cuda, expected):
    assert _resolve(monkeypatch, pinned, cuda=cuda) == expected


def test_a_pin_the_kernel_replaces_is_named_in_a_warning(monkeypatch, caplog):
    with caplog.at_level("WARNING", logger=selection.logger.name):
        _resolve(monkeypatch, "sdpa", cuda=True)
        assert "ignoring attn_implementation='sdpa'" in caplog.text
        caplog.clear()
        _resolve(monkeypatch, None, cuda=True)
        _resolve(monkeypatch, "eager", cuda=True)
        assert "ignoring attn_implementation" not in caplog.text


def test_lockstep_frozen_fsdp_linear_guard_accepts_unsharded_and_rejects_unsafe():
    """Lockstep frozen FSDP2 wraps ``base_layer`` as an ``nn.Linear`` subclass whose parent hook removes its hooks;
    ``_is_plain_or_lockstep_frozen_linear`` must accept hook-free unsharded frozen groups while rejecting sharded,
    trainable, custom-subclass, or hooked modules."""

    class _FakeFSDPLinear(torch.nn.Linear):
        def _get_fsdp_state(self):
            return self._fake_state

    class _CustomSubLinear(torch.nn.Linear):
        pass

    def _make_state(*, unsharded: bool = True, trainable: bool = False):
        param = torch.nn.Parameter(torch.zeros(2, 2), requires_grad=trainable)
        group = types.SimpleNamespace(
            is_unsharded=unsharded,
            fsdp_params=[types.SimpleNamespace(sharded_param=param)],
        )
        return types.SimpleNamespace(_fsdp_param_group=group)

    plain = torch.nn.Linear(4, 4, bias=False)
    assert inkling2_family._is_plain_or_lockstep_frozen_linear(plain)
    h_plain = plain.register_forward_hook(lambda *_a: None)
    assert not inkling2_family._is_plain_or_lockstep_frozen_linear(plain)
    h_plain.remove()
    assert not inkling2_family._is_plain_or_lockstep_frozen_linear(_CustomSubLinear(4, 4, bias=False))

    fsdp_lin = _FakeFSDPLinear(4, 4, bias=False)
    fsdp_lin.weight.requires_grad_(False)
    fsdp_lin._fake_state = _make_state(unsharded=True, trainable=False)
    assert inkling2_family._is_plain_or_lockstep_frozen_linear(fsdp_lin)

    # Any attached forward or pre-forward hook must be rejected so FSDP2/user hooks are never skipped.
    fwd_h = fsdp_lin.register_forward_hook(lambda *_a: None)
    assert not inkling2_family._is_plain_or_lockstep_frozen_linear(fsdp_lin)
    fwd_h.remove()
    pre_h = fsdp_lin.register_forward_pre_hook(lambda *_a: None)
    assert not inkling2_family._is_plain_or_lockstep_frozen_linear(fsdp_lin)
    pre_h.remove()

    # Sharded or trainable groups must be rejected.
    fsdp_lin._fake_state = _make_state(unsharded=False, trainable=False)
    assert not inkling2_family._is_plain_or_lockstep_frozen_linear(fsdp_lin)
    fsdp_lin._fake_state = _make_state(unsharded=True, trainable=True)
    assert not inkling2_family._is_plain_or_lockstep_frozen_linear(fsdp_lin)


def test_factorized_chunks_prefer_contiguous_batch_slices():
    """For ``B > 1`` when all KV heads of a single batch row fit in the 512 MiB budget (e.g. ``4096x2``), chunk along
    batch rather than splitting KV heads so ``relative_states[b0:b1]`` stays contiguous with zero copies."""
    assert _resolve_factorized_chunks(2, 8, 6, 4096, 1024, 2) == (1, 8)
    assert _resolve_factorized_chunks(4, 8, 6, 2048, 1024, 2) == (2, 8)
    assert _resolve_factorized_chunks(1, 8, 6, 8192, 1024, 2) == (1, 4)
    assert _resolve_factorized_chunks(2, 8, 6, 8192, 1024, 2) == (1, 4)


def _ptx_local_bytes(ptx: str) -> int:
    total = 0
    for line in ptx.splitlines():
        stripped = line.strip()
        if not stripped.startswith(".local"):
            continue
        match = re.search(r"\.b(\d+)\s+\S+(?:\[(\d+)\])?\s*;", stripped)
        total += ((int(match.group(1)) // 8) * int(match.group(2) or 1)) if match else 1
    return total


def _compile_attn_ptx(
    kernel_fn, target: GPUTarget, signature: dict, constexprs: dict, divisible: tuple[str, ...], **options
) -> tuple[str, int]:
    names = kernel_fn.arg_names
    attrs = {(names.index(name),): [["tt.divisibility", 16]] for name in divisible}
    compiled = triton.compile(
        ASTSource(fn=kernel_fn, signature=signature, constexprs=constexprs, attrs=attrs),
        target=target,
        options=options,
    )
    asm = compiled.asm
    assert f'ttg.target = "cuda:{target.arch}"' in asm["ttgir"], f"not compiled for sm_{target.arch}"
    return asm["ptx"], getattr(compiled, "n_spills", 0)


def test_dkv_split_g_handles_b300_wave_tail_without_splitting_h200():
    """B300 (160 SMs) splits 512-CTA sliding and factorized full dKV (3.20 waves = 80% eff) to split_g=2 (91.4% eff);
    H200 (132 SMs, 97% eff) stays unsplit, while under-subscribed short sequences cap at ~3 waves to avoid redundant KV traffic."""
    assert _resolve_dkv_split_g(1, 8, 6, 16, has_far=False, num_sms=132) == 3
    assert _resolve_dkv_split_g(1, 8, 6, 16, has_far=False, num_sms=160) == 6
    assert _resolve_dkv_split_g(1, 8, 6, 64, has_far=False, num_sms=132) == 1
    assert _resolve_dkv_split_g(1, 8, 6, 64, has_far=False, num_sms=160) == 2
    assert _resolve_dkv_split_g(1, 8, 6, 64, has_far=True, num_sms=160) == 2
    assert _resolve_dkv_split_g(1, 8, 6, 64, has_far=True, num_sms=132) == 1


@pytest.mark.parametrize("cc", (90, 100, 103), ids=["sm90", "sm100", "sm103"])
@pytest.mark.parametrize("has_far", (False, True), ids=["sliding", "full"])
def test_inkling2_attention_kernels_compile_with_zero_local_spills(cc: int, has_far: bool):
    """Compile all three Inkling-2 FlashAttention kernels (sliding and full) offline for SM90/SM100/SM103 and assert
    zero ``.local`` register spills."""
    target = GPUTarget("cuda", cc, 32)
    head_dim_padded = 128

    fwd_bm, fwd_bn, fwd_bn_far, fwd_warps, fwd_stages = _resolve_fwd_config(
        torch.bfloat16, head_dim_padded, use_wide_far=has_far
    )
    tma_modes = ((False, False), (True, False)) if cc < 100 else ((False, False), (True, False), (True, True))
    for use_tma, warp_spec in tma_modes:
        fwd_ptx, fwd_spills = _compile_attn_ptx(
            _inkling2_attn_fwd_kernel,
            target,
            signature={
                "q_ptr": "*bf16",
                "k_ptr": "*bf16",
                "v_ptr": "*bf16",
                "bias_ptr": "*bf16",
                "sinks_ptr": "*bf16",
                "gate_ptr": "*bf16",
                "first_ptr": "*i32",
                "valid_ptr": "*i32",
                "out_ptr": "*bf16",
                "lse_ptr": "*fp32",
                "heads": "i32",
                "group_size": "i32",
                "seq_len": "i32",
                "head_dim": "i32",
                "extent": "i32",
                "scaling": "fp32",
                "stride_qb": "i32",
                "stride_qh": "i32",
                "stride_ql": "i32",
                "stride_kb": "i32",
                "stride_kh": "i32",
                "stride_kl": "i32",
                "stride_vb": "i32",
                "stride_vh": "i32",
                "stride_vl": "i32",
                "stride_bb": "i32",
                "stride_bh": "i32",
                "stride_bq": "i32",
                "stride_sb": "i32",
                "stride_sh": "i32",
                "stride_sq": "i32",
                "stride_gb": "i32",
                "stride_gh": "i32",
                "stride_gl": "i32",
                "stride_ob": "i32",
                "stride_oh": "i32",
                "stride_ol": "i32",
                "stride_lb": "i32",
            },
            constexprs={
                "HAS_PAD_MASK": False,
                "HAS_GATE": True,
                "HAS_FAR": has_far,
                "SAVE_LSE": True,
                "EVEN_D": True,
                "EVEN_L": True,
                "SAME_KV_STRIDE": not use_tma,
                "INPUT_PRECISION": "tf32",
                "BLOCK_M": fwd_bm,
                "BLOCK_N": fwd_bn,
                "BLOCK_N_FAR": fwd_bn_far,
                "HEAD_DIM_PADDED": head_dim_padded,
                "USE_TMA": use_tma,
                "WARP_SPECIALIZE": warp_spec,
            },
            divisible=(
                "q_ptr",
                "k_ptr",
                "v_ptr",
                "bias_ptr",
                "gate_ptr",
                "first_ptr",
                "valid_ptr",
                "out_ptr",
                "lse_ptr",
                "stride_qb",
                "stride_qh",
                "stride_ql",
                "stride_kb",
                "stride_kh",
                "stride_kl",
                "stride_vb",
                "stride_vh",
                "stride_vl",
                "stride_bb",
                "stride_bh",
                "stride_bq",
                "stride_gb",
                "stride_gh",
                "stride_gl",
                "stride_ob",
                "stride_oh",
                "stride_ol",
            ),
            num_warps=fwd_warps,
            num_stages=fwd_stages,
        )
        assert _ptx_local_bytes(fwd_ptx) == 0, (
            f"SM{cc} fwd has_far={has_far} tma={use_tma} ws={warp_spec} spilled {_ptx_local_bytes(fwd_ptx)} B"
        )
        assert "st.local" not in fwd_ptx and "ld.local" not in fwd_ptx
        if not use_tma:
            assert fwd_spills == 0, (
                f"SM{cc} fwd has_far={has_far} tma={use_tma} ws={warp_spec} CUBIN spilled ({fwd_spills})"
            )
        if use_tma:
            assert "cp.async.bulk.tensor" in fwd_ptx, f"SM{cc} fwd has_far={has_far} missing TMA instruction"

    dq_bm, dq_bn, dq_bn_far, dq_warps, dq_stages = _resolve_bwd_dq_config(
        torch.bfloat16, head_dim_padded, use_wide_far=has_far
    )
    for use_tma, warp_spec in tma_modes:
        for in_place_dbias in (False, True):
            dq_ptx, dq_spills = _compile_attn_ptx(
                _inkling2_attn_bwd_dq_dbias_kernel,
                target,
                signature={
                    "q_ptr": "*bf16",
                    "k_ptr": "*bf16",
                    "v_ptr": "*bf16",
                    "bias_ptr": "*bf16",
                    "do_ptr": "*bf16",
                    "lse_ptr": "*fp32",
                    "delta_ptr": "*fp32",
                    "first_ptr": "*i32",
                    "valid_ptr": "*i32",
                    "dq_ptr": "*bf16",
                    "dbias_ptr": "*bf16",
                    "heads": "i32",
                    "group_size": "i32",
                    "seq_len": "i32",
                    "head_dim": "i32",
                    "extent": "i32",
                    "scaling": "fp32",
                    "stride_qb": "i32",
                    "stride_qh": "i32",
                    "stride_ql": "i32",
                    "stride_kb": "i32",
                    "stride_kh": "i32",
                    "stride_kl": "i32",
                    "stride_vb": "i32",
                    "stride_vh": "i32",
                    "stride_vl": "i32",
                    "stride_bb": "i32",
                    "stride_bh": "i32",
                    "stride_bq": "i32",
                    "stride_dob": "i32",
                    "stride_doh": "i32",
                    "stride_dol": "i32",
                    "stride_lb": "i32",
                    "stride_db_s": "i32",
                    "stride_dqb": "i32",
                    "stride_dqh": "i32",
                    "stride_dql": "i32",
                    "stride_dbb": "i32",
                    "stride_dbh": "i32",
                    "stride_dbq": "i32",
                },
                constexprs={
                    "HAS_PAD_MASK": False,
                    "HAS_FAR": has_far,
                    "COMPUTE_DQ": True,
                    "COMPUTE_DBIAS": True,
                    "IN_PLACE_DBIAS": in_place_dbias,
                    "EVEN_D": True,
                    "EVEN_L": True,
                    "SAME_KV_STRIDE": not use_tma,
                    "INPUT_PRECISION": "tf32",
                    "BLOCK_M": dq_bm,
                    "BLOCK_N": dq_bn,
                    "BLOCK_N_FAR": dq_bn_far,
                    "HEAD_DIM_PADDED": head_dim_padded,
                    "USE_TMA": use_tma,
                    "WARP_SPECIALIZE": warp_spec,
                },
                divisible=(
                    "q_ptr",
                    "k_ptr",
                    "v_ptr",
                    "bias_ptr",
                    "do_ptr",
                    "lse_ptr",
                    "delta_ptr",
                    "first_ptr",
                    "valid_ptr",
                    "dq_ptr",
                    "dbias_ptr",
                    "stride_qb",
                    "stride_qh",
                    "stride_ql",
                    "stride_kb",
                    "stride_kh",
                    "stride_kl",
                    "stride_vb",
                    "stride_vh",
                    "stride_vl",
                    "stride_bb",
                    "stride_bh",
                    "stride_bq",
                    "stride_dob",
                    "stride_doh",
                    "stride_dol",
                    "stride_dqb",
                    "stride_dqh",
                    "stride_dql",
                    "stride_dbb",
                    "stride_dbh",
                    "stride_dbq",
                ),
                num_warps=dq_warps,
                num_stages=dq_stages,
            )
            assert _ptx_local_bytes(dq_ptx) == 0, (
                f"SM{cc} bwd_dq has_far={has_far} in_place={in_place_dbias} tma={use_tma} ws={warp_spec} "
                f"spilled {_ptx_local_bytes(dq_ptx)} B"
            )
            assert "st.local" not in dq_ptx and "ld.local" not in dq_ptx
            if not use_tma:
                assert dq_spills == 0, (
                    f"SM{cc} bwd_dq has_far={has_far} in_place={in_place_dbias} CUBIN spilled ({dq_spills})"
                )
            if use_tma:
                assert "cp.async.bulk.tensor" in dq_ptx, f"SM{cc} bwd_dq has_far={has_far} missing TMA instruction"

    dkv_bm, dkv_bn, dkv_warps, dkv_stages = _resolve_bwd_dkv_config(torch.bfloat16, head_dim_padded)
    dkv_cases = ((False, False, False), (True, False, False), (False, False, True))
    if cc == 103 and not has_far:
        dkv_cases = (*dkv_cases, (True, True, False))
    for use_tma, warp_spec, has_pad_mask in dkv_cases:
        if has_pad_mask and not has_far:
            continue
        dkv_ptx, dkv_spills = _compile_attn_ptx(
            _inkling2_attn_bwd_dkv_kernel,
            target,
            signature={
                "q_ptr": "*bf16",
                "k_ptr": "*bf16",
                "v_ptr": "*bf16",
                "bias_ptr": "*bf16",
                "do_ptr": "*bf16",
                "lse_ptr": "*fp32",
                "delta_ptr": "*fp32",
                "first_ptr": "*i32",
                "valid_ptr": "*i32",
                "kv_q_end_ptr": "*i32",
                "dk_ptr": "*bf16",
                "dv_ptr": "*bf16",
                "heads": "i32",
                "kv_heads": "i32",
                "group_size": "i32",
                "split_g": "i32",
                "group_chunk": "i32",
                "seq_len": "i32",
                "head_dim": "i32",
                "extent": "i32",
                "scaling": "fp32",
                "num_kv_blocks": "i32",
                "stride_qb": "i32",
                "stride_qh": "i32",
                "stride_ql": "i32",
                "stride_kb": "i32",
                "stride_kh": "i32",
                "stride_kl": "i32",
                "stride_vb": "i32",
                "stride_vh": "i32",
                "stride_vl": "i32",
                "stride_bb": "i32",
                "stride_bh": "i32",
                "stride_bq": "i32",
                "stride_dob": "i32",
                "stride_doh": "i32",
                "stride_dol": "i32",
                "stride_lb": "i32",
                "stride_db_s": "i32",
                "stride_dks": "i32",
                "stride_dkb": "i32",
                "stride_dkh": "i32",
                "stride_dkl": "i32",
                "stride_dvs": "i32",
                "stride_dvb": "i32",
                "stride_dvh": "i32",
                "stride_dvl": "i32",
            },
            constexprs={
                "HAS_PAD_MASK": has_pad_mask,
                "HAS_FAR": has_far,
                "COMPUTE_DK": True,
                "COMPUTE_DV": True,
                "EVEN_D": True,
                "EVEN_L": True,
                "SAME_QDO_STRIDE": not use_tma,
                "SWAP_GRID": not has_far,
                "INPUT_PRECISION": "tf32",
                "BLOCK_M": dkv_bm,
                "BLOCK_N": dkv_bn,
                "HEAD_DIM_PADDED": head_dim_padded,
                "USE_TMA": use_tma,
                "WARP_SPECIALIZE": warp_spec,
                "TRANSPOSE_DKV": warp_spec or cc >= 100,
            },
            divisible=(
                "q_ptr",
                "k_ptr",
                "v_ptr",
                "bias_ptr",
                "do_ptr",
                "lse_ptr",
                "delta_ptr",
                "first_ptr",
                "valid_ptr",
                "kv_q_end_ptr",
                "dk_ptr",
                "dv_ptr",
                "stride_qb",
                "stride_qh",
                "stride_ql",
                "stride_kb",
                "stride_kh",
                "stride_kl",
                "stride_vb",
                "stride_vh",
                "stride_vl",
                "stride_bb",
                "stride_bh",
                "stride_bq",
                "stride_dob",
                "stride_doh",
                "stride_dol",
                "stride_dkb",
                "stride_dkh",
                "stride_dkl",
                "stride_dvb",
                "stride_dvh",
                "stride_dvl",
            ),
            num_warps=dkv_warps,
            num_stages=dkv_stages,
        )
        assert _ptx_local_bytes(dkv_ptx) == 0, (
            f"SM{cc} bwd_dkv has_far={has_far} tma={use_tma} ws={warp_spec} spilled {_ptx_local_bytes(dkv_ptx)} B"
        )
        assert "st.local" not in dkv_ptx and "ld.local" not in dkv_ptx
        if cc == 90 and not use_tma and not has_pad_mask:
            assert dkv_spills <= 48, f"SM90 bwd_dkv has_far={has_far} regressed CUBIN spills ({dkv_spills} > 48)!"
        if use_tma:
            assert "cp.async.bulk.tensor" in dkv_ptx, f"SM{cc} bwd_dkv has_far={has_far} missing TMA instruction"


def test_factorized_bias_large_grad_split_and_low_vram_tier(monkeypatch):
    """Large dense-bias headroom (800 MiB) splits 4 GiB (no_grad) vs 8 GiB (grad), and <2 GiB free steps factorized
    chunks down to 256 MiB."""
    cuda_dev = torch.device("cuda", 0)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    # 768 MiB dense bias (1 * 48 * 8192 * 1024 * 2 B): allowed at 6 GiB free under no_grad, factorized under grad.
    monkeypatch.setattr(attention_kernel, "_has_bias_headroom", lambda _d, min_free: min_free <= (6 << 30))
    with torch.no_grad():
        assert not attention_kernel.should_factorize_relative_bias(1, 48, 8192, 1024, 2, device=cuda_dev)
    with torch.enable_grad():
        assert attention_kernel.should_factorize_relative_bias(1, 48, 8192, 1024, 2, device=cuda_dev)

    # Under 2 GiB free VRAM, factorized budget steps down to 256 MiB to halve peak bias transient.
    monkeypatch.setattr(attention_kernel, "_estimate_free_vram_bytes", lambda _d, _m: 1 << 30)
    assert attention_kernel._resolve_active_factorized_budget_bytes(cuda_dev, grad_enabled=True) == 256 * 1024 * 1024


def test_static_triton_attention_schedule_cache():
    """Canonical restart-free ``position_ids`` reuse static ``(first, kv_q_end)`` across steps via bounded LRU."""
    kernel._static_triton_schedules.clear()
    try:
        p1 = torch.arange(128).unsqueeze(0)
        p2 = torch.arange(128).unsqueeze(0)
        setattr(p1, kernel.POSITION_RESTARTS_ATTR, False)
        setattr(p2, kernel.POSITION_RESTARTS_ATTR, False)
        mask_a = torch.ones((1, 128), dtype=torch.long)
        mask_b = torch.zeros((1, 128), dtype=torch.long)
        f1, v1, q1 = kernel._triton_attention_schedule(p1, mask_a, 64, 1, 128, 32)
        f2, v2, q2 = kernel._triton_attention_schedule(p2, mask_b, 64, 1, 128, 32)
        assert f1 is f2 and q1 is q2
        assert v1.sum().item() == 128 and v2.sum().item() == 0

        # Packed position_ids (restarts=True or unset) never hit or pollute the static cache.
        p_packed = torch.cat([torch.arange(64), torch.arange(64)]).unsqueeze(0)
        setattr(p_packed, kernel.POSITION_RESTARTS_ATTR, True)
        fp, _, qp = kernel._triton_attention_schedule(p_packed, None, 64, 1, 128, 32)
        assert fp is not f1 and qp is not q1 and fp[0, 64].item() == 64

        # Bounded LRU eviction past _MAX_STATIC_TRITON_SCHEDULES.
        for extra in range(kernel._MAX_STATIC_TRITON_SCHEDULES + 4):
            pe = torch.arange(32 + extra).unsqueeze(0)
            setattr(pe, kernel.POSITION_RESTARTS_ATTR, False)
            kernel._triton_attention_schedule(pe, None, None, 1, 32 + extra, 32)
        assert len(kernel._static_triton_schedules) == kernel._MAX_STATIC_TRITON_SCHEDULES
    finally:
        kernel._static_triton_schedules.clear()


def test_attn_fusion_plan_hit_live_weights_and_invalidation():
    """``_try_run_attn_fusion_plan`` matches unfused PEFT projections + backward grads, picks up live weight updates
    without stale caching, validates ``o_slot``, and invalidates on every unsafe adapter/hook/FSDP/weight mutation."""
    torch.manual_seed(0)

    class _FakeFSDPLinear(torch.nn.Linear):
        def _get_fsdp_state(self):
            return self._fake_state

    model = _model(dtype=torch.float32)
    attn_mod = model.model.layers[0].self_attn
    for p in attn_mod.parameters():
        p.requires_grad_(False)
    fsdp_group = types.SimpleNamespace(
        is_unsharded=True,
        fsdp_params=[types.SimpleNamespace(sharded_param=torch.nn.Parameter(torch.zeros(2, 2), requires_grad=False))],
    )
    fake_state = types.SimpleNamespace(_fsdp_param_group=fsdp_group)
    q_base = _FakeFSDPLinear(attn_mod.q_proj.linear.in_features, attn_mod.q_proj.linear.out_features, bias=False)
    q_base.weight.data.copy_(attn_mod.q_proj.linear.weight.data)
    q_base.weight.requires_grad_(False)
    q_base._fake_state = fake_state
    attn_mod.q_proj.linear = q_base

    lora_cfg = LoraConfig(r=4, lora_alpha=8, target_modules=["linear"], lora_dropout=0.0)
    inject_adapter_in_model(lora_cfg, attn_mod)
    for name, p in attn_mod.named_parameters():
        p.requires_grad_("lora_" in name)
        if "lora_B" in name:
            torch.nn.init.normal_(p, std=0.05)

    x = torch.randn(2, 8, attn_mod.q_proj.linear.in_features, dtype=torch.float32, requires_grad=True)
    q_lin = attn_mod.q_proj.linear
    k_lin = attn_mod.k_proj.linear
    o_lin = attn_mod.o_proj.linear
    sink_lin = attn_mod.sink_proj
    gate_lin = attn_mod.o_proj.gate_proj

    fsdp_groups: list[object] = []
    fsdp_seen: set[int] = set()
    hook_mods: list[torch.nn.Module] = [attn_mod.q_proj, attn_mod.k_proj]
    slots: list[inkling2_family._AttnFusionSlot] = []
    for lin in (q_lin, k_lin, sink_lin, gate_lin):
        if hasattr(lin, "lora_A"):
            ad = lin.active_adapters[0]
            spec = (
                lin.base_layer.weight,
                lin.lora_A[ad].weight,
                lin.lora_B[ad].weight,
                float(lin.scaling[ad]),
                x.dtype,
            )
        else:
            spec = (lin.weight, None, None, 0.0, x.dtype)
        slots.append(inkling2_family._build_attn_fusion_slot(lin, spec, fsdp_groups, fsdp_seen, hook_mods))
    ad_o = o_lin.active_adapters[0]
    o_slot = inkling2_family._build_attn_fusion_slot(
        o_lin,
        (
            o_lin.base_layer.weight,
            o_lin.lora_A[ad_o].weight,
            o_lin.lora_B[ad_o].weight,
            float(o_lin.scaling[ad_o]),
            x.dtype,
        ),
        fsdp_groups,
        fsdp_seen,
        hook_mods,
    )
    key = ("test_key", x.device, x.dtype)
    mod_refs = (q_lin, k_lin, sink_lin, gate_lin, o_lin)
    plan = inkling2_family._AttnFusionPlan(
        key=key,
        mod_refs=mod_refs,
        slots=tuple(slots),
        slot_pos=(0, 1, -1, -1, -1, -1, 2, 3),
        fsdp_groups=tuple(fsdp_groups),
        hook_modules=tuple(hook_mods),
        compute_dtype=torch.float32,
        strict_dtype=True,
        k_sconv=None,
        v_sconv=None,
        o_slot=o_slot,
    )

    res = inkling2_family._try_run_attn_fusion_plan(plan, x, key, mod_refs)
    assert res is not None
    raw_outs, o_spec, _, _, _, _ = res
    assert o_spec is not None
    ref_outs = (q_lin(x), k_lin(x), sink_lin(x), gate_lin(x))
    for got, ref in zip(raw_outs, ref_outs, strict=True):
        torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-5)

    loss_fused = sum(t.square().mean() for t in raw_outs)
    grads_fused = torch.autograd.grad(
        loss_fused, (x, q_lin.lora_A["default"].weight, q_lin.lora_B["default"].weight, k_lin.lora_A["default"].weight)
    )
    loss_ref = sum(t.square().mean() for t in ref_outs)
    grads_ref = torch.autograd.grad(
        loss_ref, (x, q_lin.lora_A["default"].weight, q_lin.lora_B["default"].weight, k_lin.lora_A["default"].weight)
    )
    for gf, gr in zip(grads_fused, grads_ref, strict=True):
        torch.testing.assert_close(gf, gr, rtol=1e-4, atol=1e-5)

    # Live weight mutation (in-place LoRA update + base weight reassignment) MUST stay a hit and reflect new weights.
    with torch.no_grad():
        q_lin.lora_A["default"].weight.add_(0.25)
        q_lin.base_layer.weight = torch.nn.Parameter(q_lin.base_layer.weight.data * 2.0, requires_grad=False)
    res2 = inkling2_family._try_run_attn_fusion_plan(plan, x, key, mod_refs)
    assert res2 is not None
    torch.testing.assert_close(res2[0][0], q_lin(x), rtol=1e-4, atol=1e-5)

    # Every unsafe mutation must invalidate (return None) and restore cleanly afterward.
    def _assert_invalid():
        assert inkling2_family._try_run_attn_fusion_plan(plan, x, key, mod_refs) is None

    assert inkling2_family._try_run_attn_fusion_plan(plan, x, ("wrong",), mod_refs) is None
    assert inkling2_family._try_run_attn_fusion_plan(plan, x, key, (*mod_refs[:-1], None)) is None

    fsdp_group.is_unsharded = False
    _assert_invalid()
    fsdp_group.is_unsharded = True

    h = q_lin.register_forward_hook(lambda *_a: None)
    _assert_invalid()
    h.remove()

    q_lin.forward = q_lin.forward
    _assert_invalid()
    del q_lin.__dict__["forward"]

    q_lin.enable_adapters(False)
    _assert_invalid()
    q_lin.enable_adapters(True)

    q_lin.merge()
    _assert_invalid()
    q_lin.unmerge()

    q_lin.fan_in_fan_out = True
    _assert_invalid()
    q_lin.fan_in_fan_out = False

    prev_active = list(q_lin._active_adapter)
    q_lin._active_adapter = ["default", "alt"]
    _assert_invalid()
    q_lin._active_adapter = ["alt"]
    _assert_invalid()
    q_lin._active_adapter = prev_active

    orig_base = q_lin.base_layer
    q_lin.base_layer = torch.nn.Linear(orig_base.in_features, orig_base.out_features, bias=False)
    _assert_invalid()
    q_lin.base_layer = orig_base

    q_lin.base_layer.weight.requires_grad_(True)
    _assert_invalid()
    q_lin.base_layer.weight.requires_grad_(False)

    q_lin.base_layer.weight._local_tensor = q_lin.base_layer.weight.data
    _assert_invalid()
    delattr(q_lin.base_layer.weight, "_local_tensor")

    orig_a = q_lin.lora_A["default"]
    q_lin.lora_A["default"] = torch.nn.Linear(orig_a.in_features, orig_a.out_features, bias=False)
    _assert_invalid()
    q_lin.lora_A["default"] = orig_a

    orig_drop = q_lin.lora_dropout["default"]
    q_lin.lora_dropout["default"] = torch.nn.Dropout(0.1)
    _assert_invalid()
    q_lin.lora_dropout["default"] = orig_drop

    orig_scale = q_lin.scaling["default"]
    q_lin.scaling["default"] = 99.0
    _assert_invalid()
    q_lin.scaling["default"] = orig_scale

    q_lin.use_dora["default"] = True
    _assert_invalid()
    q_lin.use_dora["default"] = False

    # Mutating o_slot also invalidates the plan.
    o_lin.enable_adapters(False)
    _assert_invalid()
    o_lin.enable_adapters(True)
    assert inkling2_family._try_run_attn_fusion_plan(plan, x, key, mod_refs) is not None


def test_frozen_embed_leaf_detaches_blocks0_and_layer0_safely():
    """Frozen ``embed_tokens`` under reentrant GC detaches ``blocks[0]`` and Layer 0 input with exact LoRA grad parity,
    while preserving gradients for user ``inputs_embeds``, ``disable_adapters``/``merged`` Layer 0, and backward hooks."""
    torch.manual_seed(0)
    apply_inkling2_patches()

    def _build_lora_model():
        m = tiny_family_model(TINY_MOE_FAMILIES["inkling2_text"])
        m.config._attn_implementation = "eager"
        for p in m.parameters():
            p.requires_grad_(False)
        lora_cfg = LoraConfig(r=4, lora_alpha=8, target_modules=["linear"], lora_dropout=0.0)
        for layer in m.model.layers:
            inject_adapter_in_model(lora_cfg, layer.self_attn)
        for name, p in m.named_parameters():
            p.requires_grad_("lora_" in name)
            if "lora_B" in name:
                torch.nn.init.normal_(p, std=0.05)
        return m

    ids = torch.randint(0, 32, (2, 10))
    ref_model = _build_lora_model()
    gc_model = _build_lora_model()
    gc_model.load_state_dict(ref_model.state_dict())
    gc_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    gc_model.enable_input_require_grads()

    # Reference (no GC) gradients.
    ref_out = ref_model(input_ids=ids, use_cache=False).logits
    ref_out.square().mean().backward()
    ref_grads = {n: p.grad.detach().clone() for n, p in ref_model.named_parameters() if p.requires_grad}

    # Observe Layer 0 self_attn input (output of frozen input_layernorm; attaching to input_layernorm would disable
    # detach via _has_module_hooks) and Layer 1 blocks[0] (passed positionally as args[1]).
    l0_attn_in_req: list[bool] = []
    l1_b0_req: list[bool] = []
    h0 = gc_model.model.layers[0].self_attn.register_forward_pre_hook(
        lambda _m, _args, kw: l0_attn_in_req.append(kw["hidden_states"].requires_grad),
        with_kwargs=True,
    )
    h1 = gc_model.model.layers[1].register_forward_pre_hook(
        lambda _m, args: l1_b0_req.append(len(args) >= 2 and args[1].requires_grad),
    )
    try:
        gc_out = gc_model(input_ids=ids, use_cache=False).logits
        gc_out.square().mean().backward()
    finally:
        h0.remove()
        h1.remove()

    assert l0_attn_in_req and all(not r for r in l0_attn_in_req), f"Layer 0 input not detached: {l0_attn_in_req}"
    assert l1_b0_req and all(not r for r in l1_b0_req), f"blocks[0] not detached: {l1_b0_req}"
    for n, p in gc_model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None and p.grad.abs().max().item() > 0
            torch.testing.assert_close(p.grad, ref_grads[n], rtol=1e-4, atol=1e-5)

    # User-supplied inputs_embeds with requires_grad=True MUST receive exact gradients (never detached).
    gc_model.zero_grad(set_to_none=True)
    ref_model.zero_grad(set_to_none=True)
    user_emb_ref = ref_model.get_input_embeddings()(ids).detach().requires_grad_(True)
    ref_model(inputs_embeds=user_emb_ref, use_cache=False).logits.square().mean().backward()
    user_emb_gc = user_emb_ref.detach().clone().requires_grad_(True)
    gc_model(inputs_embeds=user_emb_gc, use_cache=False).logits.square().mean().backward()
    assert user_emb_gc.grad is not None
    torch.testing.assert_close(user_emb_gc.grad, user_emb_ref.grad, rtol=1e-4, atol=1e-5)

    # disable_adapters and merged on Layer 0 self_attn must disable Layer 0 detach so downstream trainable Layer 0
    # params (e.g. post_attention_layernorm) still receive exact gradients under reentrant GC!
    l0 = gc_model.model.layers[0]
    l0.post_attention_layernorm.weight.requires_grad_(True)
    ref_model.model.layers[0].post_attention_layernorm.weight.requires_grad_(True)
    proj_names = ("q_proj", "k_proj", "v_proj", "relative_position_bias", "o_proj")
    for mode in ("disable", "merge"):
        for proj_name in proj_names:
            gc_lin = getattr(l0.self_attn, proj_name).linear
            ref_lin = getattr(ref_model.model.layers[0].self_attn, proj_name).linear
            if mode == "disable":
                gc_lin.enable_adapters(False)
                ref_lin.enable_adapters(False)
            else:
                gc_lin.merge()
                ref_lin.merge()
        assert not inkling2_family._has_active_trainable_attn(l0.self_attn)
        gc_model.zero_grad(set_to_none=True)
        ref_model.zero_grad(set_to_none=True)
        ref_model(input_ids=ids, use_cache=False).logits.square().mean().backward()
        gc_model(input_ids=ids, use_cache=False).logits.square().mean().backward()
        assert l0.post_attention_layernorm.weight.grad is not None
        torch.testing.assert_close(
            l0.post_attention_layernorm.weight.grad,
            ref_model.model.layers[0].post_attention_layernorm.weight.grad,
            rtol=1e-4,
            atol=1e-5,
        )
        for proj_name in proj_names:
            gc_lin = getattr(l0.self_attn, proj_name).linear
            ref_lin = getattr(ref_model.model.layers[0].self_attn, proj_name).linear
            if mode == "disable":
                gc_lin.enable_adapters(True)
                ref_lin.enable_adapters(True)
            else:
                gc_lin.unmerge()
                ref_lin.unmerge()
    l0.post_attention_layernorm.weight.requires_grad_(False)

    # Backward hooks on embed_tokens or Layer 0 must prevent detach and receive non-zero gradients.
    fired: list[str] = []
    hb_emb = gc_model.model.embed_tokens.register_full_backward_hook(
        lambda _m, _gi, go: fired.append("embed") if (go[0] is not None and go[0].abs().max().item() > 0) else None
    )
    try:
        gc_model.zero_grad(set_to_none=True)
        gc_model(input_ids=ids, use_cache=False).logits.square().mean().backward()
    finally:
        hb_emb.remove()
    assert "embed" in fired

    fired.clear()
    hb_l0 = l0.register_full_backward_hook(
        lambda _m, gi, _go: fired.append("layer0") if (gi[0] is not None and gi[0].abs().max().item() > 0) else None
    )
    try:
        gc_model.zero_grad(set_to_none=True)
        gc_model(input_ids=ids, use_cache=False).logits.square().mean().backward()
    finally:
        hb_l0.remove()
    assert "layer0" in fired


def test_has_non_fsdp_forward_hooks_classifies_fsdp_vs_user_hooks():
    """``_has_non_fsdp_forward_hooks`` ignores bound FSDP2 ``_post_forward`` and 2-layer ZeRO-2 ``halo.distributed.fsdp``
    closures, while flagging user hooks (including spoofed hook names from other modules)."""

    class _FakeFSDPState:
        def _post_forward(self, _m, _i, _o):
            return None

    class _FakeFSDPModule(torch.nn.Linear):
        def __init__(self, state):
            super().__init__(4, 4, bias=False)
            self._state = state

        def _get_fsdp_state(self):
            return self._state

    plain = torch.nn.Linear(4, 4, bias=False)
    assert not inkling2_family._has_non_fsdp_forward_hooks(plain)

    state = _FakeFSDPState()
    mod = _FakeFSDPModule(state)
    h_bound = mod.register_forward_hook(state._post_forward)
    assert not inkling2_family._has_non_fsdp_forward_hooks(mod)

    def first_post_forward(_m, _i, _o):
        return None

    first_post_forward.__module__ = "halo.distributed.fsdp"
    h_zero2 = mod.register_forward_hook(first_post_forward)
    assert not inkling2_family._has_non_fsdp_forward_hooks(mod)

    def spoofed_hook(_m, _i, _o):
        return None

    spoofed_hook.__name__ = "first_post_forward"
    spoofed_hook.__module__ = "user_custom_module"
    h_spoof = mod.register_forward_hook(spoofed_hook)
    assert inkling2_family._has_non_fsdp_forward_hooks(mod)
    h_spoof.remove()
    assert not inkling2_family._has_non_fsdp_forward_hooks(mod)

    h_user = mod.register_forward_hook(lambda _m, _i, o: o)
    assert inkling2_family._has_non_fsdp_forward_hooks(mod)
    h_user.remove()
    h_zero2.remove()
    h_bound.remove()
    assert not inkling2_family._has_non_fsdp_forward_hooks(mod)


def test_scoped_mask_probe_consume_aliasing_version_and_nesting():
    """``scoped_mask_probe`` + ``consume_mask_and_pos_probe`` validate identity/version, consume once, isolate nested
    scopes on exception, and coalesce ``position_ids`` restart results."""

    class _FakeEvent:
        def __init__(self):
            self.syncs = 0

        def synchronize(self):
            self.syncs += 1

    m1 = torch.ones((2, 8), dtype=torch.long)
    p1 = torch.arange(8).unsqueeze(0).expand(2, -1).contiguous()
    m2 = torch.ones((2, 8), dtype=torch.long)
    ev1, ev2 = _FakeEvent(), _FakeEvent()
    slot1 = torch.tensor([True, False], dtype=torch.bool)
    slot2 = torch.tensor([False, True], dtype=torch.bool)

    with kernel.scoped_mask_probe((id(m1), m1._version, id(p1), p1._version, slot1, ev1)):
        assert kernel.has_active_mask_probe(m1)
        assert not kernel.has_active_mask_probe(m2)
        # Wrong tensor object must not consume or sync.
        assert kernel.consume_mask_and_pos_probe(m2, p1) == (None, None)
        assert ev1.syncs == 0
        # Nested scope isolates inner probe and restores outer on exception.
        with pytest.raises(RuntimeError, match="inner"), kernel.scoped_mask_probe((id(m2), m2._version, slot2, ev2)):
            assert kernel.consume_mask_probe(m2) is False
            assert ev2.syncs == 1
            assert kernel.consume_mask_probe(m2) is None
            raise RuntimeError("inner")
        assert kernel.consume_mask_and_pos_probe(m1, p1) == (True, False)
        assert ev1.syncs == 1
        assert kernel.consume_mask_and_pos_probe(m1, p1) == (None, None)
        assert ev1.syncs == 1

    # Version bump on position_ids drops pos_restarts while still returning all_ones; mask bump invalidates both.
    ev3 = _FakeEvent()
    with kernel.scoped_mask_probe((id(m1), m1._version, id(p1), p1._version, slot1, ev3)):
        p1.add_(1)
        assert kernel.consume_mask_and_pos_probe(m1, p1) == (True, None)
        assert ev3.syncs == 1
    ev4 = _FakeEvent()
    with kernel.scoped_mask_probe((id(m1), m1._version, id(p1), p1._version, slot1, ev4)):
        m1.fill_(0)
        assert not kernel.has_active_mask_probe(m1)
        assert kernel.consume_mask_and_pos_probe(m1, p1) == (None, None)
        assert ev4.syncs == 0


def test_should_factorize_relative_bias_vram_aware_and_override(monkeypatch):
    """Multi-tier VRAM-aware bias budget uses tighter 7.5/10 GiB floors under ``no_grad`` (where bias dies before
    ``self.mlp``) and conservative 14/22 GiB floors when grad is enabled (where saved bias coexists with ``self.mlp``
    recompute), upgrades the factorized chunk budget to 800 MiB when >=6 GiB free, and respects low overrides."""
    gib = 1 << 30
    dev = torch.device("cuda:0")
    try:
        attention_kernel._bias_usable_total.clear()
        attention_kernel._bias_poll_count.clear()
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
        monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _d: 110 * gib)
        monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _d: 110 * gib)
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d: (9 * gib, 119 * gib))
        # With 9 GiB free under no_grad: 8k (6 GiB) and 16k (7.5 GiB) materialize; 32k (10 GiB) factorizes.
        with torch.no_grad():
            assert not should_factorize_relative_bias(1, 48, 8192, 1024, 2, device=dev)
            assert not should_factorize_relative_bias(1, 48, 16384, 1024, 2, device=dev)
            assert should_factorize_relative_bias(1, 48, 32768, 1024, 2, device=dev)
        # Under grad-enabled recompute, 9 GiB free is below the 14 GiB XL floor so 16k factorizes safely.
        with torch.enable_grad():
            assert not should_factorize_relative_bias(1, 48, 8192, 1024, 2, device=dev)
            assert should_factorize_relative_bias(1, 48, 16384, 1024, 2, device=dev)
            assert should_factorize_relative_bias(1, 48, 32768, 1024, 2, device=dev)
        # Factorized chunk budget upgrades to 800 MiB when >=6 GiB free -> 16k=(1,4), 32k=(1,2).
        active_budget = attention_kernel._resolve_active_factorized_budget_bytes(dev)
        assert active_budget == attention_kernel._FACTORIZED_BIAS_LARGE_BUDGET_BYTES
        assert _resolve_factorized_chunks(1, 8, 6, 16384, 1024, 2, budget_bytes=active_budget) == (1, 4)
        assert _resolve_factorized_chunks(1, 8, 6, 32768, 1024, 2, budget_bytes=active_budget) == (1, 2)
        # With 12 GiB free: under no_grad 32k materializes (10 GiB); under grad 16k/32k still factorize (14/22 GiB).
        attention_kernel._bias_usable_total.clear()
        attention_kernel._bias_poll_count.clear()
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d: (12 * gib, 122 * gib))
        with torch.no_grad():
            assert not should_factorize_relative_bias(1, 48, 32768, 1024, 2, device=dev)
            assert should_factorize_relative_bias(1, 48, 65536, 1024, 2, device=dev)
        with torch.enable_grad():
            assert should_factorize_relative_bias(1, 48, 16384, 1024, 2, device=dev)
            assert should_factorize_relative_bias(1, 48, 32768, 1024, 2, device=dev)
        # With 24 GiB free: grad-enabled 16k and 32k both materialize while 64k (>3200 MiB cap) factorizes.
        attention_kernel._bias_usable_total.clear()
        attention_kernel._bias_poll_count.clear()
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d: (24 * gib, 134 * gib))
        with torch.enable_grad():
            assert not should_factorize_relative_bias(1, 48, 16384, 1024, 2, device=dev)
            assert not should_factorize_relative_bias(1, 48, 32768, 1024, 2, device=dev)
            assert should_factorize_relative_bias(1, 48, 65536, 1024, 2, device=dev)
        # With 7.4 GiB free: 8k materializes while 16k (needs exact 7.5 GiB under no_grad) factorizes.
        attention_kernel._bias_usable_total.clear()
        attention_kernel._bias_poll_count.clear()
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d: (int(7.4 * gib), int(117.4 * gib)))
        with torch.no_grad():
            assert not should_factorize_relative_bias(1, 48, 8192, 1024, 2, device=dev)
            assert should_factorize_relative_bias(1, 48, 16384, 1024, 2, device=dev)
        # Cached allocator free >= 6 GiB succeeds without polling mem_get_info.
        monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _d: 118 * gib)
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d: (_ for _ in ()).throw(AssertionError("polled")))
        assert not should_factorize_relative_bias(1, 48, 8192, 1024, 2, device=dev)
        # Graph capture forces factorization and 512 MiB chunk budget even with ample VRAM.
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
        assert should_factorize_relative_bias(1, 48, 8192, 1024, 2, device=dev)
        assert (
            attention_kernel._resolve_active_factorized_budget_bytes(dev)
            == attention_kernel._FACTORIZED_BIAS_BUDGET_BYTES
        )
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
        monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _d: 110 * gib)
        # Tight VRAM (<6 GiB free) -> 8k falls back to factorized and 512 MiB chunk budget.
        attention_kernel._bias_usable_total.clear()
        attention_kernel._bias_poll_count.clear()
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d: (3 * gib, 113 * gib))
        assert should_factorize_relative_bias(1, 48, 8192, 1024, 2, device=dev)
        assert (
            attention_kernel._resolve_active_factorized_budget_bytes(dev)
            == attention_kernel._FACTORIZED_BIAS_BUDGET_BYTES
        )
        # Explicit small budget override (e.g. test setting _FACTORIZED_BIAS_BUDGET_BYTES = 1) still forces factorization.
        attention_kernel._bias_usable_total.clear()
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d: (24 * gib, 134 * gib))
        monkeypatch.setattr(attention_kernel, "_FACTORIZED_BIAS_BUDGET_BYTES", 1)
        assert should_factorize_relative_bias(1, 48, 8192, 1024, 2, device=dev)
        assert attention_kernel._resolve_active_factorized_budget_bytes(dev) == 1
    finally:
        attention_kernel._bias_usable_total.clear()
        attention_kernel._bias_poll_count.clear()


def test_overwrite_gate_retain_graph_raises_for_dense_and_factorized(monkeypatch):
    """``overwrite_gate=True`` fails loud on ``retain_graph=True`` for both dense and factorized Triton attention."""
    monkeypatch.setattr(attention_kernel, "_launch_fwd_chunk", lambda *_a, **_kw: None)
    monkeypatch.setattr(attention_kernel, "_launch_bwd_preprocess_chunk", lambda *_a, **_kw: None)
    monkeypatch.setattr(attention_kernel, "_launch_bwd_dkv_chunk", lambda *_a, **_kw: None)
    monkeypatch.setattr(attention_kernel, "_launch_bwd_dq_chunk", lambda *_a, **_kw: None)
    q = torch.randn(1, 4, 8, 16, requires_grad=True)
    k = torch.randn(1, 2, 8, 16, requires_grad=True)
    v = torch.randn(1, 2, 8, 16, requires_grad=True)
    sinks = torch.randn(1, 4, 8, 1, requires_grad=True)
    first = torch.zeros(1, 8, dtype=torch.int32)
    kv_q_end = torch.full((1, 1), 8, dtype=torch.int32)

    bias = torch.randn(1, 4, 8, 8, requires_grad=True)
    gate_d = torch.randn(1, 8, 4, 16, requires_grad=True)
    out_d = attention_kernel._FusedInkling2Attention.apply(
        q, k, v, bias, sinks, first, None, kv_q_end, 0.25, gate_d, False, False, True
    )
    out_d.sum().backward(retain_graph=True)
    with pytest.raises(RuntimeError, match="overwrite_gate=True does not support retain_graph=True"):
        out_d.sum().backward()

    rel = torch.randn(1, 4, 8, 4, requires_grad=True)
    proj = torch.randn(4, 8, requires_grad=True)
    gate_f = torch.randn(1, 8, 4, 16, requires_grad=True)
    out_f = attention_kernel._FusedInkling2AttentionFactorized.apply(
        q, k, v, rel, proj, sinks, first, None, kv_q_end, 0.25, gate_f, False, True
    )
    out_f.sum().backward(retain_graph=True)
    with pytest.raises(RuntimeError, match="overwrite_gate=True does not support retain_graph=True"):
        out_f.sum().backward()


def test_factorized_attention_grad_enabled_budget_inside_autograd_function(monkeypatch):
    """Inside ``_FusedInkling2AttentionFactorized.{forward,backward}``, ``torch.is_grad_enabled()`` is ``False``, so
    passing ``grad_enabled=save_lse`` / ``True`` keeps the 14 GiB XL grad floor active (resolving to 800 MiB at 9 GiB
    free instead of silently upgrading to 1600 MiB)."""
    gib = 1 << 30
    dev = torch.device("cuda:0")
    observed: list[tuple[str, int]] = []
    orig_resolve = attention_kernel._resolve_active_factorized_budget_bytes

    def spy_resolve(device, *, grad_enabled=None):
        val = orig_resolve(dev, grad_enabled=grad_enabled)
        observed.append(("fwd" if grad_enabled is not True else "bwd_or_grad", val))
        return val

    monkeypatch.setattr(attention_kernel, "_resolve_active_factorized_budget_bytes", spy_resolve)
    monkeypatch.setattr(attention_kernel, "_launch_fwd_chunk", lambda *_a, **_kw: None)
    monkeypatch.setattr(attention_kernel, "_launch_bwd_preprocess_chunk", lambda *_a, **_kw: None)
    monkeypatch.setattr(attention_kernel, "_launch_bwd_dkv_chunk", lambda *_a, **_kw: None)
    monkeypatch.setattr(attention_kernel, "_launch_bwd_dq_chunk", lambda *_a, **_kw: None)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _d: 110 * gib)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _d: 110 * gib)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d: (9 * gib, 119 * gib))
    attention_kernel._bias_usable_total.clear()
    attention_kernel._bias_poll_count.clear()
    attention_kernel._bias_last_poll_alloc.clear()
    try:
        q = torch.randn(1, 4, 8, 16, requires_grad=True)
        k = torch.randn(1, 2, 8, 16, requires_grad=True)
        v = torch.randn(1, 2, 8, 16, requires_grad=True)
        rel = torch.randn(1, 4, 8, 4, requires_grad=True)
        proj = torch.randn(4, 8, requires_grad=True)
        sinks = torch.randn(1, 4, 8, 1, requires_grad=True)
        first = torch.zeros(1, 8, dtype=torch.int32)
        kv_q_end = torch.full((1, 1), 8, dtype=torch.int32)

        # Autograd forward+backward at 9 GiB free must stay at 800 MiB (below 14 GiB XL grad floor).
        out = attention_kernel._FusedInkling2AttentionFactorized.apply(
            q, k, v, rel, proj, sinks, first, None, kv_q_end, 0.25, None, False, False
        )
        out.sum().backward()
        assert len(observed) == 2
        assert all(val == attention_kernel._FACTORIZED_BIAS_LARGE_BUDGET_BYTES for _, val in observed)

        # Under no_grad (save_lse=False), 9 GiB free exceeds the 7.5 GiB XL no_grad floor -> upgrades to 1600 MiB.
        observed.clear()
        with torch.no_grad():
            attention_kernel._run_inkling2_attention_factorized_fwd(
                q, k, v, rel, proj, sinks, first, None, 0.25, None, False, save_lse=False
            )
        assert observed == [("fwd", attention_kernel._FACTORIZED_BIAS_XL_BUDGET_BYTES)]
    finally:
        attention_kernel._bias_usable_total.clear()
        attention_kernel._bias_poll_count.clear()
        attention_kernel._bias_last_poll_alloc.clear()


def test_cross_layer_dx_spec_and_eligibility_guards(monkeypatch):
    """``_CrossLayerDxSpec`` survives pytree ``tree_map`` without cloning its shared box, and
    ``_can_use_cross_layer_dx_accum`` allows FSDP2 hooks/DTensors while rejecting unsafe hooks, dtype casts, and
    excessive block counts."""
    box: list[list[torch.Tensor | None] | None] = [None]
    spec = inkling2_family._CrossLayerDxSpec(box, 0b10, 0b110)
    mapped = pytree.tree_map(lambda x: x, {"_cross_dx_spec": spec, "x": torch.zeros(1)})
    assert mapped["_cross_dx_spec"] is spec and mapped["_cross_dx_spec"].box is box

    model = _model().model
    hidden = model.config.hidden_size

    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self):
            return True

    # On CPU tensors, eligibility must be False.
    x_cpu = torch.randn(1, 4, hidden, requires_grad=True)
    assert not inkling2_family._can_use_cross_layer_dx_accum(model, x_cpu, {})

    # With CUDA-flagged tensors and valid structure, eligibility must be True.
    x_cuda = x_cpu.as_subclass(_FakeCudaTensor)
    assert inkling2_family._can_use_cross_layer_dx_accum(model, x_cuda, {})
    assert not inkling2_family._can_use_cross_layer_dx_accum(model, x_cuda, {"block_states": x_cuda})

    # Non-FSDP forward hook or forward_pre hook on a decoder layer must reject.
    h_fwd = model.layers[1].register_forward_hook(lambda *_a: None)
    try:
        assert not inkling2_family._can_use_cross_layer_dx_accum(model, x_cuda, {})
    finally:
        h_fwd.remove()
    h_pre = model.layers[1].register_forward_pre_hook(lambda *_a: None)
    try:
        assert not inkling2_family._can_use_cross_layer_dx_accum(model, x_cuda, {})
    finally:
        h_pre.remove()

    # FSDP2 state hooks and FSDP-owned sharded DTensors are allowed unless cast_forward_inputs/output_dtype changes
    # dtype; unowned DTensors (e.g. ignored_params) must reject.
    layer1 = model.layers[1]

    class _FakeFSDPState:
        _mp_policy = types.SimpleNamespace(cast_forward_inputs=True, param_dtype=x_cuda.dtype, output_dtype=None)
        _fsdp_param_group = types.SimpleNamespace(
            fsdp_params=[types.SimpleNamespace(sharded_param=layer1.mlp_input.query)]
        )

        def _pre(self, *_a):
            pass

        def _post(self, *_a):
            pass

    state = _FakeFSDPState()
    monkeypatch.setattr(layer1, "_get_fsdp_state", lambda: state, raising=False)
    h_fp = layer1.register_forward_pre_hook(state._pre)
    h_fo = layer1.register_forward_hook(state._post)
    monkeypatch.setattr(layer1.mlp_input.query, "_local_tensor", torch.zeros(1), raising=False)
    try:
        assert inkling2_family._can_use_cross_layer_dx_accum(model, x_cuda, {})
        # Unowned DTensor (not in fsdp_params) on an FSDP layer must reject.
        state._fsdp_param_group = types.SimpleNamespace(fsdp_params=[])
        assert not inkling2_family._can_use_cross_layer_dx_accum(model, x_cuda, {})
        state._fsdp_param_group = types.SimpleNamespace(
            fsdp_params=[types.SimpleNamespace(sharded_param=layer1.mlp_input.query)]
        )
        # cast_forward_inputs mismatch and output_dtype mismatch must both reject.
        state._mp_policy = types.SimpleNamespace(
            cast_forward_inputs=True, param_dtype=torch.bfloat16, output_dtype=None
        )
        assert not inkling2_family._can_use_cross_layer_dx_accum(model, x_cuda, {})
        state._mp_policy = types.SimpleNamespace(
            cast_forward_inputs=False, param_dtype=x_cuda.dtype, output_dtype=torch.bfloat16
        )
        assert not inkling2_family._can_use_cross_layer_dx_accum(model, x_cuda, {})
    finally:
        h_fp.remove()
        h_fo.remove()

    # Non-FSDP DTensor on a decoder layer must reject.
    monkeypatch.setattr(model.layers[2].mlp_input.query, "_local_tensor", torch.zeros(1), raising=False)
    assert not inkling2_family._can_use_cross_layer_dx_accum(model, x_cuda, {})

    # Excessive block count (> MAX_DIRECT_BLOCKS), zero blocks, and attention_input=None after a boundary must reject.
    model2 = _model().model
    assert inkling2_family._can_use_cross_layer_dx_accum(model2, x_cuda, {})
    monkeypatch.setattr(inkling2_family, "MAX_DIRECT_BLOCKS", 1)
    assert not inkling2_family._can_use_cross_layer_dx_accum(model2, x_cuda, {})
    monkeypatch.setattr(inkling2_family, "MAX_DIRECT_BLOCKS", 8)
    for layer in model2.layers:
        monkeypatch.setattr(layer, "is_block_boundary", False)
    assert not inkling2_family._can_use_cross_layer_dx_accum(model2, x_cuda, {})
    monkeypatch.setattr(model2.layers[0], "is_block_boundary", True)
    monkeypatch.setattr(model2.layers[1], "attention_input", None)
    assert not inkling2_family._can_use_cross_layer_dx_accum(model2, x_cuda, {})


def test_tma_flags_eligibility_and_fallback(monkeypatch):
    """``_resolve_tma_flags`` defaults TMA+warp specialization on for SM100+, off on SM90 (overrideable via
    ``HALO_INKLING2_ATTN_TMA``), and falls back cleanly on small tensors, fp32, unaligned shapes, or SM80."""
    monkeypatch.setattr(attention_kernel, "_ensure_triton_allocator", lambda: None)
    monkeypatch.setattr(attention_kernel, "_device_cc", lambda _d: 90)
    monkeypatch.setattr(triton.knobs.runtime, "interpret", False)
    assert attention_kernel._resolve_tma_flags(0, torch.bfloat16, 128, True, True, 512, 128, 0, 262144, True) == (
        False,
        False,
    )
    monkeypatch.setenv("HALO_INKLING2_ATTN_TMA", "1")
    assert attention_kernel._resolve_tma_flags(0, torch.bfloat16, 128, True, True, 512, 128, 0, 262144, True) == (
        True,
        False,
    )
    monkeypatch.delenv("HALO_INKLING2_ATTN_TMA", raising=False)
    monkeypatch.setattr(attention_kernel, "_device_cc", lambda _d: 103)
    assert attention_kernel._resolve_tma_flags(0, torch.bfloat16, 128, True, True, 512, 128, 0, 262144, True) == (
        True,
        True,
    )
    assert attention_kernel._resolve_tma_flags(
        0, torch.bfloat16, 128, True, True, 512, 128, 0, 262144, True, allow_warp_spec=False
    ) == (True, False)
    # Rejections: SM80, <128 KiB, fp32, odd D/L, align_or != 0, env off.
    monkeypatch.setattr(attention_kernel, "_device_cc", lambda _d: 80)
    assert attention_kernel._resolve_tma_flags(0, torch.bfloat16, 128, True, True, 512, 128, 0, 262144, True) == (
        False,
        False,
    )
    monkeypatch.setattr(attention_kernel, "_device_cc", lambda _d: 103)
    assert attention_kernel._resolve_tma_flags(0, torch.bfloat16, 128, True, True, 512, 128, 0, 65536, True) == (
        False,
        False,
    )
    assert attention_kernel._resolve_tma_flags(0, torch.float32, 128, True, True, 512, 128, 0, 262144, True) == (
        False,
        False,
    )
    assert attention_kernel._resolve_tma_flags(0, torch.bfloat16, 128, True, False, 512, 128, 0, 262144, True) == (
        False,
        False,
    )
    assert attention_kernel._resolve_tma_flags(0, torch.bfloat16, 128, True, True, 512, 128, 2, 262144, True) == (
        False,
        False,
    )
    monkeypatch.setenv("HALO_INKLING2_ATTN_WARP_SPEC", "0")
    assert attention_kernel._resolve_tma_flags(0, torch.bfloat16, 128, True, True, 512, 128, 0, 262144, True) == (
        True,
        False,
    )
    monkeypatch.setenv("HALO_INKLING2_ATTN_TMA", "0")
    assert attention_kernel._resolve_tma_flags(0, torch.bfloat16, 128, True, True, 512, 128, 0, 262144, True) == (
        False,
        False,
    )


def test_ensure_triton_allocator_reinstalls_after_null_reset():
    """``_ensure_triton_allocator`` re-installs after an external caller (e.g. ``torch.compile``) resets it."""
    alloc_mod = attention_kernel._TRITON_ALLOC_MOD
    null_cls = attention_kernel._TRITON_NULL_ALLOC
    assert alloc_mod is not None and null_cls is not None
    orig_alloc = attention_kernel._current_triton_allocator()
    assert orig_alloc is not None
    try:
        triton.set_allocator(null_cls())
        assert isinstance(attention_kernel._current_triton_allocator(), null_cls)
        attention_kernel._ensure_triton_allocator()
        assert attention_kernel._current_triton_allocator() is attention_kernel._alloc_triton_scratch
        triton.set_allocator(null_cls())
        attention_kernel._ensure_triton_allocator()
        assert attention_kernel._current_triton_allocator() is attention_kernel._alloc_triton_scratch
    finally:
        triton.set_allocator(orig_alloc)


def test_estimate_free_vram_deduplicates_uncertainty_band_polls(monkeypatch):
    """Consecutive bias-budget checks within 256 MiB of the last poll reuse the cached VRAM estimate instead of
    issuing back-to-back ``cuMemGetInfo`` driver calls inside the uncertainty band."""
    dev = torch.device("cuda", 0)
    calls = 0
    alloc_bytes = 60 << 30
    res_bytes = 60 << 30
    free_bytes = (27 << 30) // 2  # 13.5 GiB: inside the 14 GiB XL uncertainty band [13 GiB, 16 GiB]

    def fake_mem_get_info(_device):
        nonlocal calls
        calls += 1
        return free_bytes, 80 << 30

    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _d: alloc_bytes)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _d: res_bytes)
    monkeypatch.setattr(torch.cuda, "mem_get_info", fake_mem_get_info)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    attention_kernel._bias_usable_total.clear()
    attention_kernel._bias_poll_count.clear()
    attention_kernel._bias_last_poll_alloc.clear()
    try:
        # Warm up past the initial 4 warmup polls so the steady-state delta cache activates on poll 5.
        for _ in range(5):
            attention_kernel._estimate_free_vram_bytes(dev, 14 << 30)
        assert calls == 4

        # Inside the [required - 1 GiB, required + 2 GiB] band with unchanged allocation: zero extra mem_get_info polls.
        assert attention_kernel._resolve_active_factorized_budget_bytes(dev) == (800 * 1024 * 1024)
        assert should_factorize_relative_bias(1, 48, 16384, 1024, 2, device=dev) is True
        assert calls == 4

        # Once allocated shifts by >= 256 MiB, the next uncertainty-band check refreshes via mem_get_info.
        alloc_bytes += 300 << 20
        assert attention_kernel._resolve_active_factorized_budget_bytes(dev) == (800 * 1024 * 1024)
        assert calls == 5
    finally:
        attention_kernel._bias_usable_total.clear()
        attention_kernel._bias_poll_count.clear()
        attention_kernel._bias_last_poll_alloc.clear()


def test_maybe_disable_ckpt_rng_state_guards():
    """``_maybe_disable_ckpt_rng_state`` injects ``preserve_rng_state=False`` only on RNG-free decoder layers and
    never overrides explicit ``preserve_rng_state``, nonzero dropout, or non-FSDP hooks."""
    captured: list[dict] = []

    def fake_ckpt(fn, *args, **kwargs):
        captured.append(dict(kwargs))
        return fn(*args)

    class _FakeLayer(nn.Module):
        def __init__(self, attn_drop: float = 0.0, drop_p: float = 0.0):
            super().__init__()
            self.gradient_checkpointing = True
            self.self_attn = nn.Module()
            self.self_attn.attention_dropout = attn_drop
            self.self_attn.drop = nn.Dropout(p=drop_p)
            self.mlp = nn.Module()
            self.mlp.router_jitter_noise = 0.0

    # 1. RNG-free layer with scoped partial(checkpoint, use_reentrant=True) gets preserve_rng_state=False + _ep_scoped.
    with mock.patch.object(torch.utils.checkpoint, "checkpoint", fake_ckpt):
        base = functools.partial(torch.utils.checkpoint.checkpoint, use_reentrant=True)

        @functools.wraps(base)
        def scoped(*args, **kwargs):
            return base(*args, **kwargs)

        scoped._ep_scoped = True
        layer = _FakeLayer(attn_drop=0.0, drop_p=0.0)
        layer._gradient_checkpointing_func = scoped
        inkling2_family._maybe_disable_ckpt_rng_state(layer)
        assert getattr(layer._gradient_checkpointing_func, "_ep_scoped", False) is True
        assert getattr(layer._gradient_checkpointing_func, inkling2_family._NO_RNG_CKPT_ATTR, False) is True
        layer._gradient_checkpointing_func(lambda x: x, 1)
        assert captured[-1]["preserve_rng_state"] is False
        # Caller override wins at call time.
        layer._gradient_checkpointing_func(lambda x: x, 1, preserve_rng_state=True)
        assert captured[-1]["preserve_rng_state"] is True

        # 2. Explicit preserve_rng_state=True in partial is refused.
        explicit = _FakeLayer()
        explicit._gradient_checkpointing_func = functools.partial(
            torch.utils.checkpoint.checkpoint, use_reentrant=True, preserve_rng_state=True
        )
        inkling2_family._maybe_disable_ckpt_rng_state(explicit)
        assert not getattr(explicit._gradient_checkpointing_func, inkling2_family._NO_RNG_CKPT_ATTR, False)

        # 3. Nonzero attention_dropout or child Dropout(p>0) is refused.
        for bad in (_FakeLayer(attn_drop=0.1, drop_p=0.0), _FakeLayer(attn_drop=0.0, drop_p=0.05)):
            bad._gradient_checkpointing_func = torch.utils.checkpoint.checkpoint
            inkling2_family._maybe_disable_ckpt_rng_state(bad)
            assert not getattr(bad._gradient_checkpointing_func, inkling2_family._NO_RNG_CKPT_ATTR, False)

        # 4. Non-FSDP forward hook is refused.
        hooked = _FakeLayer()
        hooked._gradient_checkpointing_func = torch.utils.checkpoint.checkpoint
        hooked.self_attn.register_forward_hook(lambda _m, _i, o: o)
        inkling2_family._maybe_disable_ckpt_rng_state(hooked)
        assert not getattr(hooked._gradient_checkpointing_func, inkling2_family._NO_RNG_CKPT_ATTR, False)


def test_inkling2_proj_replay_exact_parity_and_lease_cleanup():
    """Pass-1/Pass-2 replay for ``_FusedFrozenBaseLoraLinear`` and ``_FusedSharedInputProjections`` skips Pass-2
    forward GEMMs, matches eager forward/backward outputs bit-for-bit, and releases leases on replay and exception."""
    torch.manual_seed(7)
    live_leases: list[int] = [0]

    class _FakeLease:
        def __init__(self, nbytes: int):
            self.nbytes = nbytes
            self.released = False
            live_leases[0] += nbytes

        def release(self) -> None:
            if not self.released:
                self.released = True
                live_leases[0] -= self.nbytes

    def fake_reserve(_device, nbytes: int, *, reserve_margin_bytes: int = 0):
        del reserve_margin_bytes
        return _FakeLease(nbytes) if nbytes > 0 else None

    # 1. _FusedFrozenBaseLoraLinear Pass-1 stash -> Pass-2 replay vs eager.
    x_base = torch.randn(2, 6, 32)
    w_base = torch.randn(24, 32)
    a_base = torch.randn(4, 32)
    b_base = torch.randn(24, 4)
    dy = torch.randn(2, 6, 24)

    x_ref = x_base.clone().requires_grad_()
    a_ref = a_base.clone().requires_grad_()
    b_ref = b_base.clone().requires_grad_()
    y_ref = inkling2_family._apply_fused_frozen_base_lora_linear(x_ref, w_base, a_ref, b_ref, 1.5, torch.float32)
    y_ref.backward(dy)

    x_got = x_base.clone().requires_grad_()
    a_got = a_base.clone().requires_grad_()
    b_got = b_base.clone().requires_grad_()
    slot: dict = {}
    with mock.patch.object(inkling2_family, "_reserve_inkling2_proj_replay_bytes", fake_reserve):
        with torch.no_grad():
            y_p1 = inkling2_family._apply_fused_frozen_base_lora_linear(
                x_got,
                w_base,
                a_got,
                b_got,
                1.5,
                torch.float32,
                replay_slot=slot,
                replay_key="o_proj",
                is_recompute=False,
            )
        assert "o_proj" in slot and live_leases[0] > 0
        assert torch.equal(y_p1, y_ref.detach())
        with mock.patch.object(
            inkling2_family,
            "_run_fused_frozen_base_lora_fwd",
            side_effect=AssertionError("Pass-2 must replay without recomputing forward GEMMs"),
        ):
            y_p2 = inkling2_family._apply_fused_frozen_base_lora_linear(
                x_got,
                w_base,
                a_got,
                b_got,
                1.5,
                torch.float32,
                replay_slot=slot,
                replay_key="o_proj",
                is_recompute=True,
            )
        assert live_leases[0] == 0
        y_p2.backward(dy)
    assert torch.equal(y_p2.detach(), y_ref.detach())
    assert torch.equal(x_got.grad, x_ref.grad)
    assert torch.equal(a_got.grad, a_ref.grad)
    assert torch.equal(b_got.grad, b_ref.grad)

    # 2. _FusedSharedInputProjections (mixed LoRA + plain frozen + tiny frozen slots) Pass-1 -> Pass-2 replay.
    w0, a0, b0 = torch.randn(32, 32), torch.randn(4, 32), torch.randn(32, 4)
    w1, a1, b1 = torch.randn(16, 32), torch.randn(6, 32), torch.randn(16, 6)
    w2 = torch.randn(8, 32)  # tiny plain frozen (<= 128)
    w3 = torch.randn(144, 32)  # large plain frozen (> 128)
    dys = (torch.randn(2, 6, 32), torch.randn(2, 6, 16), torch.randn(2, 6, 8), torch.randn(2, 6, 144))

    xs_ref = x_base.clone().requires_grad_()
    a0_r, b0_r = a0.clone().requires_grad_(), b0.clone().requires_grad_()
    a1_r, b1_r = a1.clone().requires_grad_(), b1.clone().requires_grad_()
    specs_ref = [
        (w0, a0_r, b0_r, 2.0, torch.float32),
        (w1, a1_r, b1_r, 0.5, torch.float32),
        (w2, None, None, 0.0, torch.float32),
        (w3, None, None, 0.0, torch.float32),
    ]
    outs_ref = inkling2_family._apply_fused_shared_projections(xs_ref, specs_ref)
    sum((o * g).sum() for o, g in zip(outs_ref, dys, strict=True)).backward()

    xs_got = x_base.clone().requires_grad_()
    a0_g, b0_g = a0.clone().requires_grad_(), b0.clone().requires_grad_()
    a1_g, b1_g = a1.clone().requires_grad_(), b1.clone().requires_grad_()
    specs_got = [
        (w0, a0_g, b0_g, 2.0, torch.float32),
        (w1, a1_g, b1_g, 0.5, torch.float32),
        (w2, None, None, 0.0, torch.float32),
        (w3, None, None, 0.0, torch.float32),
    ]
    shared_slot: dict = {}
    with mock.patch.object(inkling2_family, "_reserve_inkling2_proj_replay_bytes", fake_reserve):
        with torch.no_grad():
            outs_p1 = inkling2_family._apply_fused_shared_projections(
                xs_got, specs_got, replay_slot=shared_slot, replay_key="shared", is_recompute=False
            )
        assert "shared" in shared_slot and live_leases[0] > 0
        for o1, o_r in zip(outs_p1, outs_ref, strict=True):
            assert torch.equal(o1, o_r.detach())
        with mock.patch.object(
            inkling2_family,
            "_run_fused_shared_projections_fwd",
            side_effect=AssertionError("Pass-2 must replay without recomputing shared forward GEMMs"),
        ):
            outs_p2 = inkling2_family._apply_fused_shared_projections(
                xs_got, specs_got, replay_slot=shared_slot, replay_key="shared", is_recompute=True
            )
        assert live_leases[0] == 0
        sum((o * g).sum() for o, g in zip(outs_p2, dys, strict=True)).backward()
    for o2, o_r in zip(outs_p2, outs_ref, strict=True):
        assert torch.equal(o2.detach(), o_r.detach())
    for g_got, g_ref in (
        (xs_got.grad, xs_ref.grad),
        (a0_g.grad, a0_r.grad),
        (b0_g.grad, b0_r.grad),
        (a1_g.grad, a1_r.grad),
        (b1_g.grad, b1_r.grad),
    ):
        assert torch.equal(g_got, g_ref)

    # 3. _inkling2_proj_replay_scope releases Pass-1 stashed leases if an exception aborts Pass 1, and skips non-reentrant.
    dummy_mod = nn.Module()
    scope = RecomputeScope(is_reentrant=True)
    with mock.patch.object(inkling2_family, "_reserve_inkling2_proj_replay_bytes", fake_reserve):
        with (
            pytest.raises(RuntimeError, match="abort"),
            scope,
            inkling2_family._inkling2_proj_replay_scope(dummy_mod) as (sc_slot, is_rec),
        ):
            assert sc_slot is not None and not is_rec
            with torch.no_grad():
                inkling2_family._apply_fused_frozen_base_lora_linear(
                    x_got, w_base, a_got, b_got, 1.5, torch.float32, replay_slot=sc_slot, replay_key="o_proj"
                )
            assert live_leases[0] > 0
            raise RuntimeError("abort")
    assert live_leases[0] == 0
    non_reentrant = RecomputeScope(is_reentrant=False)
    with non_reentrant, inkling2_family._inkling2_proj_replay_scope(dummy_mod) as (nr_slot, nr_rec):
        assert nr_slot is None and not nr_rec


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
