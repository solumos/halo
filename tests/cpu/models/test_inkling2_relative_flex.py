"""``inkling2_relative_flex`` off CUDA: its block mask against the dense mask it stands for, its logits against the
eager path on padded and packed rows, KV-cache decoding, the warm-up's coverage of the first training and scoring
rows, the family's short convolutions on packed rows, and the resolver's choice of the kernel."""

from __future__ import annotations

import contextlib
import re
import types
from unittest import mock

import pytest
import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import triton
from torch.nn.attention import flex_attention as flex_attention_module
from torch.nn.attention.flex_attention import create_block_mask, create_mask, flex_attention
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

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
) -> str:
    names = kernel_fn.arg_names
    attrs = {(names.index(name),): [["tt.divisibility", 16]] for name in divisible}
    asm = triton.compile(
        ASTSource(fn=kernel_fn, signature=signature, constexprs=constexprs, attrs=attrs),
        target=target,
        options=options,
    ).asm
    assert f'ttg.target = "cuda:{target.arch}"' in asm["ttgir"], f"not compiled for sm_{target.arch}"
    return asm["ptx"]


def test_dkv_split_g_handles_b300_wave_tail_without_splitting_h200():
    """B300 (160 SMs) splits 512-CTA sliding and factorized full dKV (3.20 waves = 80% eff) to split_g=2 (91.4% eff);
    H200 (132 SMs, 97% eff) stays unsplit, while under-subscribed short sequences still split."""
    assert _resolve_dkv_split_g(1, 8, 6, 16, has_far=False, num_sms=132) == 6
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
    fwd_ptx = _compile_attn_ptx(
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
            "INPUT_PRECISION": "tf32",
            "BLOCK_M": fwd_bm,
            "BLOCK_N": fwd_bn,
            "BLOCK_N_FAR": fwd_bn_far,
            "HEAD_DIM_PADDED": head_dim_padded,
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
    assert _ptx_local_bytes(fwd_ptx) == 0, f"SM{cc} fwd has_far={has_far} spilled {_ptx_local_bytes(fwd_ptx)} B"
    assert "st.local" not in fwd_ptx and "ld.local" not in fwd_ptx

    dq_bm, dq_bn, dq_bn_far, dq_warps, dq_stages = _resolve_bwd_dq_config(
        torch.bfloat16, head_dim_padded, use_wide_far=has_far
    )
    for in_place_dbias in (False, True):
        dq_ptx = _compile_attn_ptx(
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
                "INPUT_PRECISION": "tf32",
                "BLOCK_M": dq_bm,
                "BLOCK_N": dq_bn,
                "BLOCK_N_FAR": dq_bn_far,
                "HEAD_DIM_PADDED": head_dim_padded,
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
            f"SM{cc} bwd_dq has_far={has_far} in_place={in_place_dbias} spilled {_ptx_local_bytes(dq_ptx)} B"
        )
        assert "st.local" not in dq_ptx and "ld.local" not in dq_ptx

    dkv_bm, dkv_bn, dkv_warps, dkv_stages = _resolve_bwd_dkv_config(torch.bfloat16, head_dim_padded)
    dkv_ptx = _compile_attn_ptx(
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
            "HAS_PAD_MASK": False,
            "HAS_FAR": has_far,
            "COMPUTE_DK": True,
            "COMPUTE_DV": True,
            "EVEN_D": True,
            "EVEN_L": True,
            "SWAP_GRID": not has_far,
            "INPUT_PRECISION": "tf32",
            "BLOCK_M": dkv_bm,
            "BLOCK_N": dkv_bn,
            "HEAD_DIM_PADDED": head_dim_padded,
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
    assert _ptx_local_bytes(dkv_ptx) == 0, f"SM{cc} bwd_dkv has_far={has_far} spilled {_ptx_local_bytes(dkv_ptx)} B"
    assert "st.local" not in dkv_ptx and "ld.local" not in dkv_ptx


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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
