#!/usr/bin/env python
"""Nemotron-H's Mamba scan against upstream's and against each document run alone, and the values upstream's trainer
reads differently from the release and both engines. ``in_proj`` is scaled up where a row must cross: at stock init a
crossed boundary moves the logits by rounding alone."""

from types import ModuleType, SimpleNamespace

import peft.tuners.tuners_utils as peft_tuners_utils
import pytest
import torch
from accelerate import PartialState
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file, save_file
from transformers import AutoModelForImageTextToText, NemotronHConfig, NemotronHForCausalLM
from transformers.models.jamba import JambaConfig
from transformers.models.nemotron_h import modeling_nemotron_h as nemotron_modeling
from transformers.models.nemotron_h_omni.modeling_nemotron_h_omni import NemotronH_Omni_Reasoning_V3
from transformers.models.radio import modeling_radio as radio_modeling
from transformers.models.radio.configuration_radio import RadioConfig

from halo.checkpoint.tools import adapter_merge
from halo.data.collators.collator_rules import reject_multi_document_rows
from halo.data.collators.factory import select_data_collator
from halo.kernels.causal_conv1d import is_causal_conv1d_supported, uses_fused_causal_conv1d_kernel
from halo.kernels.grouped_gated_rmsnorm import is_grouped_gated_rmsnorm_supported
from halo.kernels.mamba2_ssd import is_mamba2_ssd_supported
from halo.kernels.relu2 import fused_relu2, is_relu2_activation
from halo.model_loading.checkpoint_coverage import from_pretrained_verified
from halo.model_loading.lazy_safetensors.materialization import init_checkpoint_absent_modules
from halo.model_loading.model_preparation import apply_family_patches, auto_load_model
from halo.models import kernel_warmups, recompute_terminal
from halo.models.attention.backend_setup import ensure_flash_mask_memo, is_memoized_all_ones_mask, mark_all_ones_mask
from halo.models.attention.tree import resolve_tree_plan_options
from halo.models.families import nemotron_h
from halo.models.families.nemotron_h import (
    UPSTREAM_ATTENTION_FORWARD,
    UPSTREAM_BLOCK_FORWARD,
    UPSTREAM_CREATE_RECURRENT_ATTENTION_MASK,
    UPSTREAM_MAMBA2_CHUNK_SCAN,
    UPSTREAM_MAMBA2_MIXER_FORWARD,
    UPSTREAM_MAMBA2_MIXER_INIT,
    UPSTREAM_MAMBA2_SPLIT_CONV1D_SCAN_COMBINED,
    UPSTREAM_MLP_FORWARD,
    UPSTREAM_MODEL_FORWARD,
    UPSTREAM_PEFT_MAMBA_TARGET_CHECK,
    UPSTREAM_RADIO_LAYER_SCALE_INIT,
    UPSTREAM_RMS_NORM_GATED_FORWARD,
    apply_nemotron_h_patches,
)
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from halo.models.segment_markers import reject_pipeline_packed_rows, segment_markers_for
from tests.common.models import TINY_NEMOTRON_H_CONFIG
from tests.common.nemotron_h import write_tiny_hub_checkpoint
from tests.common.packed_flash_varlen import padding_tokenizer
from tests.common.tiny_models import TINY_MOE_VLM_FAMILIES, tiny_family_model, word_level_tokenizer

_SEED = 1234
_COMPOSITE = TINY_MOE_VLM_FAMILIES["nemotron_h_omni"]
_MIXER = nemotron_modeling.NemotronHMamba2Mixer
_NORM_GATED = nemotron_modeling.NemotronHRMSNormGated
_MLP = nemotron_modeling.NemotronHMLP
_ATTN = nemotron_modeling.NemotronHAttention
_BLOCK = nemotron_modeling.NemotronHBlock
_MODEL = nemotron_modeling.NemotronHModel
_SCALE = radio_modeling.RadioLayerScale
# Not read off the modules here: a test module collected earlier may have built a tiny Nemotron-H, which patches them.
_STOCK_ATTRIBUTES = {
    (nemotron_modeling, "mamba2_chunk_scan"): UPSTREAM_MAMBA2_CHUNK_SCAN,
    (nemotron_modeling, "mamba2_split_conv1d_scan_combined"): UPSTREAM_MAMBA2_SPLIT_CONV1D_SCAN_COMBINED,
    (nemotron_modeling, "create_recurrent_attention_mask"): UPSTREAM_CREATE_RECURRENT_ATTENTION_MASK,
    (_MIXER, "__init__"): UPSTREAM_MAMBA2_MIXER_INIT,
    (_MIXER, "forward"): UPSTREAM_MAMBA2_MIXER_FORWARD,
    (_NORM_GATED, "forward"): UPSTREAM_RMS_NORM_GATED_FORWARD,
    (_MLP, "forward"): UPSTREAM_MLP_FORWARD,
    (_ATTN, "forward"): UPSTREAM_ATTENTION_FORWARD,
    (_BLOCK, "forward"): UPSTREAM_BLOCK_FORWARD,
    (_MODEL, "forward"): UPSTREAM_MODEL_FORWARD,
    (_SCALE, "__init__"): UPSTREAM_RADIO_LAYER_SCALE_INIT,
    (peft_tuners_utils, "_check_lora_target_modules_mamba"): UPSTREAM_PEFT_MAMBA_TARGET_CHECK,
}
_HEADS, _HEAD_DIM, _STATE, _GROUPS, _CHUNK = 8, 8, 8, 2, 8
_LENGTHS = (20, 7, 33, 8, 1)
# fp32 rounding of a sum over a chunk, against upstream's and against a document alone.
_EXACT = 1e-5
# The whole-row and stock-scan controls, which must move the row well past any rounding.
_CROSSED = 1e-2
# What the floor moves on a mixer whose every time step sits under it.
_FLOOR_MOVES = 1e-3


def _restore_stock_attributes(monkeypatch) -> None:
    for (owner, name), value in _STOCK_ATTRIBUTES.items():
        monkeypatch.setattr(owner, name, value)


@pytest.fixture
def stock(monkeypatch):
    _restore_stock_attributes(monkeypatch)


@pytest.fixture
def patched(stock):
    apply_nemotron_h_patches()


def _rel(value: torch.Tensor, reference: torch.Tensor) -> float:
    return ((value - reference).abs().max() / reference.abs().max().clamp_min(1e-12)).item()


def _scan_inputs(batch: int, length: int, requires_grad: bool = False) -> dict:
    generator = torch.Generator().manual_seed(_SEED + length)
    inputs = {
        "hidden_states": torch.randn(batch, length, _HEADS, _HEAD_DIM, generator=generator),
        "dt": torch.randn(batch, length, _HEADS, generator=generator) - 3.0,
        "B": torch.randn(batch, length, _GROUPS, _STATE, generator=generator),
        "C": torch.randn(batch, length, _GROUPS, _STATE, generator=generator),
    }
    return {key: value.requires_grad_(requires_grad) for key, value in inputs.items()}


def _scan_arguments(**overrides) -> dict:
    arguments = {
        "A": -0.1 * torch.arange(1, _HEADS + 1, dtype=torch.float32),
        "chunk_size": _CHUNK,
        "D": torch.linspace(0.5, 1.5, _HEADS),
        "dt_bias": torch.linspace(-1.0, 1.0, _HEADS),
        "initial_states": None,
        "dt_softplus": True,
        "dt_limit": (0.0, float("inf")),
        "return_final_states": False,
    }
    return {**arguments, **overrides}


def _alone(scan, inputs: dict, spans: list[tuple[int, int, int]]) -> list[torch.Tensor]:
    """``scan`` per ``(row, start, stop)``, each span its own one-row input."""
    return [
        scan(**{key: value[row : row + 1, start:stop] for key, value in inputs.items()}, **_scan_arguments())
        for row, start, stop in spans
    ]


def _spans_of(lengths: tuple[int, ...], row: int = 0) -> list[tuple[int, int, int]]:
    edges = torch.tensor([0, *lengths]).cumsum(0).tolist()
    return [(row, start, stop) for start, stop in zip(edges[:-1], edges[1:], strict=True)]


def _seq_idx(lengths: tuple[int, ...]) -> torch.Tensor:
    return torch.cat([torch.full((length,), index) for index, length in enumerate(lengths)]).int().unsqueeze(0)


def _crossing_model(attn_implementation: str = "eager") -> NemotronHForCausalLM:
    torch.manual_seed(_SEED)
    model = NemotronHForCausalLM(NemotronHConfig(**TINY_NEMOTRON_H_CONFIG)).eval()
    model.config._attn_implementation = attn_implementation
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, _MIXER):
                module.in_proj.weight.mul_(50.0)
    return model


def _crossing_composite(attn_implementation: str = "eager"):
    torch.manual_seed(_SEED)
    model = tiny_family_model(_COMPOSITE).eval()
    model.config._attn_implementation = attn_implementation
    model.config.text_config._attn_implementation = attn_implementation
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, _MIXER):
                module.in_proj.weight.mul_(50.0)
    return model


def _row_ids(length: int) -> torch.Tensor:
    return torch.randint(4, 128, (1, length), generator=torch.Generator().manual_seed(_SEED))


def _packed_row(lengths: tuple[int, ...]) -> dict[str, torch.Tensor]:
    return {
        "input_ids": _row_ids(sum(lengths)),
        "position_ids": torch.cat([torch.arange(length) for length in lengths]).unsqueeze(0),
        "seq_idx": _seq_idx(lengths),
    }


def _row_vs_alone(model, row: dict, lengths: tuple[int, ...], **kwargs) -> float:
    """The worst relative logit gap between the row's documents and each document run alone."""
    with torch.no_grad():
        packed = model(**row, use_cache=False, **kwargs).logits
        gaps = []
        for _, start, stop in _spans_of(lengths):
            alone = model(input_ids=row["input_ids"][:, start:stop], use_cache=False, **kwargs).logits
            gaps.append(_rel(packed[:, start:stop], alone))
    return max(gaps)


@pytest.mark.parametrize(
    ("batch", "length"),
    [(1, 1), (1, 7), (1, 8), (1, 9), (2, 24), (3, 37)],
    ids=["one_token", "under_a_chunk", "one_chunk", "over_a_chunk", "two_rows_whole_chunks", "three_rows_padded"],
)
def test_the_grouped_body_equals_upstreams(batch, length):
    """Output and every input's gradient, at each way a row meets the chunk grid."""
    inputs = _scan_inputs(batch, length, requires_grad=True)
    upstream = UPSTREAM_MAMBA2_CHUNK_SCAN(**inputs, **_scan_arguments())
    upstream_grads = torch.autograd.grad(upstream.pow(2).sum(), list(inputs.values()))
    ours = nemotron_h._document_chunk_scan(**inputs, **_scan_arguments())
    grads = torch.autograd.grad(ours.pow(2).sum(), list(inputs.values()))
    assert ours.shape == upstream.shape
    assert _rel(ours, upstream) < _EXACT
    for grad, upstream_grad in zip(grads, upstream_grads, strict=True):
        assert _rel(grad, upstream_grad) < _EXACT


def test_the_grouped_body_carries_a_cached_state_as_upstreams():
    inputs = _scan_inputs(1, 24)
    upstream, upstream_final = UPSTREAM_MAMBA2_CHUNK_SCAN(**inputs, **_scan_arguments(return_final_states=True))
    ours, final = nemotron_h._document_chunk_scan(**inputs, **_scan_arguments(return_final_states=True))
    assert _rel(ours, upstream) < _EXACT and _rel(final, upstream_final) < _EXACT
    start = torch.randn(1, _HEADS, _HEAD_DIM, _STATE, generator=torch.Generator().manual_seed(_SEED))
    upstream = UPSTREAM_MAMBA2_CHUNK_SCAN(**inputs, **_scan_arguments(initial_states=start))
    ours = nemotron_h._document_chunk_scan(**inputs, **_scan_arguments(initial_states=start))
    assert _rel(ours, upstream) < _EXACT


def test_a_document_equals_itself_alone_and_the_whole_row_does_not():
    lengths = _LENGTHS
    inputs = _scan_inputs(1, sum(lengths), requires_grad=True)
    spans = _spans_of(lengths)
    alone = torch.cat(_alone(UPSTREAM_MAMBA2_CHUNK_SCAN, inputs, spans), dim=1)
    documents = nemotron_h._document_chunk_scan(**inputs, **_scan_arguments(), seq_idx=_seq_idx(lengths))
    assert _rel(documents, alone) < _EXACT
    whole = UPSTREAM_MAMBA2_CHUNK_SCAN(**inputs, **_scan_arguments())
    assert _rel(whole, alone) > _CROSSED

    tensors = list(inputs.values())
    alone_grads = torch.autograd.grad(alone.pow(2).sum(), tensors, retain_graph=True)
    for grad, reference in zip(torch.autograd.grad(documents.pow(2).sum(), tensors), alone_grads, strict=True):
        assert _rel(grad, reference) < _EXACT


def test_documents_of_several_rows_stay_on_their_rows():
    rows = ((9, 15), (24,), (3, 3, 18))
    seq_idx = torch.cat([_seq_idx(row) for row in rows])
    inputs = _scan_inputs(len(rows), 24)
    documents = nemotron_h._document_chunk_scan(**inputs, **_scan_arguments(), seq_idx=seq_idx)
    for row, lengths in enumerate(rows):
        spans = _spans_of(lengths, row)
        alone = torch.cat(_alone(UPSTREAM_MAMBA2_CHUNK_SCAN, inputs, spans), dim=1)
        assert _rel(documents[row : row + 1], alone) < _EXACT


def test_a_row_of_one_document_takes_no_layout(monkeypatch):
    """The markers a one-document row carries change nothing, and cost it no split and stack."""
    monkeypatch.setattr(nemotron_h, "_scan_documents", lambda *_a, **_k: pytest.fail("re-laid one document"))
    inputs = _scan_inputs(2, 24)
    seq_idx = torch.zeros(2, 24, dtype=torch.int32)
    out = nemotron_h._document_chunk_scan(**inputs, **_scan_arguments(), seq_idx=seq_idx)
    assert _rel(out, UPSTREAM_MAMBA2_CHUNK_SCAN(**inputs, **_scan_arguments())) < _EXACT


@pytest.mark.parametrize(
    ("lengths", "batches"),
    [
        ([128] * 64, 1),
        ([4096, 2048, 1024, 512, 256, 128, 64, 64], 7),
        ([1], 1),
    ],
    ids=["many_short", "skewed", "one"],
)
def test_documents_share_a_scan_only_within_the_padded_area(lengths, batches):
    planned = nemotron_h._padded_batches(lengths)
    assert len(planned) == batches
    assert sorted(index for batch in planned for index in batch) == list(range(len(lengths)))
    for batch in planned:
        members = [lengths[index] for index in batch]
        assert members[0] == max(members), "the padded width is its first member's"
        assert members[0] * len(members) <= nemotron_h._MAX_PADDED_AREA * sum(members)


def test_every_input_reaches_its_documents_through_one_split():
    """One slice per document would zero-fill the whole row per document in the backward, quadratic on a short-document
    row; a split's backward joins them at once."""
    lengths = (4,) * 16
    inputs = _scan_inputs(1, sum(lengths), requires_grad=True)
    out = nemotron_h._document_chunk_scan(**inputs, **_scan_arguments(), seq_idx=_seq_idx(lengths))
    seen, stack, names = set(), [out.grad_fn], []
    while stack:
        node = stack.pop()
        if node is None or node in seen:
            continue
        seen.add(node)
        names.append(type(node).__name__)
        stack.extend(next_node for next_node, _ in node.next_functions)
    assert names.count("SplitWithSizesBackward0") == len(inputs)


def test_a_cached_row_of_documents_is_refused():
    inputs = _scan_inputs(1, sum(_LENGTHS))
    with pytest.raises(ValueError, match="no one state"):
        nemotron_h._document_chunk_scan(
            **inputs, **_scan_arguments(return_final_states=True), seq_idx=_seq_idx(_LENGTHS)
        )


def test_every_mamba_layer_reads_one_host_copy_of_the_boundaries(patched, monkeypatch):
    calls = []
    derive = nemotron_h.row_documents
    monkeypatch.setattr(nemotron_h, "row_documents", lambda *args: calls.append(args) or derive(*args))
    row = _packed_row(_LENGTHS)
    with torch.no_grad():
        _crossing_model()(**row, use_cache=False)
    assert len(calls) == 1, "the tiny model holds two Mamba layers"


@pytest.mark.parametrize("attn_implementation", ["eager", "sdpa"])
@pytest.mark.parametrize("build", [_crossing_model, _crossing_composite], ids=["text_class", "composite"])
def test_a_packed_row_equals_its_documents_alone_through_the_whole_model(patched, attn_implementation, build):
    model = build(attn_implementation)
    assert _row_vs_alone(model, _packed_row(_LENGTHS), _LENGTHS) < _EXACT * 10


def test_without_its_markers_the_row_crosses(patched):
    row = _packed_row(_LENGTHS)
    del row["seq_idx"]
    assert _row_vs_alone(_crossing_model(), row, _LENGTHS) > _CROSSED


def test_upstreams_scan_crosses_under_the_same_markers(stock):
    """The conv keeps the row apart and upstream's scan swallows ``seq_idx``, so only the patch isolates it."""
    assert _row_vs_alone(_crossing_model(), _packed_row(_LENGTHS), _LENGTHS) > _CROSSED


def test_a_packed_row_under_reentrant_checkpointing_matches_the_plain_row(patched):
    """The recompute re-reads the memo and the conv, with gradients into every Mamba tensor."""
    row = _packed_row(_LENGTHS)
    row["labels"] = row["input_ids"].clone()
    gradients = []
    for checkpointing in (False, True):
        model = _crossing_model().train()
        if checkpointing:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
        model(**row, use_cache=False).loss.backward()
        gradients.append(
            {name: param.grad.clone() for name, param in model.named_parameters() if param.grad is not None}
        )
    assert any("conv1d" in name for name in gradients[0]) and any("dt_bias" in name for name in gradients[0])
    assert gradients[0].keys() == gradients[1].keys()
    for name, plain in gradients[0].items():
        assert _rel(gradients[1][name], plain) < _EXACT * 10, name


@pytest.mark.parametrize("padding_side", ["left", "right"])
def test_padding_leaves_a_shorter_row_as_it_runs_alone(patched, padding_side):
    """The release's tokenizer pads left, which moves the real tokens off the chunk grid."""
    model = _crossing_model()
    long_ids, short_ids = _row_ids(23), _row_ids(9)
    pad = torch.zeros(1, long_ids.shape[1] - short_ids.shape[1], dtype=short_ids.dtype)
    padded = torch.cat([pad, short_ids] if padding_side == "left" else [short_ids, pad], dim=1)
    mask = torch.cat(
        [pad, torch.ones_like(short_ids)] if padding_side == "left" else [torch.ones_like(short_ids), pad], dim=1
    )
    with torch.no_grad():
        logits = model(
            input_ids=torch.cat([long_ids, padded]),
            attention_mask=torch.cat([torch.ones_like(long_ids), mask]),
            use_cache=False,
        ).logits
        alone = model(input_ids=short_ids, use_cache=False).logits
    real = logits[1:][mask.bool()].unsqueeze(0)
    assert _rel(real, alone) < _EXACT * 10


def test_autocast_leaves_the_scan_as_it_runs_outside(patched):
    inputs = _scan_inputs(1, 24)
    plain = nemotron_h._document_chunk_scan(**inputs, **_scan_arguments())
    with torch.autocast("cpu", dtype=torch.bfloat16):
        cast = nemotron_h._document_chunk_scan(**inputs, **_scan_arguments())
    assert torch.equal(cast, plain) and cast.dtype == torch.float32


def test_upstreams_body_moves_under_the_same_autocast():
    inputs = _scan_inputs(1, 24)
    plain = UPSTREAM_MAMBA2_CHUNK_SCAN(**inputs, **_scan_arguments())
    with torch.autocast("cpu", dtype=torch.bfloat16):
        cast = UPSTREAM_MAMBA2_CHUNK_SCAN(**inputs, **_scan_arguments())
    assert _rel(cast.float(), plain) > 1e-3


def _mixer_output(limit: tuple[float, float] | None = None) -> torch.Tensor:
    torch.manual_seed(_SEED)
    model = NemotronHForCausalLM(NemotronHConfig(**TINY_NEMOTRON_H_CONFIG)).eval()
    mixer = model.model.layers[0].mixer
    with torch.no_grad():
        # Every time step under the floor upstream clamps at.
        mixer.dt_bias.fill_(-10.0)
        mixer.in_proj.weight.mul_(50.0)
    assert torch.nn.functional.softplus(mixer.dt_bias).max() < model.config.time_step_min
    if limit is not None:
        mixer.time_step_limit = limit
    with torch.no_grad():
        return mixer(torch.randn(1, 24, model.config.hidden_size, generator=torch.Generator().manual_seed(_SEED)))


def test_the_mixer_honors_the_configs_limit(patched):
    assert _rel(_mixer_output(), _mixer_output(limit=(0.0, float("inf")))) == 0.0
    floor = NemotronHConfig(**TINY_NEMOTRON_H_CONFIG).time_step_min
    assert _rel(_mixer_output(), _mixer_output(limit=(floor, float("inf")))) > _FLOOR_MOVES
    config = NemotronHConfig(**{**TINY_NEMOTRON_H_CONFIG, "time_step_limit": [0.25, 4.0]})
    assert NemotronHForCausalLM(config).model.layers[0].mixer.time_step_limit == (0.25, 4.0)


def test_upstreams_mixer_clamps_at_the_floor_no_engine_reads(stock):
    model = NemotronHForCausalLM(NemotronHConfig(**TINY_NEMOTRON_H_CONFIG))
    assert model.model.layers[0].mixer.time_step_limit == (model.config.time_step_min, float("inf"))
    assert _rel(_mixer_output(), _mixer_output(limit=(0.0, float("inf")))) > _FLOOR_MOVES


def _conv_dim(config) -> int:
    return config.mamba_num_heads * config.mamba_head_dim + 2 * config.n_groups * config.ssm_state_size


def _conv_adapted(model):
    config = model.config.get_text_config()
    adapted = get_peft_model(model.train(), LoraConfig(r=_conv_dim(config), target_modules=["conv1d"]))
    return adapted, _row_ids(24)


def test_peft_refuses_an_adapter_on_the_text_classs_conv(patched):
    with pytest.raises(ValueError, match="Module 'conv1d' is incompatible with Mamba-based models"):
        _conv_adapted(_crossing_model())


def test_an_adapter_on_the_composites_conv_is_refused(patched):
    """PEFT reads the root's model type, which the composite does not share, so the mixer refuses it."""
    adapted, ids = _conv_adapted(_crossing_composite())
    with pytest.raises(TypeError, match="conv1d out of lora_target_modules"):
        adapted(input_ids=ids, use_cache=False)


def test_upstream_lets_an_adapter_on_the_conv_do_nothing(stock):
    """Why it is refused: upstream reads the base weight, so the adapter's delta never reaches the row."""
    adapted, ids = _conv_adapted(_crossing_composite())
    with torch.no_grad():
        before = adapted(input_ids=ids, use_cache=False).logits
        for name, param in adapted.named_parameters():
            if "lora_" in name:
                param.fill_(1.0)
        after = adapted(input_ids=ids, use_cache=False).logits
    assert torch.equal(before, after)


@pytest.mark.parametrize("target", ["in_proj", "out_proj"])
def test_an_adapter_on_the_projections_reaches_the_row(patched, target):
    model = _crossing_model().train()
    adapted = get_peft_model(model, LoraConfig(r=2, target_modules=[target]))
    ids = _row_ids(24)
    with torch.no_grad():
        before = adapted(input_ids=ids, use_cache=False).logits
        for name, param in adapted.named_parameters():
            if f"{target}.lora_" in name:
                param.fill_(0.5)
        assert _rel(adapted(input_ids=ids, use_cache=False).logits, before) > _CROSSED


def test_upstream_peft_refuses_an_adapter_on_out_proj(stock):
    """Why PEFT's check is patched: it refuses every Mamba model type's out_proj, which a fused scan reads past."""
    with pytest.raises(ValueError, match="Module 'out_proj' is incompatible with Mamba-based models"):
        get_peft_model(_crossing_model().train(), LoraConfig(r=2, target_modules=["out_proj"]))


@pytest.mark.parametrize(
    ("model_type", "target", "admitted"),
    [("nemotron_h", "out_proj", True), ("nemotron_h", "conv1d", False), ("mamba2", "out_proj", False)],
    ids=["nemotron_h_out_proj", "nemotron_h_conv1d", "mamba2_out_proj"],
)
def test_the_patched_check_admits_out_proj_on_nemotron_h_only(patched, model_type, target, admitted):
    model = SimpleNamespace(config=SimpleNamespace(model_type=model_type))
    check = peft_tuners_utils._check_lora_target_modules_mamba
    if admitted:
        check(LoraConfig(target_modules=[target]), model, target)
    else:
        with pytest.raises(ValueError, match=f"Module '{target}' is incompatible"):
            check(LoraConfig(target_modules=[target]), model, target)


def test_the_in_memory_merge_takes_an_adapter_on_out_proj(stock, monkeypatch, tmp_path):
    """The merge runs where no loader applied the family patches, so it applies them before PEFT loads the adapter."""
    PartialState()
    base, adapter, merged = tmp_path / "base", tmp_path / "adapter", tmp_path / "merged"
    write_tiny_hub_checkpoint(base)
    apply_nemotron_h_patches()
    lora = LoraConfig(r=2, lora_alpha=4, target_modules=["out_proj"], task_type="CAUSAL_LM")
    peft_model = get_peft_model(auto_load_model(str(base), text_only=True, dtype=torch.float32), lora)
    with torch.no_grad():
        for name, param in peft_model.named_parameters():
            if "lora_B" in name:
                param.normal_()
    peft_model.save_pretrained(adapter)
    word_level_tokenizer(("hello", "world")).save_pretrained(adapter)
    ids = _row_ids(16)
    with torch.no_grad():
        reference = peft_model.merge_and_unload().eval()(input_ids=ids).logits
        untrained = auto_load_model(str(base), text_only=True, dtype=torch.float32).eval()(input_ids=ids).logits
    assert not torch.allclose(reference, untrained), "the adapter moves nothing, so the merge could be a no-op"
    _restore_stock_attributes(monkeypatch)

    adapter_merge.merge_peft_adapter(
        adapter_dir=str(adapter), output_dir=str(merged), dtype=torch.float32, verbose=False
    )

    with torch.no_grad():
        merged_logits = auto_load_model(str(merged), dtype=torch.float32).eval()(input_ids=ids).logits
    torch.testing.assert_close(merged_logits, reference, rtol=1e-5, atol=1e-5)


def test_a_fused_kernel_installed_later_cannot_take_the_row(stock, monkeypatch):
    """Upstream's mixer returns whatever the fused kernel gives, past the projections' adapters."""
    ids = _row_ids(24)
    sentinel = torch.full((1, 24, TINY_NEMOTRON_H_CONFIG["hidden_size"]), 7.0)
    monkeypatch.setattr(nemotron_modeling, "mamba2_split_conv1d_scan_combined", lambda *_a, **_k: sentinel)
    mixer = _crossing_model().train().model.layers[0].mixer
    hidden = torch.randn(1, 24, TINY_NEMOTRON_H_CONFIG["hidden_size"])
    assert mixer(hidden) is sentinel
    apply_nemotron_h_patches()
    assert (
        mixer(hidden) is not sentinel
        and _crossing_model().train()(input_ids=ids, use_cache=False).logits.isfinite().all()
    )


def _layer_scales(model) -> dict[str, torch.Tensor]:
    scales = {name: tensor for name, tensor in model.state_dict(keep_vars=True).items() if name.endswith("lambda1")}
    assert scales, "the tiny tower holds no layer scale, so nothing is under test"
    return scales


def _assert_no_scale_trains(model) -> None:
    for name, scale in _layer_scales(model).items():
        assert not scale.requires_grad and name not in dict(model.named_parameters()), name


def test_radio_layer_scale_trains_nothing_and_stays_in_the_checkpoint(patched):
    model = tiny_family_model(_COMPOSITE)
    _assert_no_scale_trains(model)
    value = model.config.vision_config.layerscale_value
    assert all(torch.all(scale == value) for scale in _layer_scales(model).values())


def test_upstreams_layer_scale_trains(stock):
    assert radio_modeling.RadioLayerScale(RadioConfig(hidden_size=8)).lambda1.requires_grad


def test_an_eager_load_of_a_checkpoint_storing_it_keeps_it_out_of_training(patched, tmp_path):
    """A load replaces a stored parameter with a trainable one whatever the module held, so a flag would not survive
    the toolkit's own export."""
    torch.manual_seed(_SEED)
    tiny_family_model(_COMPOSITE).save_pretrained(tmp_path)
    assert any(name.endswith("lambda1") for name in load_file(tmp_path / "model.safetensors"))
    _assert_no_scale_trains(AutoModelForImageTextToText.from_pretrained(tmp_path, dtype=torch.float32))


def test_an_eager_load_of_the_release_draws_it_at_its_value(patched, tmp_path):
    torch.manual_seed(_SEED)
    tiny_family_model(_COMPOSITE).save_pretrained(tmp_path)
    stored = load_file(tmp_path / "model.safetensors")
    save_file(
        {name: tensor for name, tensor in stored.items() if not name.endswith("lambda1")},
        tmp_path / "model.safetensors",
        metadata={"format": "pt"},
    )
    model = from_pretrained_verified(AutoModelForImageTextToText, str(tmp_path), dtype=torch.float32)
    _assert_no_scale_trains(model)
    assert all(torch.all(scale == 1.0) for scale in _layer_scales(model).values())


def test_the_lazy_draw_materializes_it_at_its_value(patched):
    with torch.device("meta"):
        model = tiny_family_model(_COMPOSITE)
    state = model.state_dict()
    absent = {key for key in state if key.endswith("lambda1")}
    init_checkpoint_absent_modules(model, set(state) - absent, "cpu", "unit", dtype=torch.bfloat16)
    _assert_no_scale_trains(model)
    assert all(not scale.is_meta and torch.all(scale.float() == 1.0) for scale in _layer_scales(model).values())


def test_a_training_step_leaves_the_layer_scale_alone(patched):
    """Through the tower, which a parameter frozen in name only would still accumulate into."""
    torch.manual_seed(_SEED)
    model = tiny_family_model(_COMPOSITE).train()
    optimizer = torch.optim.SGD([param for param in model.parameters() if param.requires_grad], lr=0.1)
    before = {name: scale.clone() for name, scale in _layer_scales(model).items()}
    height, width = 4, 4
    patches = height * width
    image_token = model.config.image_token_id
    ids = torch.cat([torch.full((1, patches // 4), image_token), torch.arange(4, 12).unsqueeze(0)], dim=1)
    pixels = torch.randn(patches, model.config.vision_config.patch_dim)
    grid = torch.tensor([[height, width]])
    loss = model(input_ids=ids, pixel_values=pixels, image_grid_hw=grid, labels=ids, use_cache=False).loss
    loss.backward()
    assert any(param.grad is not None and "vision_model" in name for name, param in model.named_parameters())
    optimizer.step()
    for name, scale in _layer_scales(model).items():
        assert torch.equal(scale, before[name]), name


@pytest.mark.parametrize(
    "owner_name",
    [
        (nemotron_modeling, "mamba2_chunk_scan"),
        (nemotron_modeling, "create_recurrent_attention_mask"),
        (_MIXER, "__init__"),
        (_MIXER, "forward"),
        (_NORM_GATED, "forward"),
        (_MLP, "forward"),
        (_ATTN, "forward"),
        (_SCALE, "__init__"),
        (peft_tuners_utils, "_check_lora_target_modules_mamba"),
    ],
    ids=[
        "chunk_scan",
        "recurrent_attention_mask",
        "mixer_init",
        "mixer_forward",
        "norm_gated_forward",
        "mlp_forward",
        "attn_forward",
        "layer_scale_init",
        "peft_mamba_check",
    ],
)
def test_a_moved_upstream_signature_refuses_every_patch(stock, monkeypatch, owner_name):
    owner, name = owner_name

    def moved(moved_argument):
        return moved_argument

    monkeypatch.setattr(owner, name, moved)
    with pytest.raises(RuntimeError, match="re-derive"):
        apply_nemotron_h_patches()
    fused = (nemotron_modeling, "mamba2_split_conv1d_scan_combined")
    assert getattr(*fused) is _STOCK_ATTRIBUTES[fused], "a refused patch must leave nothing half-applied"


def test_a_peft_release_without_the_mamba_target_check_refuses_every_patch(stock, monkeypatch):
    """Every Nemotron-H load applies the patches, with or without adapters, so the absence names the PEFT symbol."""
    monkeypatch.setattr(nemotron_h, "peft_tuners_utils", ModuleType(peft_tuners_utils.__name__))
    with pytest.raises(RuntimeError, match="defines no _check_lora_target_modules_mamba.*re-derive"):
        apply_nemotron_h_patches()
    fused = (nemotron_modeling, "mamba2_split_conv1d_scan_combined")
    assert getattr(*fused) is _STOCK_ATTRIBUTES[fused], "a refused patch must leave nothing half-applied"


def test_the_patches_apply_once(stock):
    apply_nemotron_h_patches()
    patched = (
        _MIXER.forward,
        _MIXER.__init__,
        _NORM_GATED.forward,
        _MLP.forward,
        _ATTN.forward,
        nemotron_modeling.create_recurrent_attention_mask,
        _SCALE.__init__,
        peft_tuners_utils._check_lora_target_modules_mamba,
    )
    apply_nemotron_h_patches()
    assert (
        _MIXER.forward,
        _MIXER.__init__,
        _NORM_GATED.forward,
        _MLP.forward,
        _ATTN.forward,
        nemotron_modeling.create_recurrent_attention_mask,
        _SCALE.__init__,
        peft_tuners_utils._check_lora_target_modules_mamba,
    ) == patched


def test_fused_kernel_gates_and_warmup_registration(patched, monkeypatch):
    assert nemotron_h._warm_nemotron_h_kernels in kernel_warmups._warmups
    inputs = _scan_inputs(1, 16)
    args = _scan_arguments()
    assert not is_mamba2_ssd_supported(inputs["hidden_states"], inputs["dt"], args["A"], inputs["B"], inputs["C"], 8)
    x = torch.randn(2, 16, requires_grad=True)
    w = torch.ones(16)
    assert not is_grouped_gated_rmsnorm_supported(x, x, w, 8)
    assert is_relu2_activation(nemotron_modeling.ACT2FN["relu2"])
    assert not is_relu2_activation(nemotron_modeling.ACT2FN["silu"])
    assert not is_relu2_activation(torch.nn.functional.relu)
    out = fused_relu2(x)
    expected = torch.nn.functional.relu(x).pow(2)
    assert torch.equal(out, expected)
    (grad_fused,) = torch.autograd.grad(out.sum(), x, retain_graph=True)
    (grad_expected,) = torch.autograd.grad(expected.sum(), x)
    assert torch.equal(grad_fused, grad_expected)
    monkeypatch.setenv("HALO_FUSED_RELU2", "0")
    assert torch.equal(fused_relu2(x), expected)


@pytest.mark.parametrize(
    "config",
    [NemotronHConfig(**TINY_NEMOTRON_H_CONFIG), tiny_family_model(_COMPOSITE).config],
    ids=["text_config", "composite_config"],
)
def test_the_family_branch_applies_them(stock, config):
    apply_family_patches(config, "sdpa")
    assert nemotron_modeling.mamba2_chunk_scan is nemotron_h._document_chunk_scan


def test_another_family_leaves_them_alone(stock):
    apply_family_patches(JambaConfig(), "sdpa")
    assert nemotron_modeling.mamba2_chunk_scan is UPSTREAM_MAMBA2_CHUNK_SCAN


def test_the_packing_collator_marks_the_row_and_the_model_keeps_it_apart(patched):
    model = _crossing_model()
    collator = select_data_collator(
        padding_tokenizer(), train_on_completions_only=False, packing=True, model_config=model.config
    )
    ids = _row_ids(sum(_LENGTHS))[0].tolist()
    batch = collator.torch_call([{"input_ids": ids, "attention_mask": [1] * len(ids), "seq_lengths": list(_LENGTHS)}])
    assert batch["seq_idx"].tolist() == _seq_idx(_LENGTHS).tolist()
    row = {key: batch[key] for key in ("input_ids", "position_ids", "seq_idx")}
    assert _row_vs_alone(model, row, _LENGTHS) < _EXACT * 10


def test_a_padding_free_row_takes_the_markers_on_flash(patched):
    config = NemotronHConfig(**TINY_NEMOTRON_H_CONFIG)
    config._attn_implementation = "flash_attention_2"
    collator = select_data_collator(
        padding_tokenizer(), train_on_completions_only=False, padding_free=True, model_config=config
    )
    documents = [[5, 6, 7], [8, 9], [10, 11, 12, 13]]
    batch = collator([{"input_ids": document} for document in documents])
    assert batch["seq_idx"].tolist() == [[0, 0, 0, 1, 1, 2, 2, 2, 2]]
    assert batch["cu_seq_lens_q"].tolist() == [0, 3, 5, 9]


def test_multi_document_rows_pass_the_gates_with_tree_packing_still_refused():
    """The predicate reads any marker now, so what a marker does not open must stay shut: other Mamba families, tree
    packing."""
    config = NemotronHConfig(**TINY_NEMOTRON_H_CONFIG)
    for mode in ("packing", "padding_free"):
        reject_multi_document_rows(
            config,
            mode,
            attn_impl="flash_attention_2",
            allow_cross_document_linear_attention=False,
            keeps_packed_rows=mode == "packing",
            varlen_rows=True,
        )
    reject_pipeline_packed_rows(config)
    with pytest.raises(ValueError, match="tree packing is not available"):
        resolve_tree_plan_options(config)

    jamba = JambaConfig()
    assert segment_markers_for(jamba).seq_idx is False
    with pytest.raises(ValueError, match="linear-attention layers"):
        reject_pipeline_packed_rows(jamba)


@pytest.fixture
def stock_head_accessors(monkeypatch):
    """Upstream's, which read ``lm_head`` off the composite."""
    monkeypatch.delattr(NemotronH_Omni_Reasoning_V3, "get_output_embeddings")
    monkeypatch.delattr(NemotronH_Omni_Reasoning_V3, "set_output_embeddings")


def _tiny_composite():
    torch.manual_seed(_SEED)
    return tiny_family_model(_COMPOSITE)


def test_the_composite_answers_with_its_towers_head_under_no_family_patch(stock):
    model = _tiny_composite()
    assert model.get_output_embeddings() is model.language_model.lm_head


def test_upstreams_accessor_reports_no_head(stock_head_accessors):
    assert _tiny_composite().get_output_embeddings() is None


def test_a_resize_grows_the_composites_head_with_its_embedding():
    model = _tiny_composite()
    vocab = model.config.text_config.vocab_size
    head_rows = model.get_output_embeddings().weight.detach().clone()
    model.resize_token_embeddings(vocab + 8)
    assert model.config.text_config.vocab_size == vocab + 8
    assert model.get_input_embeddings().weight.shape[0] == vocab + 8
    assert torch.equal(model.get_output_embeddings().weight[:vocab], head_rows), "the kept rows moved"
    logits = model(input_ids=torch.arange(vocab, vocab + 8).unsqueeze(0), use_cache=False).logits
    assert logits.shape[-1] == vocab + 8


def test_upstreams_accessors_leave_the_head_behind_a_resize(stock_head_accessors):
    model = _tiny_composite()
    vocab = model.config.text_config.vocab_size
    model.resize_token_embeddings(vocab + 8)
    assert model.get_input_embeddings().weight.shape[0] == vocab + 8
    assert model.language_model.lm_head.out_features == vocab


def test_an_all_linear_adapter_leaves_the_composites_head_unadapted():
    """PEFT asks the accessor which linear is the head, and the chunked path refuses an adapted one."""
    peft = get_peft_model(_tiny_composite(), LoraConfig(r=2, target_modules="all-linear"))
    assert not hasattr(peft.base_model.model.language_model.lm_head, "base_layer")
    assert any("lora_A" in name for name, _ in peft.named_parameters())


def test_upstreams_accessor_would_adapt_the_head(stock_head_accessors):
    peft = get_peft_model(_tiny_composite(), LoraConfig(r=2, target_modules="all-linear"))
    assert hasattr(peft.base_model.model.language_model.lm_head, "base_layer")


def test_the_accessors_tie_nothing_and_change_no_saved_key(tmp_path, monkeypatch):
    model = _tiny_composite()
    model.tie_weights()
    assert model.get_output_embeddings().weight is not model.get_input_embeddings().weight
    model.save_pretrained(tmp_path / "patched")
    monkeypatch.delattr(NemotronH_Omni_Reasoning_V3, "get_output_embeddings")
    monkeypatch.delattr(NemotronH_Omni_Reasoning_V3, "set_output_embeddings")
    model.save_pretrained(tmp_path / "stock")
    patched = load_file(tmp_path / "patched" / "model.safetensors")
    stock_keys = load_file(tmp_path / "stock" / "model.safetensors")
    assert patched.keys() == stock_keys.keys()
    assert "language_model.lm_head.weight" in patched


def test_mamba_mixer_forwards_legacy_cache_params_without_shadowing(patched):
    """Passing deprecated ``cache_params=`` must not be shadowed by ``cache=None`` when falling back to upstream."""

    class _SpyCache:
        def __init__(self):
            self.updated_conv = False
            self.updated_ssm = False

        def get_conv_state(self, layer_idx, state_idx=0):
            return None

        def get_recurrent_state(self, layer_idx, state_idx=0):
            return None

        def is_recording_past(self, layer_idx):
            return True

        def update_conv_state(self, states, layer_idx, conv_kernel_size=4):
            self.updated_conv = True
            return states

        def update_recurrent_state(self, states, layer_idx):
            self.updated_ssm = True

    config = NemotronHConfig(**TINY_NEMOTRON_H_CONFIG)
    mixer = _MIXER(config, layer_idx=0)
    hidden = torch.randn(1, 2, config.hidden_size)
    cache = _SpyCache()
    with torch.no_grad():
        out_new = mixer(hidden, cache=cache)
    cache_legacy = _SpyCache()
    with torch.no_grad():
        out_legacy = mixer(hidden, cache_params=cache_legacy)
    assert cache.updated_conv and cache.updated_ssm
    assert cache_legacy.updated_conv and cache_legacy.updated_ssm
    assert torch.equal(out_new, out_legacy)


def test_causal_conv1d_cpu_and_env_gates(monkeypatch):
    x = torch.randn(1, 8, 16)
    w = torch.randn(16, 4)
    b = torch.randn(16)
    assert uses_fused_causal_conv1d_kernel()
    assert not is_causal_conv1d_supported(x, w, b)
    monkeypatch.setenv("HALO_FUSED_CAUSAL_CONV1D", "0")
    assert not uses_fused_causal_conv1d_kernel()
    assert not is_causal_conv1d_supported(x, w, b)


def test_recurrent_attention_mask_memo_avoids_repeat_upstream_calls_and_tracks_version(stock, monkeypatch):
    calls = 0
    stock_fn = _STOCK_ATTRIBUTES[(nemotron_modeling, "create_recurrent_attention_mask")]

    def spy(config, inputs_embeds, attention_mask, cache=None, past_key_values=None, **kwargs):
        nonlocal calls
        calls += 1
        if cache is None and past_key_values is not None:
            return stock_fn(config, inputs_embeds, attention_mask, past_key_values=past_key_values, **kwargs)
        return stock_fn(config, inputs_embeds, attention_mask, cache=cache, **kwargs)

    monkeypatch.setattr(nemotron_modeling, "create_recurrent_attention_mask", spy)
    apply_nemotron_h_patches()
    config = NemotronHConfig(**TINY_NEMOTRON_H_CONFIG)
    embeds = torch.zeros(2, 8)
    mask = torch.ones(2, 8, dtype=torch.long)

    # Pre-marked all-ones mask bypasses upstream completely (0 syncs).
    mark_all_ones_mask(mask)
    assert is_memoized_all_ones_mask(mask)
    assert nemotron_modeling.create_recurrent_attention_mask(config, embeds, mask) is None
    assert calls == 0

    # In-place mutation bumps _version and invalidates the memo so padded tokens are never dropped.
    mask[0, 0] = 0
    assert not is_memoized_all_ones_mask(mask)
    out = nemotron_modeling.create_recurrent_attention_mask(config, embeds, mask)
    assert out is not None and torch.equal(out, mask)
    assert calls == 1

    # Unmarked all-ones mask syncs once via upstream, then memoizes subsequent calls.
    fresh_mask = torch.ones(2, 8, dtype=torch.long)
    assert nemotron_modeling.create_recurrent_attention_mask(config, embeds, fresh_mask) is None
    assert calls == 2
    assert nemotron_modeling.create_recurrent_attention_mask(config, embeds, fresh_mask) is None
    assert calls == 2

    # ensure_flash_mask_memo also populates the all-ones memo on bool masks.
    bool_mask = torch.ones(2, 8, dtype=torch.bool)
    ensure_flash_mask_memo(bool_mask, torch.tensor(True))
    assert is_memoized_all_ones_mask(bool_mask)
    assert nemotron_modeling.create_recurrent_attention_mask(config, embeds, bool_mask) is None
    assert calls == 2


def test_direct_flash_resolution_gates_dense_and_varlen_and_falls_back_on_masked(patched, monkeypatch):
    config = NemotronHConfig(**TINY_NEMOTRON_H_CONFIG)
    config._attn_implementation = "flash_attention_3"
    attn = _ATTN(config, layer_idx=0)
    dense_fn = object()
    varlen_fn = object()
    monkeypatch.setattr(nemotron_h, "_direct_flash_backend", lambda impl: (dense_fn, varlen_fn, True, True, True))
    monkeypatch.setattr(
        nemotron_modeling.ALL_ATTENTION_FUNCTIONS,
        "get_interface",
        lambda impl, default=None: nemotron_h.flash_attention_forward if impl == "flash_attention_3" else default,
    )

    class _FakeCudaHidden:
        is_cuda = True
        dtype = torch.bfloat16

    class _FakeCudaInt32(torch.Tensor):
        @staticmethod
        def __new__(cls, data):
            return torch.Tensor._make_subclass(cls, data)

        @property
        def is_cuda(self):
            return True

    hidden = _FakeCudaHidden()
    # Unmasked unpacked row -> direct BSHD flash_attn_func.
    resolved = nemotron_h._resolve_direct_flash(attn, "flash_attention_3", None, 2, 16, hidden, {"use_cache": False})
    assert resolved is not None and resolved[0] is dense_fn and resolved[1]["causal"] is True and resolved[2] is False

    # Single-document B=1 varlen [0, S] -> upgrades to dense BSHD flash_attn_func.
    single_varlen = {
        "cu_seq_lens_q": _FakeCudaInt32(torch.tensor([0, 16], dtype=torch.int32)),
        "cu_seq_lens_k": _FakeCudaInt32(torch.tensor([0, 16], dtype=torch.int32)),
        "max_length_q": 16,
        "max_length_k": 16,
        "seq_idx": torch.zeros(1, 16, dtype=torch.int32),
    }
    res_single = nemotron_h._resolve_direct_flash(attn, "flash_attention_3", None, 1, 16, hidden, single_varlen)
    assert res_single is not None and res_single[0] is dense_fn and res_single[2] is False

    # Multi-document packed varlen -> direct BSHD flash_attn_varlen_func.
    multi_varlen = {
        **single_varlen,
        "cu_seq_lens_q": _FakeCudaInt32(torch.tensor([0, 8, 16], dtype=torch.int32)),
        "cu_seq_lens_k": _FakeCudaInt32(torch.tensor([0, 8, 16], dtype=torch.int32)),
        "max_length_q": 8,
        "max_length_k": 8,
    }
    res_multi = nemotron_h._resolve_direct_flash(attn, "flash_attention_3", None, 1, 16, hidden, multi_varlen)
    assert (
        res_multi is not None
        and res_multi[0] is varlen_fn
        and res_multi[2] is True
        and res_multi[1]["max_seqlen_q"] == 8
        and res_multi[1]["max_seqlen_k"] == 8
    )

    # seq_idx without varlen markers -> falls back.
    assert (
        nemotron_h._resolve_direct_flash(
            attn, "flash_attention_3", None, 1, 16, hidden, {"seq_idx": torch.zeros(1, 16, dtype=torch.int32)}
        )
        is None
    )
    # Non-None attention_mask, output_attentions=True, or unknown kwarg -> falls back.
    assert nemotron_h._resolve_direct_flash(attn, "flash_attention_3", torch.ones(2, 16), 2, 16, hidden, {}) is None
    assert (
        nemotron_h._resolve_direct_flash(attn, "flash_attention_3", None, 2, 16, hidden, {"output_attentions": True})
        is None
    )
    assert nemotron_h._resolve_direct_flash(attn, "flash_attention_3", None, 2, 16, hidden, {"custom_arg": 1}) is None


def test_rng_free_ckpt_wraps_clean_blocks_and_skips_hooks_or_dropout(patched):
    model = NemotronHForCausalLM(NemotronHConfig(**TINY_NEMOTRON_H_CONFIG)).train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    clean_block = model.model.layers[0]
    clean_block._gradient_checkpointing_func._ep_scoped = True
    nemotron_h._install_rng_free_ckpt(clean_block)
    assert getattr(clean_block._gradient_checkpointing_func, nemotron_h._NO_RNG_CKPT_ATTR, False)
    assert getattr(clean_block._gradient_checkpointing_func, "_ep_scoped", False)

    hooked_block = model.model.layers[1]
    handle = hooked_block.register_forward_hook(lambda mod, inp, out: out)
    try:
        nemotron_h._install_rng_free_ckpt(hooked_block)
        assert not getattr(hooked_block._gradient_checkpointing_func, nemotron_h._NO_RNG_CKPT_ATTR, False)
    finally:
        handle.remove()

    dropout_block = model.model.layers[2]
    dropout_block.extra_drop = torch.nn.Dropout(p=0.1)
    nemotron_h._install_rng_free_ckpt(dropout_block)
    assert not getattr(dropout_block._gradient_checkpointing_func, nemotron_h._NO_RNG_CKPT_ATTR, False)


def test_block_chaining_pair_roundtrip_matches_unfused_under_reentrant_gc(patched):
    """Chained ``(residual, mixer_out)`` positional handoff across reentrant GC blocks matches unfused fwd+bwd."""
    cfg = NemotronHConfig(**TINY_NEMOTRON_H_CONFIG)
    torch.manual_seed(_SEED)
    ref = NemotronHForCausalLM(cfg).train()
    ref.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    chained = NemotronHForCausalLM(cfg).train()
    chained.load_state_dict(ref.state_dict())
    chained.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})

    ids = _row_ids(16)
    out_ref = ref.model(input_ids=ids, use_cache=False).last_hidden_state
    out_ref.sum().backward()

    h = chained.model.embeddings(ids)
    pos = torch.arange(h.shape[1]).unsqueeze(0)
    prev = None
    for idx, blk in enumerate(chained.model.layers):
        ret_pair = idx < len(chained.model.layers) - 1
        if prev is not None:
            res = blk(h, None, None, pos, False, prev, _return_residual_pair=ret_pair)
        else:
            res = blk(
                h, attention_mask=None, position_ids=pos, cache=None, use_cache=False, _return_residual_pair=True
            )
        if ret_pair:
            h, prev = res
        else:
            h, prev = res, None
    out_chained = chained.model.norm_f(h)
    out_chained.sum().backward()

    assert _rel(out_chained, out_ref) < _EXACT
    for (name, p_ref), (_, p_ch) in zip(ref.named_parameters(), chained.named_parameters(), strict=True):
        if p_ref.grad is None:
            assert p_ch.grad is None, name
        else:
            assert p_ch.grad is not None, name
            assert _rel(p_ch.grad, p_ref.grad) < _EXACT * 10, name


def test_recompute_skip_terminal_linear_and_add_match_exact_grads_and_guard_unsafe_paths(patched, monkeypatch):
    """Scoped reentrant GC skips terminal ``down_proj`` and residual add in Pass-2 recompute with exact grads, while
    refusing non-reentrant GC, unscoped calls, anomaly detection, hooks, subclassed linears, and routed experts."""
    cfg = NemotronHConfig(
        **{
            **TINY_NEMOTRON_H_CONFIG,
            "num_hidden_layers": 3,
            "layers_block_type": ["mamba", "mlp", "moe"],
        }
    )
    torch.manual_seed(_SEED)
    ref = NemotronHForCausalLM(cfg).train()
    gc_model = NemotronHForCausalLM(cfg).train()
    gc_model.load_state_dict(ref.state_dict())
    enable_scoped_gradient_checkpointing(gc_model, gradient_checkpointing_kwargs={"use_reentrant": True})

    skipped_linear_ids: list[int] = []
    skipped_adds = 0
    orig_skip_lin = recompute_terminal.SkipFwdLinear.apply
    orig_skip_add = recompute_terminal.SkipFwdAdd.apply

    def spy_lin(x, w):
        skipped_linear_ids.append(id(w))
        return orig_skip_lin(x, w)

    def spy_add(a, b):
        nonlocal skipped_adds
        skipped_adds += 1
        return orig_skip_add(a, b)

    monkeypatch.setattr(recompute_terminal.SkipFwdLinear, "apply", staticmethod(spy_lin))
    monkeypatch.setattr(recompute_terminal.SkipFwdAdd, "apply", staticmethod(spy_add))

    ids = _row_ids(12)
    out_ref = ref.model(input_ids=ids, use_cache=False).last_hidden_state
    out_ref.sum().backward()

    out_gc = gc_model.model(input_ids=ids, use_cache=False).last_hidden_state
    assert skipped_linear_ids == [] and skipped_adds == 0, "Pass 1 must never skip forward ops"
    out_gc.sum().backward()

    mlp_block = gc_model.model.layers[1]
    moe_block = gc_model.model.layers[2]
    expected_w_ids = {id(mlp_block.mixer.down_proj.weight), id(moe_block.mixer.shared_experts.down_proj.weight)}
    assert set(skipped_linear_ids) == expected_w_ids, "only dense MLP and MoE shared_experts down_proj should skip"
    assert skipped_adds == len(gc_model.model.layers)
    assert torch.allclose(out_gc, out_ref, atol=1e-6, rtol=1e-5)
    for (name, p_ref), (_, p_gc) in zip(ref.named_parameters(), gc_model.named_parameters(), strict=True):
        if p_ref.grad is None:
            assert p_gc.grad is None, name
        else:
            assert p_gc.grad is not None, name
            assert _rel(p_gc.grad, p_ref.grad) < _EXACT * 10, name

    # Non-reentrant GC must refuse skipping.
    nr_model = NemotronHForCausalLM(cfg).train()
    nr_model.load_state_dict(ref.state_dict())
    enable_scoped_gradient_checkpointing(nr_model, gradient_checkpointing_kwargs={"use_reentrant": False})
    skipped_linear_ids.clear()
    skipped_adds = 0
    nr_model.model(input_ids=ids, use_cache=False).last_hidden_state.sum().backward()
    assert skipped_linear_ids == [] and skipped_adds == 0

    # Anomaly detection and user forward hooks must refuse skipping.
    skipped_linear_ids.clear()
    skipped_adds = 0
    with torch.autograd.detect_anomaly():
        gc_model.model(input_ids=ids, use_cache=False).last_hidden_state.sum().backward()
    assert skipped_linear_ids == [] and skipped_adds == 0

    handle = mlp_block.mixer.down_proj.register_forward_hook(lambda mod, inp, out: out)
    try:
        skipped_linear_ids.clear()
        gc_model.model(input_ids=ids, use_cache=False).last_hidden_state.sum().backward()
        assert id(mlp_block.mixer.down_proj.weight) not in skipped_linear_ids
    finally:
        handle.remove()

    # Unscoped block calls (no active RecomputeScope) and subclassed nn.Linear must refuse skipping.
    skipped_linear_ids.clear()
    skipped_adds = 0
    x_standalone = torch.randn(1, 12, cfg.hidden_size, requires_grad=True)
    ref.model.layers[1](x_standalone).sum().backward()
    assert skipped_linear_ids == [] and skipped_adds == 0

    class _SubLinear(torch.nn.Linear):
        pass

    orig_down = mlp_block.mixer.down_proj
    sub_down = _SubLinear(orig_down.in_features, orig_down.out_features, bias=False)
    sub_down.weight.data.copy_(orig_down.weight.data)
    mlp_block.mixer.down_proj = sub_down
    try:
        skipped_linear_ids.clear()
        gc_model.model(input_ids=ids, use_cache=False).last_hidden_state.sum().backward()
        assert id(sub_down.weight) not in skipped_linear_ids
    finally:
        mlp_block.mixer.down_proj = orig_down


def test_fused_nope_qkv_linear_uses_contiguous_weight_alias_in_grad_mode(patched):
    """``_FusedNoPEQKVLinear`` uses the zero-copy contiguous QKV alias in forward and produces exact gradients."""
    torch.manual_seed(_SEED)
    hidden = 16
    dq, dk, dv = 16, 8, 8
    backing = torch.randn(dq + dk + dv, hidden)
    w_q = backing[:dq].clone().detach().requires_grad_(True)
    w_k = backing[dq : dq + dk].clone().detach().requires_grad_(True)
    w_v = backing[dq + dk :].clone().detach().requires_grad_(True)
    # Build contiguous back-to-back views sharing one storage (as FSDP2 unsharded params do).
    shared_buf = backing.clone().requires_grad_(True)
    w_q_v = shared_buf[:dq]
    w_k_v = shared_buf[dq : dq + dk]
    w_v_v = shared_buf[dq + dk :]
    with torch.no_grad():
        assert nemotron_h._try_alias_cat3_dim0_no_grad(w_q_v, w_k_v, w_v_v) is not None

    x_ref = torch.randn(2, 6, hidden, requires_grad=True)
    x_fused = x_ref.detach().clone().requires_grad_(True)
    q_r = torch.nn.functional.linear(x_ref, w_q)
    k_r = torch.nn.functional.linear(x_ref, w_k)
    v_r = torch.nn.functional.linear(x_ref, w_v)
    q_f, k_f, v_f = nemotron_h._FusedNoPEQKVLinear.apply(x_fused, w_q_v, w_k_v, w_v_v)
    assert q_f.untyped_storage().data_ptr() == k_f.untyped_storage().data_ptr() == v_f.untyped_storage().data_ptr()
    assert torch.allclose(q_f, q_r, atol=1e-6)
    assert torch.allclose(k_f, k_r, atol=1e-6)
    assert torch.allclose(v_f, v_r, atol=1e-6)

    gq, gk, gv = torch.randn_like(q_r), torch.randn_like(k_r), torch.randn_like(v_r)
    (q_r * gq).sum().add((k_r * gk).sum()).add((v_r * gv).sum()).backward()
    (q_f * gq).sum().add((k_f * gk).sum()).add((v_f * gv).sum()).backward()
    assert torch.allclose(x_fused.grad, x_ref.grad, atol=1e-5)
    assert torch.allclose(shared_buf.grad[:dq], w_q.grad, atol=1e-5)
    assert torch.allclose(shared_buf.grad[dq : dq + dk], w_k.grad, atol=1e-5)
    assert torch.allclose(shared_buf.grad[dq + dk :], w_v.grad, atol=1e-5)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
