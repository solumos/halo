"""How the EP/PP lazy loaders build their meta-device shell. It carries the run's dtype, and the fallback builds from
config alone: ``from_pretrained`` under a meta context still streams the checkpoint into host RAM."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from transformers import (
    AutoModelForCausalLM,
    GptOssConfig,
    GptOssForCausalLM,
    LlamaConfig,
    LlamaForCausalLM,
    PreTrainedModel,
)

from halo.model_loading.lazy_safetensors import meta_shell
from halo.model_loading.lazy_safetensors.meta_shell import (
    MetaShellBuildError,
    _instantiate_from_config_on_meta,
    instantiate_on_meta,
)
from halo.model_loading.parallel.lazy_plan import lazy_load_prologue
from tests.common.models import TINY_GPTOSS_CONFIG

NO_SUCH_CHECKPOINT = "/nonexistent/checkpoint-the-fallback-must-never-read"
PINNED_COMMIT = "0123456789abcdef0123456789abcdef01234567"


@pytest.fixture
def config() -> GptOssConfig:
    """A checkpoint config declaring bf16, which the shell must not inherit blindly."""
    return GptOssConfig(**TINY_GPTOSS_CONFIG, dtype=torch.bfloat16)


@pytest.fixture
def checkpoint(tmp_path, config) -> str:
    torch.manual_seed(0)
    GptOssForCausalLM(config).to(torch.bfloat16).save_pretrained(tmp_path, safe_serialization=True)
    return str(tmp_path)


@pytest.mark.parametrize("run_dtype", [torch.bfloat16, torch.float32])
def test_shell_carries_the_runs_dtype(checkpoint, config, run_dtype):
    model = instantiate_on_meta(checkpoint, GptOssForCausalLM, config, dtype=run_dtype, trust_remote_code=False)
    params = dict(model.named_parameters())
    assert all(param.is_meta for param in params.values())
    assert params["model.embed_tokens.weight"].dtype == run_dtype


@pytest.mark.parametrize("model_class", [GptOssForCausalLM, AutoModelForCausalLM])
def test_config_fallback_builds_the_shell_without_touching_the_checkpoint(monkeypatch, config, model_class):
    """``model_name_or_path`` does not exist, so a fallback that read weights could not return at all."""

    def reject(*args, **kwargs):
        raise AttributeError("simulated device_map='meta' placement failure")

    monkeypatch.setattr(model_class, "from_pretrained", reject)
    model = instantiate_on_meta(NO_SUCH_CHECKPOINT, model_class, config, dtype=torch.float32, trust_remote_code=False)

    params = dict(model.named_parameters())
    assert all(param.is_meta for param in params.values())
    assert params["model.embed_tokens.weight"].dtype == torch.float32


def test_both_meta_paths_failing_raises_instead_of_loading_into_host_ram(monkeypatch, config):
    def reject(*args, **kwargs):
        raise AttributeError("simulated device_map='meta' placement failure")

    def reject_from_config(*args, **kwargs):
        raise TypeError("simulated config-only build failure")

    monkeypatch.setattr(GptOssForCausalLM, "from_pretrained", reject)
    monkeypatch.setattr(GptOssForCausalLM, "_from_config", reject_from_config)

    with pytest.raises(MetaShellBuildError, match="simulated config-only build failure"):
        instantiate_on_meta(
            NO_SUCH_CHECKPOINT, GptOssForCausalLM, config, dtype=torch.float32, trust_remote_code=False
        )


class _CtorArgRotary(torch.nn.Module):
    """Mimics Qwen VL's vision rotary: nothing can recompute a buffer derived from ctor args it never stores."""

    def __init__(self, dim: int):
        super().__init__()
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)


class _CtorBufferModel(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embed = torch.nn.Linear(4, 4, bias=False)
        self.rotary = _CtorArgRotary(8)

    @classmethod
    def _from_config(cls, config, **kwargs):
        return cls(config)


def test_config_only_shell_keeps_ctor_computed_buffers_real(config):
    """A wholesale meta build strands ``inv_freq``, and the trainer's meta-buffer gate rejects every shipped
    Qwen3.5/VL EP config."""
    shell = _instantiate_from_config_on_meta(_CtorBufferModel, config, torch.float32, False)

    assert shell.embed.weight.is_meta, "parameters must stay on meta (that is the zero-byte point)"
    assert not shell.rotary.inv_freq.is_meta, "ctor-computed buffer stranded on meta"
    expected = 1.0 / (10000.0 ** (torch.arange(0, 8, 2, dtype=torch.float) / 8))
    assert torch.allclose(shell.rotary.inv_freq, expected), "buffer materialized with wrong values"


class _MetaFromPretrained(_CtorBufferModel):
    """Mimics ``from_pretrained(device_map="meta")``: buffers on meta too."""

    @classmethod
    def from_pretrained(cls, path, **kwargs):
        with torch.device("meta"):
            return cls(kwargs.get("config"))


class _MetaWithPersistentBuffer(_MetaFromPretrained):
    """The checkpoint carries a persistent buffer, so the graft must leave it alone."""

    def __init__(self, config):
        super().__init__(config)
        self.register_buffer("expert_bias", torch.zeros(4))


def test_primary_branch_repairs_buffers_the_meta_dispatch_stranded(config):
    """Every ordinary EP lazy load takes this branch, which moves buffers to meta too."""
    shell = instantiate_on_meta(
        NO_SUCH_CHECKPOINT, _MetaFromPretrained, config, dtype=torch.float32, trust_remote_code=False
    )

    assert shell.embed.weight.is_meta, "parameters must stay on meta"
    assert not shell.rotary.inv_freq.is_meta, "primary-branch shell kept the stranded meta buffer"
    expected = 1.0 / (10000.0 ** (torch.arange(0, 8, 2, dtype=torch.float) / 8))
    assert torch.allclose(shell.rotary.inv_freq, expected), "grafted buffer has wrong values"


def test_the_graft_leaves_persistent_meta_buffers_for_the_loader(config):
    """Grafting would overwrite the loaded value with ``__init__``'s default (Bailing ``expert_bias``, Zaya
    ``balancing_biases``)."""
    shell = instantiate_on_meta(
        NO_SUCH_CHECKPOINT, _MetaWithPersistentBuffer, config, dtype=torch.float32, trust_remote_code=False
    )

    assert shell.expert_bias.is_meta, "a checkpoint-carried buffer must stay meta for the loader"
    assert not shell.rotary.inv_freq.is_meta, "the non-persistent graft must still run alongside"


class _FlashRefusingModel(_CtorBufferModel):
    """As a remote-code family declaring no v5 flash flag does."""

    @staticmethod
    def _refuse_flash(kwargs):
        if str(kwargs.get("attn_implementation", "")).startswith("flash_attention"):
            raise ValueError("_FlashRefusingModel does not support Flash Attention 2 yet")

    @classmethod
    def from_pretrained(cls, path, **kwargs):
        cls._refuse_flash(kwargs)
        with torch.device("meta"):
            return cls(kwargs.get("config"))

    @classmethod
    def _from_config(cls, config, **kwargs):
        cls._refuse_flash(kwargs)
        return cls(config)


def test_a_refused_attention_backend_fails_the_lazy_build():
    """Swapping for SDPA here would run a kernel the eager and CP loaders refuse to pick for the same config."""
    with pytest.raises(RuntimeError, match="does not support Flash Attention"):
        instantiate_on_meta(
            NO_SUCH_CHECKPOINT,
            _FlashRefusingModel,
            LlamaConfig(),
            dtype=torch.float32,
            trust_remote_code=False,
            attn_implementation="flash_attention_4",
        )


class _NoFlashLlama(LlamaForCausalLM):
    """As a remote-code family declaring only the v4-era ``_supports_flash_attn_2`` does."""

    _supports_flash_attn = False


@pytest.mark.parametrize("config_only", [False, True])
def test_an_architecture_refusal_names_the_attention_label_not_lazy_loading(tmp_path, config_only):
    """``ep_lazy_loading=False`` hits the same refusal, so the remedy must be the label."""
    config = LlamaConfig(
        hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2, vocab_size=64
    )
    LlamaForCausalLM(config).save_pretrained(tmp_path, safe_serialization=True)
    with pytest.raises(ValueError, match="refuses attn_implementation='flash_attention_4'") as raised:
        instantiate_on_meta(
            str(tmp_path),
            _NoFlashLlama,
            config,
            dtype=torch.bfloat16,
            trust_remote_code=False,
            config_only=config_only,
            attn_implementation="flash_attention_4",
        )
    assert "ep_lazy_loading" not in str(raised.value)


class _MissingKernelLlama(LlamaForCausalLM):
    """An environment error, as a flash build absent from the image gives."""

    def _check_and_adjust_attn_implementation(self, *args, **kwargs):
        raise ImportError("simulated: the flash kernel is not installed")


def test_a_missing_kernel_is_not_reported_as_an_architecture_refusal(tmp_path):
    """Only the class flags' ValueError is a verdict on the architecture."""
    config = LlamaConfig(
        hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2, vocab_size=64
    )
    with pytest.raises(RuntimeError, match="ImportError: simulated: the flash kernel is not installed"):
        instantiate_on_meta(
            str(tmp_path),
            _MissingKernelLlama,
            config,
            dtype=torch.bfloat16,
            trust_remote_code=False,
            config_only=True,
            attn_implementation="flash_attention_2",
        )


class _UnbuildableLlama(LlamaForCausalLM):
    """As a class reading a parameter value in ``__init__`` does on meta."""

    def __init__(self, config):
        raise TypeError("simulated: __init__ reads a parameter value")


def test_only_the_lazy_prologue_offers_the_lazy_load_setting(tmp_path):
    """The CP/TP structure gate builds a shell too, whatever ``ep_lazy_loading`` says."""
    config = LlamaConfig(
        hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2, vocab_size=64
    )
    LlamaForCausalLM(config).save_pretrained(tmp_path, safe_serialization=True)

    def build(_incomplete):
        return instantiate_on_meta(
            str(tmp_path), _UnbuildableLlama, config, dtype=torch.bfloat16, trust_remote_code=False, config_only=True
        )

    with pytest.raises(MetaShellBuildError, match="TypeError: simulated") as bare:
        build(False)
    assert "lazy" not in str(bare.value).lower()
    with pytest.raises(RuntimeError, match="ep_lazy_loading=False") as lazy:
        lazy_load_prologue(
            str(tmp_path), config, None, dtype=torch.bfloat16, meta_init_phase="test", build_meta_shell=build
        )
    assert isinstance(lazy.value.__cause__, MetaShellBuildError)


def test_the_remote_modeling_class_comes_from_the_runs_revision(monkeypatch, config):
    """Unpinned, the fetch resolves the modeling file at ``main``, training newer code on older weights with no
    error."""
    fetched = {}

    def fake_fetch(class_reference, repo, **kwargs):
        fetched.update(reference=class_reference, repo=repo, **kwargs)
        return GptOssForCausalLM

    monkeypatch.setattr(meta_shell, "get_class_from_dynamic_module", fake_fetch)
    config.auto_map = {"AutoModelForCausalLM": "modeling_remote.RemoteForCausalLM"}
    config._name_or_path = "org/remote-moe"

    resolved = meta_shell._resolve_remote_code_class(
        AutoModelForCausalLM, config, trust_remote_code=True, revision=PINNED_COMMIT
    )

    assert resolved is GptOssForCausalLM
    assert fetched["repo"] == "org/remote-moe"
    assert fetched.get("revision") == PINNED_COMMIT, f"modeling file fetched off the run's revision: {fetched}"


def test_config_backed_rotary_materializes_without_full_twin_build(monkeypatch, checkpoint, config):
    """A standard model whose stranded non-persistent buffers belong to config-backed leaf modules (like rotary
    embeddings) materializes them directly without constructing a second full config-only twin."""

    def forbid_twin(*args, **kwargs):
        raise AssertionError("_instantiate_from_config_on_meta should not run when leaf rebuild suffices")

    monkeypatch.setattr(meta_shell, "_instantiate_from_config_on_meta", forbid_twin)
    model = instantiate_on_meta(checkpoint, GptOssForCausalLM, config, dtype=torch.bfloat16, trust_remote_code=False)
    assert all(p.is_meta for p in model.parameters())
    assert all(not b.is_meta for b in model.buffers())


def test_meta_shell_tier2_leaf_and_tier3_subtower_graft_without_root_twin(monkeypatch):
    """Tier 2 rebuilds a non-rotary config-backed leaf on CPU without calling ``_instantiate_from_config_on_meta``;
    Tier 3 rebuilds only a sub-``PreTrainedModel`` tower (not the root model) for ctor-arg non-persistent buffers."""

    class _LeafWithBuf(nn.Module):
        def __init__(self, cfg):
            super().__init__()
            self.config = cfg
            self.register_buffer("table", torch.arange(4, dtype=torch.float32), persistent=False)

    class _RootLeaf(nn.Module):
        def __init__(self, cfg):
            super().__init__()
            self.leaf = _LeafWithBuf(cfg)

    orig_inst = meta_shell._instantiate_from_config_on_meta
    leaf_cfg = SimpleNamespace(tag="leaf")
    root_leaf = _RootLeaf(leaf_cfg)
    root_leaf.leaf._buffers["table"] = torch.empty(4, dtype=torch.float32, device="meta")
    monkeypatch.setattr(
        meta_shell,
        "_instantiate_from_config_on_meta",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("Tier 2 should not build any config twin")),
    )
    meta_shell._materialize_nonpersistent_buffers_from_config_twin(
        root_leaf, _RootLeaf, leaf_cfg, torch.bfloat16, False
    )
    assert not root_leaf.leaf.table.is_meta
    assert torch.equal(root_leaf.leaf.table, torch.arange(4, dtype=torch.float32))

    # Tier 3: ctor-arg buffer inside a sub-PreTrainedModel tower -> rebuilds ONLY the tower, never the root class.
    class _CtorArgBuf(nn.Module):
        def __init__(self, width: int):
            super().__init__()
            self.register_buffer("grid", torch.ones(width, dtype=torch.float32) * 3.0, persistent=False)

    class _SubTower(LlamaForCausalLM):
        def __init__(self, cfg):
            super().__init__(cfg)
            self.pos = _CtorArgBuf(4)

    class _CompositeRoot(nn.Module):
        def __init__(self, tower_cfg):
            super().__init__()
            self.vision_tower = _SubTower(tower_cfg)

    tower_cfg = LlamaConfig(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        vocab_size=32,
    )
    composite = _CompositeRoot(tower_cfg)
    composite.vision_tower.pos._buffers["grid"] = torch.empty(4, dtype=torch.float32, device="meta")
    built_classes: list[type] = []

    def _recording_inst(cls, cfg, dt, trc, **kw):
        built_classes.append(cls)
        assert cls is _SubTower, f"Expected sub-tower twin, got {cls}"
        return orig_inst(cls, cfg, dt, trc, **kw)

    monkeypatch.setattr(meta_shell, "_instantiate_from_config_on_meta", _recording_inst)
    meta_shell._materialize_nonpersistent_buffers_from_config_twin(
        composite, _CompositeRoot, tower_cfg, torch.bfloat16, False
    )
    assert built_classes == [_SubTower]
    assert not composite.vision_tower.pos.grid.is_meta
    assert torch.equal(composite.vision_tower.pos.grid, torch.ones(4, dtype=torch.float32) * 3.0)


def test_ancestor_config_leaf_graft_skips_sub_twin_build(monkeypatch):
    """A parameterless leaf rotary module that omits ``self.config`` (like ``PixtralRotaryEmbedding``) grafts its
    non-persistent buffers via the owning ancestor ``PreTrainedModel.config`` without constructing a sub-twin."""

    class _NoSelfConfigRotary(torch.nn.Module):
        def __init__(self, config):
            super().__init__()
            self.register_buffer("inv_freq", torch.arange(config.hidden_size, dtype=torch.float32), persistent=False)

    class _SubTower(PreTrainedModel):
        config_class = GptOssConfig

        def __init__(self, cfg):
            super().__init__(cfg)
            self.rotary = _NoSelfConfigRotary(cfg)

    class _Root(torch.nn.Module):
        def __init__(self, cfg):
            super().__init__()
            self.vision_tower = _SubTower(cfg)

    cfg = GptOssConfig(hidden_size=16)
    with torch.device("meta"):
        root = _Root(cfg)
    assert root.vision_tower.rotary.inv_freq.is_meta

    def forbid_twin(*args, **kwargs):
        raise AssertionError("_instantiate_from_config_on_meta should not run when leaf graft suffices")

    monkeypatch.setattr(meta_shell, "_instantiate_from_config_on_meta", forbid_twin)
    meta_shell._materialize_nonpersistent_buffers_from_config_twin(root, _Root, cfg, torch.bfloat16, False)
    assert not root.vision_tower.rotary.inv_freq.is_meta
    assert torch.equal(root.vision_tower.rotary.inv_freq, torch.arange(16, dtype=torch.float32))


def test_sharded_local_checkpoint_skips_from_pretrained_meta_load(monkeypatch, tmp_path, config):
    """A local sharded unquantized safetensors checkpoint builds its meta shell directly from config without
    calling ``from_pretrained(device_map='meta')``, keeping real buffers, ``name_or_path``, and caller config
    immutability, while refusing concrete classes that override ``from_pretrained`` or carry nested quant configs."""
    torch.manual_seed(0)
    GptOssForCausalLM(config).to(torch.bfloat16).save_pretrained(
        tmp_path, safe_serialization=True, max_shard_size="1KB"
    )
    assert (tmp_path / "model.safetensors.index.json").is_file()

    def forbid_from_pretrained(*args, **kwargs):
        raise AssertionError("from_pretrained must not run for a local sharded unquantized checkpoint")

    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", forbid_from_pretrained)
    orig_attn = getattr(config, "_attn_implementation", None)
    shell = instantiate_on_meta(
        str(tmp_path),
        AutoModelForCausalLM,
        config,
        dtype=torch.bfloat16,
        trust_remote_code=False,
        attn_implementation="eager",
        revision="main",
    )
    assert all(p.is_meta for p in shell.parameters())
    assert all(not b.is_meta for b in shell.buffers())
    assert not shell.training
    assert shell.name_or_path == str(tmp_path)
    assert shell.config._name_or_path == str(tmp_path)
    assert getattr(config, "_attn_implementation", None) == orig_attn

    # Tied-embedding sharded checkpoint must preserve shared input/output embedding Parameter identity on meta.
    tied_dir = tmp_path / "tied"
    tied_cfg = LlamaConfig(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        vocab_size=32,
        tie_word_embeddings=True,
        dtype=torch.bfloat16,
    )
    LlamaForCausalLM(tied_cfg).to(torch.bfloat16).save_pretrained(
        tied_dir, safe_serialization=True, max_shard_size="1KB"
    )
    tied_shell = instantiate_on_meta(
        str(tied_dir), AutoModelForCausalLM, tied_cfg, dtype=torch.bfloat16, trust_remote_code=False
    )
    assert tied_shell.get_output_embeddings().weight is tied_shell.get_input_embeddings().weight

    # Concrete class overriding from_pretrained must NOT take the config-only shortcut.
    class _CustomLoadModel(GptOssForCausalLM):
        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            return super().from_pretrained(*args, **kwargs)

    monkeypatch.setattr(meta_shell, "mapped_model_class", lambda cfg, *cls: _CustomLoadModel)
    assert not meta_shell._supports_config_only_meta_shell(str(tmp_path), AutoModelForCausalLM, config, False, {})

    # Composite config with nested quantization_config (on text or non-text sub-config) must NOT take shortcut.
    nested_quant = SimpleNamespace(
        get_text_config=lambda: SimpleNamespace(quantization_config={"quant_method": "fp8"})
    )
    assert not meta_shell._supports_config_only_meta_shell(str(tmp_path), GptOssForCausalLM, nested_quant, False, {})
    vision_quant = SimpleNamespace(
        sub_configs={"vision_config": object},
        vision_config=SimpleNamespace(quantization_config={"quant_method": "fp8"}),
    )
    assert not meta_shell._supports_config_only_meta_shell(str(tmp_path), GptOssForCausalLM, vision_quant, False, {})

    # Random-init shells (build_config_meta_shell / config_only=True) must keep persistent buffers real, while the
    # checkpoint-loading fast path moves persistent buffers to meta so stranded_on_meta still catches a missed buffer.
    class _PersistentBufLlama(LlamaForCausalLM):
        def __init__(self, cfg):
            super().__init__(cfg)
            self.register_buffer("e_score_correction_bias", torch.zeros(4, dtype=torch.float32), persistent=True)

    pb_dir = tmp_path / "persistent_buf"
    _PersistentBufLlama(tied_cfg).to(torch.bfloat16).save_pretrained(
        pb_dir, safe_serialization=True, max_shard_size="1KB"
    )
    rand_shell = meta_shell.build_config_meta_shell(
        _PersistentBufLlama, tied_cfg, torch.bfloat16, trust_remote_code=False
    )
    assert not rand_shell.e_score_correction_bias.is_meta
    cfg_only_shell = instantiate_on_meta(
        str(pb_dir), _PersistentBufLlama, tied_cfg, dtype=torch.bfloat16, trust_remote_code=False, config_only=True
    )
    assert not cfg_only_shell.e_score_correction_bias.is_meta
    ckpt_shell = instantiate_on_meta(
        str(pb_dir), _PersistentBufLlama, tied_cfg, dtype=torch.bfloat16, trust_remote_code=False
    )
    assert ckpt_shell.e_score_correction_bias.is_meta
    assert all(
        not buf.is_meta
        for mod in ckpt_shell.modules()
        for attr, buf in mod._buffers.items()
        if buf is not None and attr in mod._non_persistent_buffers_set
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
