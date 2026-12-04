#!/usr/bin/env python
"""Mistral4, the text backbone of Mistral3 VLMs, is claimed by the EP, CP and TP registries."""

import pytest
import torch
from transformers import Mistral4Config
from transformers.models.mistral4.modeling_mistral4 import Mistral4MoE

from halo.distributed.context_parallel.families import ULYSSES_ATTENTION_MAP, Mistral4UlyssesAttention
from halo.distributed.expert_parallel.families.mistral4 import EPMistral4MoELayer
from halo.distributed.expert_parallel.families.roster import MOE_LAYER_MAP
from halo.distributed.tensor_parallel.parallelize_attention import TP_SHARDABLE_ATTENTION_CLASSES
from tests.common.parallelism import single_process_ep_config


def test_ep_wraps_the_mistral4_moe_block():
    assert MOE_LAYER_MAP["Mistral4MoE"] is EPMistral4MoELayer


def test_cp_wraps_mistral4_attention():
    assert ULYSSES_ATTENTION_MAP["Mistral4Attention"] is Mistral4UlyssesAttention


def test_tp_shards_mistral4_attention():
    assert "Mistral4Attention" in TP_SHARDABLE_ATTENTION_CLASSES


def test_ep_mistral4_skips_redundant_router_topk_and_matches_stock(monkeypatch):
    """``EPMistral4MoELayer`` projects logits directly without re-running ``Mistral4TopkRouter.forward``'s top-k."""
    torch.manual_seed(0)
    config = Mistral4Config(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        moe_intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        kv_lora_rank=8,
        q_lora_rank=None,
        qk_nope_head_dim=4,
        qk_rope_head_dim=4,
        v_head_dim=4,
        n_routed_experts=8,
        num_experts_per_tok=2,
        n_group=2,
        topk_group=1,
        norm_topk_prob=True,
        routed_scaling_factor=1.5,
    )
    stock = Mistral4MoE(config).eval()
    # Mistral4Experts leaves gate_up_proj/down_proj uninitialized (torch.empty); populate finite weights.
    with torch.no_grad():
        for param in stock.parameters():
            param.normal_(0.0, 0.02)
    x = torch.randn(2, 5, 16)
    with torch.no_grad():
        expected = stock(x)

    ep_layer = EPMistral4MoELayer(stock, single_process_ep_config(8)).cpu().eval()
    assert ep_layer.SEVERS_AUX_LOSS is True

    def _forbid_router_forward(*_args, **_kwargs):
        raise AssertionError("EPMistral4MoELayer must not call Mistral4TopkRouter.forward (double-routing)")

    monkeypatch.setattr(ep_layer.gate, "forward", _forbid_router_forward)
    with torch.no_grad():
        actual = ep_layer(x)
    assert torch.allclose(actual, expected, rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
