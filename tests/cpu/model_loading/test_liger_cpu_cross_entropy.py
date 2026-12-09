"""``liger_cross_entropy`` CPU fallback and sync-free CUDA dispatch guard (``halo/model_loading/liger/cross_entropy.py``)."""

import inspect
import os
import re
import subprocess
import sys
import types

import liger_kernel.transformers.model.gpt_oss as liger_gpt_oss_modeling
import pytest
import torch
import torch.nn.functional as F
import triton
from liger_kernel.transformers import functional as liger_functional
from liger_kernel.transformers.model import loss_utils as liger_loss_utils
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from halo.model_loading.liger import cross_entropy
from halo.model_loading.liger.cross_entropy import liger_cross_entropy


@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
def test_cpu_tensors_fall_back_to_torch(reduction):
    torch.manual_seed(0)
    logits = torch.randn(4, 10, requires_grad=True)
    target = torch.randint(0, 10, (4,))
    loss = liger_cross_entropy(logits, target, reduction=reduction)
    assert torch.allclose(loss, F.cross_entropy(logits.detach(), target, reduction=reduction))
    loss.sum().backward()  # The fallback keeps the autograd path intact.
    assert logits.grad is not None


class _FakeCudaTensor(torch.Tensor):
    is_cuda = True


def test_sync_free_path_guards_and_no_grad_detach(monkeypatch):
    seen = []

    def fake_apply(logits, target, ignore_index, reduction):
        seen.append((logits.requires_grad, ignore_index, reduction))
        return torch.tensor(0.0)

    monkeypatch.setattr(cross_entropy._SyncFreeLigerCrossEntropy, "apply", staticmethod(fake_apply))

    # Subclass tensors (e.g., DTensor) stay off the plain-Tensor sync-free path; fallback checks LigerCrossEntropyLoss.
    fallback = []
    monkeypatch.setattr(
        cross_entropy, "_default_ce", lambda: lambda x, y: fallback.append("default") or torch.tensor(0.0)
    )
    sub_logits = torch.randn(4, 10).as_subclass(_FakeCudaTensor)
    sub_target = torch.randint(0, 10, (4,)).as_subclass(_FakeCudaTensor)
    liger_cross_entropy(sub_logits, sub_target)
    assert fallback == ["default"]
    assert seen == []


def test_scoped_flce_patch_leaves_liger_functional_untouched():
    original_f = liger_loss_utils.F
    original_fn = liger_functional.liger_fused_linear_cross_entropy
    try:
        cross_entropy.patch_liger_fused_linear_cross_entropy()
        assert liger_loss_utils.F.liger_fused_linear_cross_entropy is cross_entropy.liger_fused_linear_cross_entropy
        assert liger_functional.liger_fused_linear_cross_entropy is original_fn
        before = liger_loss_utils.F
        cross_entropy.patch_liger_fused_linear_cross_entropy()
        assert liger_loss_utils.F is before
    finally:
        liger_loss_utils.F = original_f


def test_flce_fallback_binds_upstream_signature(monkeypatch):
    """Fallback kwargs forwarded to upstream ``liger_fused_linear_cross_entropy`` must bind cleanly against its live
    signature (catches non-existent kwargs like ``ce_impl``/``ce_mode`` when e.g. GptOss passes ``chunk_mem_const=8``)."""
    upstream_sig = inspect.signature(cross_entropy._UPSTREAM_FLCE)
    bound_calls = []

    def strict_upstream(*args, **kwargs):
        bound = upstream_sig.bind(*args, **kwargs)
        bound_calls.append(bound.arguments)
        return torch.tensor(0.0)

    monkeypatch.setattr(cross_entropy, "_UPSTREAM_FLCE", strict_upstream)
    hidden = torch.randn(4, 8)
    weight = torch.randn(16, 8)
    target = torch.randint(0, 16, (4,))
    out = cross_entropy.liger_fused_linear_cross_entropy(hidden, weight, target, chunk_mem_const=8)
    assert out.item() == 0.0
    assert len(bound_calls) == 1
    if "chunk_mem_const" in upstream_sig.parameters:
        assert bound_calls[0]["chunk_mem_const"] == 8


def test_flce_chunk_size_scales_with_budget():
    chunk_512 = cross_entropy._flce_chunk_size(
        49152, 4096, 131072, 2, budget_bytes=cross_entropy._FLCE_LOGITS_BUDGET_BYTES
    )
    chunk_1024 = cross_entropy._flce_chunk_size(
        49152, 4096, 131072, 2, budget_bytes=cross_entropy._FLCE_LARGE_VRAM_LOGITS_BUDGET_BYTES
    )
    chunk_2048 = cross_entropy._flce_chunk_size(
        49152, 4096, 131072, 2, budget_bytes=cross_entropy._FLCE_XL_VRAM_LOGITS_BUDGET_BYTES
    )
    assert chunk_512 == 2048
    assert chunk_1024 == 4096
    assert chunk_2048 == 8192


def test_select_active_rows_thresholds_and_sync_debug_guard(monkeypatch):
    ignore = -100
    # Below minimum row threshold: skips compaction.
    small = torch.full((cross_entropy._FLCE_COMPACT_MIN_ROWS - 1,), ignore, dtype=torch.long)
    assert cross_entropy._select_active_rows(small, ignore) == (None, None)

    # At/above threshold: returns exact active indices for 0%, 50%, and 100% ignored.
    n = cross_entropy._FLCE_COMPACT_MIN_ROWS
    all_ignored = torch.full((n,), ignore, dtype=torch.long)
    idx_none, n_none = cross_entropy._select_active_rows(all_ignored, ignore)
    assert n_none == 0 and idx_none.numel() == 0

    half_ignored = torch.arange(n, dtype=torch.long)
    half_ignored[::2] = ignore
    idx_half, n_half = cross_entropy._select_active_rows(half_ignored, ignore)
    assert n_half == n // 2
    assert torch.equal(idx_half, torch.arange(1, n, 2, dtype=torch.long))

    # Under sync_debug_mode != 0 on CUDA tensors: stays strictly sync-free.
    fake_cuda = half_ignored.as_subclass(_FakeCudaTensor)
    monkeypatch.setattr(torch.cuda, "get_sync_debug_mode", lambda: 2)
    assert cross_entropy._select_active_rows(fake_cuda, ignore) == (None, None)


def test_lce_forward_hoists_active_row_compaction_before_model_forward(monkeypatch):
    """``lce_forward`` computes ``shift_labels`` and active row indices before ``self.model(...)`` runs."""
    order = []

    class _FakeBackbone(torch.nn.Module):
        def forward(self, **kwargs):
            order.append("model")
            hidden = torch.randn(1, 512, 8)
            return type(
                "Out",
                (),
                {
                    "last_hidden_state": hidden,
                    "past_key_values": None,
                    "hidden_states": None,
                    "attentions": None,
                    "router_logits": None,
                },
            )()

    class _FakeModel:
        def __init__(self):
            self.training = True
            self.config = type("Cfg", (), {"model_type": "mistral4", "final_logit_softcapping": None})()
            self.lm_head = torch.nn.Linear(8, 16, bias=False)
            self.model = _FakeBackbone()

    def fake_select(target, ignore_index):
        order.append("select_active_rows")
        return torch.arange(256, dtype=torch.long), 256

    seen_precomputed = []

    def fake_lce_loss(*args, **kwargs):
        order.append("loss")
        seen_precomputed.append(kwargs.get("_precomputed_active"))
        return torch.tensor(1.0)

    monkeypatch.setattr(
        cross_entropy, "_resolve_fused_scoring", lambda model, skip, has_labels: (True, cross_entropy.HeadTransform())
    )
    monkeypatch.setattr(cross_entropy, "_select_active_rows", fake_select)
    monkeypatch.setattr(cross_entropy, "LigerForCausalLMLoss", fake_lce_loss)
    monkeypatch.setattr(cross_entropy, "resolve_cache_name", lambda fn: "past_key_values")
    lce_fwd = cross_entropy.build_lce_forward()
    m = _FakeModel()
    labels = torch.arange(512, dtype=torch.long).unsqueeze(0).as_subclass(_FakeCudaTensor)
    lce_fwd(m, labels=labels, skip_logits=True)
    assert order == ["select_active_rows", "model", "loss"], order
    assert seen_precomputed[0][1:] == (256, 512)


def test_softcap_scale_ce_accuracy_matches_left_tie_break_argmax():
    """The argmax-free accuracy path in ``_softcap_scale_ce_kernel`` matches left tie-breaking argmax on every tile."""
    script = r"""
import torch
from halo.model_loading.liger.cross_entropy import _softcap_scale_ce_kernel

# 3 tiles of BLOCK_SIZE=16 (n_cols=48): unique win, same-tile left tie, earlier-tile left tie,
# same-tile right tie, later-tile right tie, strict loser, y=0 all-tie, and start==y boundary win.
logits = torch.full((8, 48), -5.0, dtype=torch.float32)
targets = torch.tensor([20, 20, 35, 20, 5, 20, 0, 16], dtype=torch.int64)
logits[0, 20] = 3.0                                   # unique winner -> 1
logits[1, 18] = 3.0; logits[1, 20] = 3.0              # same-tile left tie -> 0
logits[2, 3] = 3.0; logits[2, 35] = 3.0               # earlier-tile left tie -> 0
logits[3, 20] = 3.0; logits[3, 25] = 3.0              # same-tile right tie -> 1
logits[4, 5] = 3.0; logits[4, 40] = 3.0               # later-tile right tie -> 1
logits[5, 20] = 3.0; logits[5, 44] = 4.0              # strict loser -> 0
logits[6, :] = 2.0                                    # y=0 all-tie -> 1
logits[7, 16] = 3.0; logits[7, 17] = 3.0              # tile-start right tie -> 1

expected = (logits.argmax(dim=-1) == targets).to(torch.float32)
assert expected.tolist() == [1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0], expected.tolist()

for return_pred in (False, True):
    x = logits.clone()
    loss_1d = torch.empty(8, dtype=torch.float32)
    acc_1d = torch.empty(8, dtype=torch.float32)
    pred_1d = torch.empty(8, dtype=torch.int64)
    _softcap_scale_ce_kernel[(8,)](
        X_ptr=x,
        X_stride=48,
        Y_ptr=targets,
        Y_stride=1,
        loss_ptr=loss_1d,
        loss_stride=1,
        token_accuracy_ptr=acc_1d,
        token_accuracy_stride=1,
        predicted_tokens_ptr=pred_1d,
        predicted_tokens_stride=1,
        inv_d_ptr=loss_1d,
        inv_d_stride=0,
        dlogits_scale_ptr=loss_1d,
        n_cols=48,
        valid_cols=48,
        ignore_index=-100,
        softcap=0.0,
        logit_scale=1.0,
        inv_softcap=0.0,
        HAS_SOFTCAP=False,
        BOUNDED_SOFTCAP=False,
        SINGLE_PASS_UNNORM=False,
        RETURN_TOKEN_ACCURACY=True,
        RETURN_PREDICTED_TOKENS=return_pred,
        HAS_GRADIENTS=False,
        HAS_DLOGITS_SCALE=False,
        BLOCK_SIZE=16,
    )
    assert torch.equal(acc_1d, expected), f"return_pred={return_pred}: {acc_1d.tolist()} != {expected.tolist()}"

# Verify BOUNDED_SOFTCAP=True (softcap=30.0) matches BOUNDED_SOFTCAP=False on ties, padded tail (valid_cols=44),
# and a NaN target row across loss, grad, and token_accuracy.
import triton
import triton.language as tl
from halo.model_loading.liger import cross_entropy as ce_mod

@triton.jit
def _interp_tanh(x):
    return 2.0 * tl.sigmoid(2.0 * x.to(tl.float32)) - 1.0

ce_mod._fast_tanh = _interp_tanh

soft_logits = logits.clone()
soft_logits[:, 44:] = 100.0  # padded decoy columns must be ignored!
soft_logits[5, 44] = -5.0
soft_logits[5, 40] = 4.0
soft_logits[7, 16] = float("nan")  # NaN at target y must yield acc=0 and loss=NaN
soft_targets = targets.clone()
soft_targets[1] = -100  # ignore_index row must zero x and set inv_d=1.0
soft_targets[2] = 43    # boundary last valid column in tail tile (valid_cols - 1)
x_ref = soft_logits.clone()
x_bnd = soft_logits.clone()
x_sp = soft_logits.clone()
loss_ref, acc_ref, pred_ref = torch.empty(8), torch.empty(8), torch.empty(8, dtype=torch.int64)
loss_bnd, acc_bnd, pred_bnd = torch.empty(8), torch.empty(8), torch.empty(8, dtype=torch.int64)
loss_sp, acc_sp, pred_sp, inv_d_sp = torch.empty(8), torch.empty(8), torch.empty(8, dtype=torch.int64), torch.empty(8)
for bounded, single_pass, x_buf, l_buf, a_buf, p_buf, d_buf in (
    (False, False, x_ref, loss_ref, acc_ref, pred_ref, loss_ref),
    (True, False, x_bnd, loss_bnd, acc_bnd, pred_bnd, loss_bnd),
    (True, True, x_sp, loss_sp, acc_sp, pred_sp, inv_d_sp),
):
    _softcap_scale_ce_kernel[(8,)](
        X_ptr=x_buf,
        X_stride=48,
        Y_ptr=soft_targets,
        Y_stride=1,
        loss_ptr=l_buf,
        loss_stride=1,
        token_accuracy_ptr=a_buf,
        token_accuracy_stride=1,
        predicted_tokens_ptr=p_buf,
        predicted_tokens_stride=1,
        inv_d_ptr=d_buf,
        inv_d_stride=1 if single_pass else 0,
        dlogits_scale_ptr=l_buf,
        n_cols=48,
        valid_cols=44,
        ignore_index=-100,
        softcap=30.0,
        logit_scale=1.0,
        inv_softcap=1.0 / 30.0,
        HAS_SOFTCAP=True,
        BOUNDED_SOFTCAP=bounded,
        SINGLE_PASS_UNNORM=single_pass,
        RETURN_TOKEN_ACCURACY=True,
        RETURN_PREDICTED_TOKENS=False,
        HAS_GRADIENTS=True,
        HAS_DLOGITS_SCALE=False,
        BLOCK_SIZE=16,
    )
assert torch.equal(acc_bnd, acc_ref), f"{acc_bnd.tolist()} != {acc_ref.tolist()}"
assert torch.equal(acc_sp, acc_ref), f"{acc_sp.tolist()} != {acc_ref.tolist()}"
assert acc_bnd[7].item() == 0.0 and torch.isnan(loss_bnd[7])
assert acc_sp[7].item() == 0.0 and torch.isnan(loss_sp[7])
assert inv_d_sp[1].item() == 1.0 and (x_sp[1] == 0.0).all() and loss_sp[1].item() == 0.0
torch.testing.assert_close(loss_bnd[:7], loss_ref[:7], rtol=1e-5, atol=1e-5)
torch.testing.assert_close(loss_sp[:7], loss_ref[:7], rtol=1e-5, atol=1e-5)
torch.testing.assert_close(x_bnd[:7], x_ref[:7], rtol=1e-5, atol=1e-5)
torch.testing.assert_close(x_sp[:7] * inv_d_sp[:7, None], x_ref[:7], rtol=1e-5, atol=1e-5)
assert (x_bnd[:, 44:] == 0.0).all() and (x_sp[:, 44:] == 0.0).all()
# Verify zero-FLOP Pass-2 dlogits_scale shift (HAS_DLOGITS_SCALE=True, HAS_SOFTCAP=False) matches scaled ref.
x_unscaled = logits.clone()
x_prescaled = logits.clone()
l_unscaled, a_unscaled, p_unscaled = torch.empty(8), torch.empty(8), torch.empty(8, dtype=torch.int64)
l_prescaled, a_prescaled, p_prescaled = torch.empty(8), torch.empty(8), torch.empty(8, dtype=torch.int64)
d_scale_t = torch.tensor(0.125, dtype=torch.float32)
for use_dscale, x_b, l_b, a_b, p_b in (
    (False, x_unscaled, l_unscaled, a_unscaled, p_unscaled),
    (True, x_prescaled, l_prescaled, a_prescaled, p_prescaled),
):
    _softcap_scale_ce_kernel[(8,)](
        X_ptr=x_b,
        X_stride=48,
        Y_ptr=targets,
        Y_stride=1,
        loss_ptr=l_b,
        loss_stride=1,
        token_accuracy_ptr=a_b,
        token_accuracy_stride=1,
        predicted_tokens_ptr=p_b,
        predicted_tokens_stride=1,
        inv_d_ptr=l_b,
        inv_d_stride=0,
        dlogits_scale_ptr=d_scale_t,
        n_cols=48,
        valid_cols=48,
        ignore_index=-100,
        softcap=0.0,
        logit_scale=1.0,
        inv_softcap=0.0,
        HAS_SOFTCAP=False,
        BOUNDED_SOFTCAP=False,
        SINGLE_PASS_UNNORM=False,
        RETURN_TOKEN_ACCURACY=True,
        RETURN_PREDICTED_TOKENS=False,
        HAS_GRADIENTS=True,
        HAS_DLOGITS_SCALE=use_dscale,
        BLOCK_SIZE=16,
    )
torch.testing.assert_close(l_prescaled, l_unscaled, rtol=1e-5, atol=1e-5)
torch.testing.assert_close(x_prescaled, x_unscaled * 0.125, rtol=1e-5, atol=1e-5)
assert torch.equal(a_prescaled, a_unscaled)
print("SOFTCAP_CE_TIE_PASS")
"""
    env = {**os.environ, "TRITON_INTERPRET": "1"}
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "SOFTCAP_CE_TIE_PASS" in proc.stdout


@pytest.mark.parametrize("cc", [90, 100, 103])
@pytest.mark.parametrize("return_acc", [False, True])
@pytest.mark.parametrize("single_pass", [False, True])
def test_softcap_scale_ce_bounded_ptx_zero_spills_and_low_barriers(cc: int, return_acc: bool, single_pass: bool):
    """``BOUNDED_SOFTCAP=True`` (both 2-pass and single-pass unnormalized) compiles with zero local spills and low
    ``bar.sync`` barriers on SM90/100/103."""
    block_size = (
        cross_entropy._SOFTCAP_CE_SINGLE_PASS_BLOCK_SIZE if single_pass else cross_entropy._SOFTCAP_CE_BLOCK_SIZE
    )
    src = ASTSource(
        fn=cross_entropy._softcap_scale_ce_kernel,
        signature={
            "X_ptr": "*bf16",
            "X_stride": "i32",
            "Y_ptr": "*i64",
            "Y_stride": "i32",
            "loss_ptr": "*fp32",
            "loss_stride": "i32",
            "token_accuracy_ptr": "*fp32",
            "token_accuracy_stride": "i32",
            "predicted_tokens_ptr": "*i64",
            "predicted_tokens_stride": "i32",
            "inv_d_ptr": "*fp32",
            "inv_d_stride": "i32",
            "dlogits_scale_ptr": "*fp32",
            "n_cols": "i32",
            "valid_cols": "i32",
            "ignore_index": "i32",
            "softcap": "fp32",
            "logit_scale": "fp32",
            "inv_softcap": "fp32",
        },
        constexprs={
            "HAS_SOFTCAP": True,
            "BOUNDED_SOFTCAP": True,
            "SINGLE_PASS_UNNORM": single_pass,
            "RETURN_TOKEN_ACCURACY": return_acc,
            "RETURN_PREDICTED_TOKENS": False,
            "HAS_GRADIENTS": True,
            "HAS_DLOGITS_SCALE": False,
            "BLOCK_SIZE": block_size,
        },
        attrs={(0,): [["tt.divisibility", 16]], (1,): [["tt.divisibility", 16]]},
    )
    compiled = triton.compile(src, target=GPUTarget("cuda", cc, 32), options={"num_warps": 8})
    ptx = compiled.asm["ptx"]
    local_bytes = sum(int(m.group(1)) for m in re.finditer(r"\.local\s+\.align\s+\d+\s+\.b8\s+\S+\[(\d+)\]", ptx))
    assert local_bytes == 0, (
        f"SM{cc} bounded softcap CE single_pass={single_pass} return_acc={return_acc} spilled {local_bytes} B"
    )
    assert "st.local" not in ptx and "ld.local" not in ptx
    bar_count = len(re.findall(r"\bbar\.sync\b", ptx))
    max_bars = 6 if return_acc else 4
    assert bar_count <= max_bars, (
        f"SM{cc} bounded softcap CE return_acc={return_acc} emitted {bar_count} bar.sync (expected <={max_bars})"
    )


def test_upstream_lce_pre_forward_hoist_orders_sync_and_clears_stash(monkeypatch):
    """``install_upstream_lce_pre_forward_hoist`` shifts labels and runs active-row + flash-mask checks before an
    upstream Liger ``lce_forward`` runs the backbone, hands off via stash, and clears on exit or exception."""
    order = []
    consumed = []

    def fake_upstream_lce_forward(
        self, input_ids=None, attention_mask=None, labels=None, skip_logits=None, logits_to_keep=0, **kwargs
    ):
        order.append("backbone")
        shift_labels = kwargs.get("shift_labels")
        assert shift_labels is not None
        consumed.append(cross_entropy._consume_stashed_precomputed_active(shift_labels.reshape(-1)))
        if getattr(self, "boom", False):
            raise RuntimeError("boom")
        return "ok"

    fake_upstream_lce_forward.__module__ = "liger_kernel.transformers.model.gpt_oss"

    class _FakeUpstreamModel(torch.nn.Module):
        forward = fake_upstream_lce_forward

    def fake_select(target, ignore_index):
        order.append("select_active_rows")
        return torch.arange(16, dtype=torch.long), 16

    def fake_resolve_mask(mask):
        order.append("resolve_flash_mask_check")
        return (mask, torch.tensor(True))

    def fake_ensure_memo(mask, flag):
        order.append("ensure_flash_mask_memo")

    monkeypatch.setattr(cross_entropy, "_select_active_rows", fake_select)
    monkeypatch.setattr(cross_entropy, "resolve_flash_mask_check", fake_resolve_mask)
    monkeypatch.setattr(cross_entropy, "ensure_flash_mask_memo", fake_ensure_memo)

    # Real upstream gpt_oss lce_forward (uses **kwargs for shift_labels) must be wrappable and upgrade its loss helper.
    wrapped_real = cross_entropy._wrap_upstream_lce_forward(liger_gpt_oss_modeling.lce_forward)
    assert wrapped_real is not liger_gpt_oss_modeling.lce_forward
    assert getattr(wrapped_real, cross_entropy._UPSTREAM_LCE_HOIST_ATTR, False) is True
    assert liger_gpt_oss_modeling.LigerForCausalLMLoss is cross_entropy.LigerForCausalLMLoss

    fake_mod = types.SimpleNamespace(_FakeUpstreamModel=_FakeUpstreamModel)
    cross_entropy.install_upstream_lce_pre_forward_hoist(fake_mod)
    # Idempotent: wrapping twice keeps the same wrapper object.
    wrapped_once = _FakeUpstreamModel.forward
    assert wrapped_once is not fake_upstream_lce_forward
    cross_entropy.install_upstream_lce_pre_forward_hoist(fake_mod)
    assert _FakeUpstreamModel.forward is wrapped_once

    model = _FakeUpstreamModel()
    model.train()
    labels = torch.arange(32, dtype=torch.long).unsqueeze(0).as_subclass(_FakeCudaTensor)
    mask = torch.ones((1, 32), dtype=torch.long).as_subclass(_FakeCudaTensor)
    assert model(labels=labels, attention_mask=mask) == "ok"
    assert order == ["resolve_flash_mask_check", "select_active_rows", "ensure_flash_mask_memo", "backbone"]
    assert consumed[0][1:] == (16, 32)
    assert cross_entropy._stashed_precomputed_active is None

    # Exception clears the stash in finally.
    model.boom = True
    with pytest.raises(RuntimeError, match="boom"):
        model(labels=labels, attention_mask=mask)
    assert cross_entropy._stashed_precomputed_active is None


def test_scatter_or_zero_rows_and_fill_zero_or_nan_interpret_parity():
    """``_scatter_valid_indices_kernel``, 1-pass ``_scatter_or_zero_rows_kernel``, ``_scale_rows_skip_ignored_kernel``,
    and ``_fill_zero_or_nan_kernel`` preserve exact IEEE-754 semantics across finite/0/1/Inf/NaN scales and tiles."""
    assert cross_entropy._resolve_row_scale_tile(4608) == (16384, 512, 2, True)
    assert cross_entropy._resolve_row_scale_tile(2304) == (16384, 1024, 4, False)
    assert cross_entropy._resolve_row_scale_tile(2816) == (16384, 1024, 4, False)
    assert cross_entropy._resolve_row_scale_tile(768) == (16384, 256, 1, True)
    assert cross_entropy._resolve_row_scale_tile(4096) == (16384, 1024, 4, True)
    assert cross_entropy._resolve_row_scale_tile(4610)[3] is False
    script = """
import torch
from halo.model_loading.liger import cross_entropy as ce_mod

# 1. _scatter_valid_indices_kernel builds both valid_idx and reverse row_to_compact (-1 for ignored).
targets = torch.tensor([-100, 5, -100, 12, 0, -100, 9, 3], dtype=torch.int64)
valid_mask = targets != -100
pos = valid_mask.cumsum(0, dtype=torch.int32)
valid_idx = torch.full((8,), -99, dtype=torch.int32)
row_to_compact = torch.full((8,), -99, dtype=torch.int32)
ce_mod._scatter_valid_indices_kernel[(2,)](valid_mask, pos, valid_idx, row_to_compact, 8, BLOCK_SIZE=4)
assert valid_idx[:5].tolist() == [1, 3, 4, 6, 7]
assert row_to_compact.tolist() == [-1, 0, -1, 1, 2, -1, 3, 4]

# 2. _scatter_or_zero_rows_kernel across EVEN_COLS=True/False, HAS_ROW_SCALE=True/False, and finite/0/1/Inf/NaN scales.
src = torch.arange(1, 5 * 18 + 1, dtype=torch.float32).reshape(5, 18)
inv_d = torch.tensor([0.5, 0.25, 2.0, 1.5, 0.1], dtype=torch.float32)
for n_cols, even_cols, block_size in ((16, True, 8), (18, False, 8)):
    src_c = src[:, :n_cols].contiguous()
    for has_rs in (False, True):
        for scale_val in (1.0, 0.0, -2.5, float("inf"), float("-inf"), float("nan")):
            scale_t = torch.tensor(scale_val, dtype=torch.float32)
            # Poison destination with NaN/Inf to verify every element is overwritten.
            dst = torch.full((8, n_cols), float("nan"), dtype=torch.float32)
            ce_mod._scatter_or_zero_rows_kernel[(8, 1)](
                src_c, n_cols, dst, n_cols, row_to_compact, scale_t, inv_d if has_rs else scale_t,
                n_cols, HAS_ROW_SCALE=has_rs, EVEN_COLS=even_cols, COLS_PER_CTA=64, BLOCK_SIZE=block_size,
            )
            for r in range(8):
                c = row_to_compact[r].item()
                if c < 0:
                    if torch.isfinite(scale_t):
                        assert (dst[r] == 0.0).all(), (n_cols, has_rs, scale_val, r, dst[r])
                    else:
                        assert torch.isnan(dst[r]).all(), (n_cols, has_rs, scale_val, r, dst[r])
                else:
                    eff = scale_t * (inv_d[c] if has_rs else 1.0)
                    expected = src_c[c] * eff
                    if torch.isfinite(eff):
                        torch.testing.assert_close(dst[r], expected, rtol=1e-6, atol=1e-6)
                    else:
                        assert torch.equal(torch.isnan(dst[r]), torch.isnan(expected))
                        assert torch.equal(torch.isinf(dst[r]), torch.isinf(expected))

# 3. _fill_zero_or_nan_kernel across unmasked full CTA + masked tail CTA with poisoned buffer.
for scale_val in (0.0, 1.0, -2.5, float("inf"), float("-inf"), float("nan")):
    buf = torch.full((40,), float("nan"), dtype=torch.float32)
    buf[0] = float("inf")
    buf[1] = -3.5
    s = torch.tensor(scale_val, dtype=torch.float32)
    ce_mod._fill_zero_or_nan_kernel[(3,)](buf, s, 40, ELEMS_PER_CTA=16, BLOCK_SIZE=8)
    if torch.isfinite(s):
        assert (buf == 0.0).all()
    else:
        assert torch.isnan(buf).all()

# 4. _scale_rows_skip_ignored_kernel with EVEN_COLS=True/False and HAS_ROW_SCALE=True (including ignored row with NaN inv_d).
inv_d_full = torch.tensor([float("nan"), 0.5, float("nan"), 0.25, 2.0, float("nan"), 1.5, 0.1], dtype=torch.float32)
for n_cols, even_cols in ((16, True), (18, False)):
    x_in = torch.zeros((8, n_cols), dtype=torch.float32)
    for r in range(8):
        if targets[r] != -100:
            x_in[r] = float(r + 1)
    for scale_val in (0.0, 1.0, -2.0, float("inf"), float("nan")):
        x_buf = x_in.clone()
        s = torch.tensor(scale_val, dtype=torch.float32)
        ce_mod._scale_rows_skip_ignored_kernel[(8, 1)](
            x_buf, n_cols, targets, 1, s, inv_d_full, n_cols, -100,
            HAS_ROW_SCALE=True, EVEN_COLS=even_cols, COLS_PER_CTA=64, BLOCK_SIZE=8,
        )
        for r in range(8):
            if targets[r] == -100:
                if torch.isfinite(s):
                    assert (x_buf[r] == 0.0).all()
                else:
                    assert torch.isnan(x_buf[r]).all()
            else:
                expected = x_in[r] * (s * inv_d_full[r])
                if torch.isfinite(s):
                    torch.testing.assert_close(x_buf[r], expected)
                else:
                    assert torch.equal(torch.isnan(x_buf[r]), torch.isnan(expected))
                    assert torch.equal(torch.isinf(x_buf[r]), torch.isinf(expected))
print("SCATTER_ZERO_FILL_PASS")
"""
    env = {**os.environ, "TRITON_INTERPRET": "1"}
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "SCATTER_ZERO_FILL_PASS" in proc.stdout


@pytest.mark.parametrize("cc", [90, 100, 103])
def test_scatter_or_zero_and_scale_rows_ptx_compile_zero_spills(cc: int):
    """1-pass ``_scatter_or_zero_rows_kernel`` and ``_scale_rows_skip_ignored_kernel`` compile with zero local spills on
    SM90/100/103 for Inkling 2's ``H=4608`` (``BLOCK_SIZE=512, num_warps=2, EVEN_COLS=True``)."""
    src_scatter = ASTSource(
        fn=cross_entropy._scatter_or_zero_rows_kernel,
        signature={
            "src_ptr": "*bf16",
            "src_stride": "i32",
            "dst_ptr": "*bf16",
            "dst_stride": "i32",
            "row_to_compact_ptr": "*i32",
            "scale_ptr": "*fp32",
            "row_scale_ptr": "*fp32",
            "n_cols": "i32",
        },
        constexprs={"HAS_ROW_SCALE": True, "EVEN_COLS": True, "COLS_PER_CTA": 16384, "BLOCK_SIZE": 512},
        attrs={(0,): [["tt.divisibility", 16]], (2,): [["tt.divisibility", 16]], (7,): [["tt.divisibility", 16]]},
    )
    ptx_scatter = triton.compile(src_scatter, target=GPUTarget("cuda", cc, 32), options={"num_warps": 2}).asm["ptx"]
    assert "st.local" not in ptx_scatter and "ld.local" not in ptx_scatter

    src_skip = ASTSource(
        fn=cross_entropy._scale_rows_skip_ignored_kernel,
        signature={
            "x_ptr": "*bf16",
            "x_stride": "i32",
            "target_ptr": "*i64",
            "target_stride": "i32",
            "scale_ptr": "*fp32",
            "row_scale_ptr": "*fp32",
            "n_cols": "i32",
            "ignore_index": "i32",
        },
        constexprs={"HAS_ROW_SCALE": True, "EVEN_COLS": True, "COLS_PER_CTA": 16384, "BLOCK_SIZE": 512},
        attrs={(0,): [["tt.divisibility", 16]], (6,): [["tt.divisibility", 16]]},
    )
    ptx_skip = triton.compile(src_skip, target=GPUTarget("cuda", cc, 32), options={"num_warps": 2}).asm["ptx"]
    assert "st.local" not in ptx_skip and "ld.local" not in ptx_skip


def test_flce_all_ignored_backward_zero_and_nonfinite_scale(monkeypatch):
    """``_SyncFreeFusedLinearCrossEntropy`` with ``n_valid == 0`` saves 6 slots matching backward's unpack and returns
    exact zeros for finite ``grad_output`` and NaNs for non-finite ``grad_output``."""

    class _FakeCudaDeviceTensor(torch.Tensor):
        @property
        def device(self):
            return torch.device("cuda", 0)

    monkeypatch.setattr(cross_entropy, "_COMPACT_MIN_ROWS", 4)
    monkeypatch.setattr(cross_entropy, "_TRAINED_SOFTCAP_COMPACT_MIN_ROWS", 4)
    monkeypatch.setattr(cross_entropy, "_COMPACT_MIN_LOGITS", 16)
    monkeypatch.setattr(
        cross_entropy,
        "_fill_zero_or_nan",
        lambda t, s: t.fill_(0.0 if torch.isfinite(s).item() else float("nan")),
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "get_sync_debug_mode", lambda: 0)

    orig_zeros = torch.zeros
    orig_full = torch.full
    orig_empty = torch.empty
    for scale_val in (1.0, float("inf"), float("nan")):
        h = torch.randn(8, 6, dtype=torch.float32).as_subclass(_FakeCudaDeviceTensor).requires_grad_(True)
        w = torch.randn(8, 6, dtype=torch.float32).as_subclass(_FakeCudaDeviceTensor).requires_grad_(True)
        b = torch.randn(8, dtype=torch.float32).as_subclass(_FakeCudaDeviceTensor).requires_grad_(True)
        y = torch.full((8,), -100, dtype=torch.int64)
        monkeypatch.setattr(torch, "zeros", lambda *a, **kw: orig_zeros(*a, **{**kw, "device": "cpu"}))
        monkeypatch.setattr(torch, "full", lambda *a, **kw: orig_full(*a, **{**kw, "device": "cpu"}))
        monkeypatch.setattr(torch, "empty", lambda *a, **kw: orig_empty(*a, **{**kw, "device": "cpu"}))
        try:
            loss, acc, pred = cross_entropy._SyncFreeFusedLinearCrossEntropy.apply(
                h, w, y, b, -100, "mean", 30.0, None, True, True, 1.0, 8, None
            )
            assert loss.item() == 0.0 and acc.item() == 0.0 and (pred == -1).all()
            loss.backward(torch.tensor(scale_val, dtype=torch.float32))
        finally:
            monkeypatch.setattr(torch, "zeros", orig_zeros)
            monkeypatch.setattr(torch, "full", orig_full)
            monkeypatch.setattr(torch, "empty", orig_empty)
        for g in (h.grad, w.grad, b.grad):
            assert g is not None
            if torch.isfinite(torch.tensor(scale_val)):
                assert (g == 0.0).all()
            else:
                assert torch.isnan(g).all()


def test_flce_chunk_size_strictly_obeys_low_vram_budgets():
    """All FLCE budget tiers (128/256/512 MiB, 1/2/4 GiB) strictly obey their byte cap even at ``T=65536..131072``."""
    vocab, hidden, elem = 200064, 4608, 2
    assert cross_entropy._flce_chunk_size(0, hidden, vocab, elem) == 1
    for n_rows in (64, 21300, 32768, 42600, 65536, 131072):
        for budget in (
            cross_entropy._FLCE_FROZEN_HEAD_XXL_BUDGET_BYTES,
            cross_entropy._FLCE_MAX_VRAM_LOGITS_BUDGET_BYTES,
            cross_entropy._FLCE_XXL_VRAM_LOGITS_BUDGET_BYTES,
            cross_entropy._FLCE_FROZEN_HEAD_XL_BUDGET_BYTES,
            cross_entropy._FLCE_FROZEN_HEAD_LARGE_BUDGET_BYTES,
            cross_entropy._FLCE_FROZEN_HEAD_LOGITS_BUDGET_BYTES,
            cross_entropy._FLCE_LOGITS_BUDGET_BYTES,
            cross_entropy._FLCE_LOW_VRAM_BUDGET_BYTES,
            cross_entropy._FLCE_TIGHT_VRAM_BUDGET_BYTES,
        ):
            chunk = cross_entropy._flce_chunk_size(n_rows, hidden, vocab, elem, budget_bytes=budget)
            assert chunk > 0
            assert chunk * vocab * elem <= budget, f"n_rows={n_rows} budget={budget} chunk={chunk} exceeded cap"
    # 50%-compacted T=49,152 at 131k vocab (6.0 GiB) and Gemma4 T=16,384 at 262k vocab (8.0 GiB) fit in 1 chunk on B300.
    assert (
        cross_entropy._flce_chunk_size(
            24576, 4096, 131072, 2, budget_bytes=cross_entropy._FLCE_MAX_VRAM_LOGITS_BUDGET_BYTES
        )
        == 24576
    )
    assert (
        cross_entropy._flce_chunk_size(
            16384, 2816, 262144, 2, budget_bytes=cross_entropy._FLCE_MAX_VRAM_LOGITS_BUDGET_BYTES
        )
        == 16384
    )
    # Huge-vocab edge case where budget_rows < 128 must still stay strictly within budget.
    huge_chunk = cross_entropy._flce_chunk_size(
        4096, hidden, 1_000_000, elem, budget_bytes=cross_entropy._FLCE_TIGHT_VRAM_BUDGET_BYTES
    )
    assert 0 < huge_chunk * 1_000_000 * elem <= cross_entropy._FLCE_TIGHT_VRAM_BUDGET_BYTES
    # Plentiful-VRAM 1/2/4 GiB frozen-head tiers stay fast (2048+ rows at 1 GiB; full 8192 rows in 1 chunk at 4 GiB).
    assert (
        cross_entropy._flce_chunk_size(
            8192, hidden, vocab, elem, budget_bytes=cross_entropy._FLCE_FROZEN_HEAD_LOGITS_BUDGET_BYTES
        )
        >= 2048
    )
    assert (
        cross_entropy._flce_chunk_size(
            8192, hidden, vocab, elem, budget_bytes=cross_entropy._FLCE_FROZEN_HEAD_XL_BUDGET_BYTES
        )
        == 8192
    )


def test_flce_b300_trained_head_8gib_tier_and_frozen_head_8gib_preserved(monkeypatch):
    """B300 (>=220 GiB) trained-head FLCE promotes to 8 GiB at >=20 GiB free and steps down to 5 GiB at 12..20 GiB,
    while H200 (141 GiB) caps trained-head at 5 GiB and frozen-head retains 8 GiB on both."""

    class _FakeCudaTensor(torch.Tensor):
        @property
        def device(self):
            return torch.device("cuda", 0)

    seen_budgets: list[int] = []

    def _capture_chunk(*args, budget_bytes=cross_entropy._FLCE_LOGITS_BUDGET_BYTES, **kwargs):
        seen_budgets.append(budget_bytes)
        raise RuntimeError("stop-after-budget")

    monkeypatch.setattr(cross_entropy, "_flce_chunk_size", _capture_chunk)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "get_sync_debug_mode", lambda: 0)
    monkeypatch.setattr(cross_entropy, "_COMPACT_MIN_ROWS", 10**9)
    monkeypatch.setattr(cross_entropy, "_TRAINED_SOFTCAP_COMPACT_MIN_ROWS", 10**9)

    orig_empty = torch.empty
    orig_empty_like = torch.empty_like
    orig_full = torch.full
    orig_zeros = torch.zeros

    def _probe(
        total_gib: int,
        cached_free_gib: int,
        *,
        weight_requires_grad: bool,
        softcap: float | None = 30.0,
        reduction: str = "mean",
    ) -> int:
        seen_budgets.clear()
        cross_entropy._flce_budget_cache.clear()
        monkeypatch.setattr(cross_entropy, "_device_total_memory", lambda _dev: total_gib * 1024**3)
        monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _dev=0: (total_gib - 20) * 1024**3)
        monkeypatch.setattr(
            torch.cuda, "memory_allocated", lambda _dev=0: (total_gib - 20 - cached_free_gib) * 1024**3
        )
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev=0: (0, total_gib * 1024**3))
        # Large active_rows x vocab_size (bf16) > 6 GiB so want_xxl is True when custom int64 CE is active.
        h = torch.empty((24576, 1), dtype=torch.bfloat16).as_subclass(_FakeCudaTensor).requires_grad_(True)
        w = (
            torch.empty((131072, 1), dtype=torch.bfloat16)
            .as_subclass(_FakeCudaTensor)
            .requires_grad_(weight_requires_grad)
        )
        y = torch.zeros((24576,), dtype=torch.int64)
        monkeypatch.setattr(torch, "empty", lambda *a, **kw: orig_empty(*a, **{**kw, "device": "cpu"}))
        monkeypatch.setattr(torch, "empty_like", lambda *a, **kw: orig_empty_like(*a, **{**kw, "device": "cpu"}))
        monkeypatch.setattr(torch, "full", lambda *a, **kw: orig_full(*a, **{**kw, "device": "cpu"}))
        monkeypatch.setattr(torch, "zeros", lambda *a, **kw: orig_zeros(*a, **{**kw, "device": "cpu"}))
        try:
            with pytest.raises(RuntimeError, match="stop-after-budget"):
                cross_entropy._SyncFreeFusedLinearCrossEntropy.apply(
                    h, w, y, None, -100, reduction, softcap, None, False, False, 1.0, None, None
                )
        finally:
            monkeypatch.setattr(torch, "empty", orig_empty)
            monkeypatch.setattr(torch, "empty_like", orig_empty_like)
            monkeypatch.setattr(torch, "full", orig_full)
            monkeypatch.setattr(torch, "zeros", orig_zeros)
        assert len(seen_budgets) == 1
        return seen_budgets[0]

    assert _probe(268, 30, weight_requires_grad=True) == cross_entropy._FLCE_MAX_VRAM_LOGITS_BUDGET_BYTES
    assert _probe(268, 22, weight_requires_grad=True) == cross_entropy._FLCE_MAX_VRAM_LOGITS_BUDGET_BYTES
    assert _probe(268, 16, weight_requires_grad=True) == cross_entropy._FLCE_XXL_VRAM_LOGITS_BUDGET_BYTES
    assert _probe(141, 16, weight_requires_grad=True) == cross_entropy._FLCE_XXL_VRAM_LOGITS_BUDGET_BYTES
    assert _probe(141, 30, weight_requires_grad=False) == cross_entropy._FLCE_FROZEN_HEAD_XXL_BUDGET_BYTES
    assert _probe(268, 30, weight_requires_grad=False) == cross_entropy._FLCE_FROZEN_HEAD_XXL_BUDGET_BYTES
    # Upstream int32 Liger CE (use_custom_ce=False: softcap=None, sum reduction) stays capped at 2 GiB even on B300.
    assert (
        _probe(268, 30, weight_requires_grad=True, softcap=None, reduction="sum")
        == cross_entropy._FLCE_XL_VRAM_LOGITS_BUDGET_BYTES
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
