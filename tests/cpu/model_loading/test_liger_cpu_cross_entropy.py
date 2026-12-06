"""``liger_cross_entropy`` CPU fallback and sync-free CUDA dispatch guard (``halo/model_loading/liger/cross_entropy.py``)."""

import inspect
import os
import subprocess
import sys
import types

import liger_kernel.transformers.model.gpt_oss as liger_gpt_oss_modeling
import pytest
import torch
import torch.nn.functional as F
from liger_kernel.transformers import functional as liger_functional
from liger_kernel.transformers.model import loss_utils as liger_loss_utils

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
        n_cols=48,
        valid_rows=8,
        n_rows=8,
        n_ctas=8,
        ignore_index=-100,
        softcap=0.0,
        logit_scale=1.0,
        inv_softcap=0.0,
        HAS_SOFTCAP=False,
        HAS_LOGIT_SCALE=False,
        NO_IGNORE=True,
        HAS_PAD_ROWS=False,
        EVEN_COLS=True,
        RETURN_TOKEN_ACCURACY=True,
        RETURN_PREDICTED_TOKENS=return_pred,
        HAS_GRADIENTS=False,
        BLOCK_SIZE=16,
    )
    assert torch.equal(acc_1d, expected), f"return_pred={return_pred}: {acc_1d.tolist()} != {expected.tolist()}"
print("SOFTCAP_CE_TIE_PASS")
"""
    env = {**os.environ, "TRITON_INTERPRET": "1"}
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "SOFTCAP_CE_TIE_PASS" in proc.stdout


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

    # Real upstream gpt_oss lce_forward (uses **kwargs for shift_labels) must be wrappable.
    wrapped_real = cross_entropy._wrap_upstream_lce_forward(liger_gpt_oss_modeling.lce_forward)
    assert wrapped_real is not liger_gpt_oss_modeling.lce_forward
    assert getattr(wrapped_real, cross_entropy._UPSTREAM_LCE_HOIST_ATTR, False) is True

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


def test_flce_budget_h200_xl_and_stepdown(monkeypatch):
    """141 GiB Hopper GPUs get 4 GiB FLCE logits at >= 20 GiB available (including 80% of allocator cached-free pool),
    2 GiB at >= 8 GiB, and step down cleanly when tight."""
    cross_entropy._device_total_memory.cache_clear()
    h200_total = 141 * 1024**3
    monkeypatch.setattr(cross_entropy, "_device_total_memory", lambda idx: h200_total)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda idx: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda idx: 0)
    cases = [
        (40 * 1024**3, cross_entropy._FLCE_XXL_VRAM_LOGITS_BUDGET_BYTES),
        (18 * 1024**3, cross_entropy._FLCE_XL_VRAM_LOGITS_BUDGET_BYTES),
        (10 * 1024**3, cross_entropy._FLCE_XL_VRAM_LOGITS_BUDGET_BYTES),
        (5 * 1024**3, cross_entropy._FLCE_LARGE_VRAM_LOGITS_BUDGET_BYTES),
        (2 * 1024**3, cross_entropy._FLCE_LOGITS_BUDGET_BYTES),
        (1024 * 1024**2, cross_entropy._FLCE_LOW_VRAM_BUDGET_BYTES),
        (512 * 1024**2, cross_entropy._FLCE_TIGHT_VRAM_BUDGET_BYTES),
    ]
    for free_bytes, expected in cases:
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda idx, f=free_bytes: (f, h200_total))
        assert cross_entropy._flce_logits_budget_bytes(0, weight_requires_grad=True) == expected

    # Step 2+ caching-allocator free pool prevents silent collapse when raw free_mem is low.
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda idx: (1024 * 1024**2, h200_total))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda idx: 120 * 1024**3)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda idx: 95 * 1024**3)
    assert cross_entropy._flce_logits_budget_bytes(0, weight_requires_grad=True) == (
        cross_entropy._FLCE_XXL_VRAM_LOGITS_BUDGET_BYTES
    )


def test_async_active_rows_resolve_and_scatter_ce_kernels():
    """``_AsyncActiveRows.resolve`` recycles its pinned count buffer; ``_scatter_valid_indices_kernel`` and the peeled
    reverse-Pass-2 ``_softcap_scale_ce_kernel`` match PyTorch references on even, uneven, and sub-block vocab sizes."""
    # _AsyncActiveRows resolve + pinned buffer pool recycling
    synced = []

    class _FakeEvent:
        def synchronize(self):
            synced.append(True)

    out_idx = torch.tensor([1, 3, 5, 0, 0], dtype=torch.int64)
    host_buf = torch.tensor(3, dtype=torch.int32)
    pool = cross_entropy._active_row_pinned_pool.setdefault(99, [])
    pool.clear()
    handle = cross_entropy._AsyncActiveRows(
        out_idx, host_buf, _FakeEvent(), 99, 5, torch.zeros(5, dtype=torch.int64), torch.zeros(5, dtype=torch.int32)
    )
    active, n_valid = handle.resolve()
    assert synced == [True] and n_valid == 3 and torch.equal(active, torch.tensor([1, 3, 5], dtype=torch.int64))
    assert handle.resolve() == (active, 3) and len(synced) == 1
    assert pool == [host_buf]
    pool.clear()

    # TRITON_INTERPRET parity for _scatter_valid_indices_kernel + peeled reverse-Pass-2 _softcap_scale_ce_kernel
    script = r"""
import torch
import torch.nn.functional as F
from halo.model_loading.liger.cross_entropy import (
    _scatter_or_zero_rows,
    _scatter_valid_indices_kernel,
    _softcap_scale_ce_kernel,
)

# 1. _scatter_valid_indices_kernel matches torch.nonzero and produces exact reverse row_map for _scatter_or_zero_rows.
targets = torch.tensor([-100, 3, -100, 0, 7, 9, -100, 1, -100, 2, 4, -100, 6, 8, -100, 5, 11, -100, 13], dtype=torch.int64)
cumsum = (targets != -100).to(torch.int32).cumsum(0)
out_idx = torch.full_like(targets, -999)
row_map = torch.full((targets.numel(),), -999, dtype=torch.int32)
_scatter_valid_indices_kernel[(3,)](targets, cumsum, out_idx, row_map, targets.numel(), -100, HAS_ROW_MAP=True, BLOCK_SIZE=8)
n_valid = int(cumsum[-1].item())
expected_idx = torch.nonzero(targets != -100, as_tuple=False).squeeze(-1)
assert n_valid == expected_idx.numel() and torch.equal(out_idx[:n_valid], expected_idx)

src = torch.randn(n_valid, 20, dtype=torch.float32)
for scale_val in (1.0, 0.25, float("nan")):
    scale = torch.tensor(scale_val, dtype=torch.float32)
    got = _scatter_or_zero_rows(src, row_map, scale)
    ref = torch.zeros(targets.numel(), 20, dtype=torch.float32)
    ref[expected_idx] = src
    ref = ref * scale
    if scale_val != scale_val:
        assert torch.isnan(got).all()
    else:
        assert torch.allclose(got, ref, atol=1e-6, rtol=1e-6)
# 2. Peeled Pass-1 + reverse Pass-2 _softcap_scale_ce_kernel on even (48), uneven (50), and sub-block (10) vocabs.
torch.manual_seed(42)
for n_cols, even_cols in ((48, True), (50, False), (10, False)):
    for logit_scale in (1.0, 0.5):
        logits = torch.randn(5, n_cols, dtype=torch.float32)
        y = torch.tensor([0, n_cols - 1, min(16, n_cols - 1), -100, n_cols // 2], dtype=torch.int64)
        ref_x = logits.clone().detach().requires_grad_(True)
        eff = ref_x * logit_scale
        ref_loss = F.cross_entropy(eff, y, ignore_index=-100, reduction="none")
        ref_loss.sum().backward()

        x = logits.clone()
        loss_1d = torch.empty(5, dtype=torch.float32)
        acc_1d = torch.empty(5, dtype=torch.float32)
        pred_1d = torch.empty(5, dtype=torch.int64)
        _softcap_scale_ce_kernel[(5,)](
            X_ptr=x,
            X_stride=n_cols,
            Y_ptr=y,
            Y_stride=1,
            loss_ptr=loss_1d,
            loss_stride=1,
            token_accuracy_ptr=acc_1d,
            token_accuracy_stride=1,
            predicted_tokens_ptr=pred_1d,
            predicted_tokens_stride=1,
            n_cols=n_cols,
            valid_rows=5,
            n_rows=5,
            n_ctas=5,
            ignore_index=-100,
            softcap=0.0,
            logit_scale=logit_scale,
            inv_softcap=0.0,
            HAS_SOFTCAP=False,
            HAS_LOGIT_SCALE=logit_scale != 1.0,
            NO_IGNORE=False,
            HAS_PAD_ROWS=False,
            EVEN_COLS=even_cols,
            RETURN_TOKEN_ACCURACY=True,
            RETURN_PREDICTED_TOKENS=False,
            HAS_GRADIENTS=True,
            BLOCK_SIZE=16,
        )
        assert torch.allclose(loss_1d, ref_loss.detach(), atol=1e-5, rtol=1e-5), (n_cols, logit_scale, loss_1d, ref_loss)
        # Kernel omits outer logit_scale from written d_logits (caller folds it into backward scalar scale).
        assert torch.allclose(x * logit_scale, ref_x.grad, atol=1e-5, rtol=1e-5), (
            n_cols,
            logit_scale,
            (x * logit_scale - ref_x.grad).abs().max(),
        )
        expected_acc = ((eff.detach().argmax(dim=-1) == y) & (y != -100)).to(torch.float32)
        assert torch.equal(acc_1d, expected_acc), (n_cols, logit_scale, acc_1d, expected_acc)
print("ROUND2A_FLCE_KERNELS_PASS")
"""
    env = {**os.environ, "TRITON_INTERPRET": "1"}
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "ROUND2A_FLCE_KERNELS_PASS" in proc.stdout


def test_softcap_scale_ce_persistent_grid_matches_reference():
    """Persistent grid (``n_ctas < n_rows``) processes all rows past ignored and pad rows with exact loss and grad."""
    script = r"""
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from halo.model_loading.liger import cross_entropy as ce_mod
from halo.model_loading.liger.cross_entropy import _softcap_scale_ce_kernel

# Triton's CPU interpreter has no stub for libdevice.tanh; supply an equivalent Triton-JIT tanh for CPU testing.
@triton.jit
def _interp_tanh(x):
    e2x = tl.exp(2.0 * x)
    return tl.where(x >= 0.0, (1.0 - tl.exp(-2.0 * x)) / (1.0 + tl.exp(-2.0 * x)), (e2x - 1.0) / (e2x + 1.0))

ce_mod._libdevice_tanh = _interp_tanh

torch.manual_seed(7)
n_cols = 50
n_rows = 7
valid_rows = 6
logits = torch.randn(n_rows, n_cols, dtype=torch.float32)
y = torch.tensor([-100, 3, 49, -100, 0, 17], dtype=torch.int64)
softcap = 30.0
logit_scale = 0.5

ref_x = logits[:valid_rows].clone().detach().requires_grad_(True)
eff = softcap * torch.tanh(ref_x * (logit_scale / softcap))
ref_loss = F.cross_entropy(eff, y, ignore_index=-100, reduction="none")
ref_loss.sum().backward()

x = logits.clone()
loss_1d = torch.empty(valid_rows, dtype=torch.float32)
acc_1d = torch.empty(valid_rows, dtype=torch.float32)
pred_1d = torch.empty(valid_rows, dtype=torch.int64)
_softcap_scale_ce_kernel[(2,)](
    X_ptr=x,
    X_stride=n_cols,
    Y_ptr=y,
    Y_stride=1,
    loss_ptr=loss_1d,
    loss_stride=1,
    token_accuracy_ptr=acc_1d,
    token_accuracy_stride=1,
    predicted_tokens_ptr=pred_1d,
    predicted_tokens_stride=1,
    n_cols=n_cols,
    valid_rows=valid_rows,
    n_rows=n_rows,
    n_ctas=2,
    ignore_index=-100,
    softcap=softcap,
    logit_scale=logit_scale,
    inv_softcap=logit_scale / softcap,
    HAS_SOFTCAP=True,
    HAS_LOGIT_SCALE=True,
    NO_IGNORE=False,
    HAS_PAD_ROWS=True,
    EVEN_COLS=False,
    RETURN_TOKEN_ACCURACY=True,
    RETURN_PREDICTED_TOKENS=False,
    HAS_GRADIENTS=True,
    BLOCK_SIZE=16,
    USE_FAST_TANH=False,
    PERSIST_GRID=True,
)
assert torch.allclose(loss_1d, ref_loss.detach(), atol=1e-5, rtol=1e-5), (loss_1d, ref_loss)
assert torch.allclose(x[:valid_rows] * logit_scale, ref_x.grad, atol=1e-5, rtol=1e-5), (
    (x[:valid_rows] * logit_scale - ref_x.grad).abs().max()
)
assert torch.equal(x[valid_rows:], torch.zeros_like(x[valid_rows:])), "pad row must be zeroed"
expected_acc = ((eff.detach().argmax(dim=-1) == y) & (y != -100)).to(torch.float32)
assert torch.equal(acc_1d, expected_acc), (acc_1d, expected_acc)
print("PERSIST_SOFTCAP_CE_PASS")
"""
    env = {**os.environ, "TRITON_INTERPRET": "1"}
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "PERSIST_SOFTCAP_CE_PASS" in proc.stdout


def test_softcap_scale_ce_folded_grad_scale_and_loss_divisor(monkeypatch):
    """Folding ``logit_scale / denom`` into Pass 2 via ``HAS_GRAD_SCALE`` (both scalar and 0-D tensor pointer, plus
    ``grad_scale=0.0``) matches exact PyTorch gradients, and ``LigerForCausalLMLoss`` forwards ``_loss_divisor`` once."""
    script = r"""
import torch
import torch.nn.functional as F
from halo.model_loading.liger.cross_entropy import _softcap_scale_ce_kernel

torch.manual_seed(7)
for n_cols, even_cols in ((48, True), (50, False)):
    for gs_val, use_ptr in ((1.0 / 64.0, False), (1.0 / 32.0, True), (0.0, False)):
        logits = torch.randn(5, n_cols, dtype=torch.float32)
        y = torch.tensor([0, n_cols - 1, 17, -100, n_cols // 2], dtype=torch.int64)
        ref_x = logits.clone().detach().requires_grad_(True)
        ref_loss = F.cross_entropy(ref_x, y, ignore_index=-100, reduction="none")
        (ref_loss.sum() * gs_val).backward()

        x = logits.clone()
        loss_1d = torch.empty(5, dtype=torch.float32)
        acc_1d = torch.empty(5, dtype=torch.float32)
        pred_1d = torch.empty(5, dtype=torch.int64)
        gs_t = torch.tensor(gs_val, dtype=torch.float32)
        _softcap_scale_ce_kernel[(5,)](
            X_ptr=x,
            X_stride=n_cols,
            Y_ptr=y,
            Y_stride=1,
            loss_ptr=loss_1d,
            loss_stride=1,
            token_accuracy_ptr=acc_1d,
            token_accuracy_stride=1,
            predicted_tokens_ptr=pred_1d,
            predicted_tokens_stride=1,
            n_cols=n_cols,
            valid_rows=5,
            n_rows=5,
            n_ctas=5,
            ignore_index=-100,
            softcap=0.0,
            logit_scale=1.0,
            inv_softcap=0.0,
            grad_scale_ptr=gs_t if use_ptr else loss_1d,
            grad_scale=gs_val,
            HAS_SOFTCAP=False,
            HAS_LOGIT_SCALE=False,
            NO_IGNORE=False,
            HAS_PAD_ROWS=False,
            EVEN_COLS=even_cols,
            RETURN_TOKEN_ACCURACY=False,
            RETURN_PREDICTED_TOKENS=False,
            HAS_GRADIENTS=True,
            BLOCK_SIZE=16,
            HAS_GRAD_SCALE=True,
            HAS_GRAD_SCALE_PTR=use_ptr,
        )
        assert torch.allclose(loss_1d, ref_loss.detach(), atol=1e-5, rtol=1e-5)
        assert torch.allclose(x, ref_x.grad, atol=1e-5, rtol=1e-5), (
            n_cols, gs_val, use_ptr, (x - ref_x.grad).abs().max()
        )
print("FOLDED_GRAD_SCALE_PASS")
"""
    env = {**os.environ, "TRITON_INTERPRET": "1"}
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "FOLDED_GRAD_SCALE_PASS" in proc.stdout

    # Fallback path divides exactly once when LigerForCausalLMLoss passes num_items_in_batch -> _loss_divisor.
    monkeypatch.setattr(cross_entropy, "_UPSTREAM_FLCE", lambda *a, **k: torch.tensor(32.0))
    hidden = torch.randn(1, 4, 8)
    weight = torch.randn(16, 8)
    labels = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    out_loss = cross_entropy.LigerForCausalLMLoss(hidden, weight, labels, hidden_size=8, num_items_in_batch=8)
    assert out_loss.item() == pytest.approx(4.0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
