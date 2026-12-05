"""``liger_cross_entropy`` CPU fallback and sync-free CUDA dispatch guard (``halo/model_loading/liger/cross_entropy.py``)."""

import inspect
import os
import subprocess
import sys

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
        n_cols=48,
        valid_rows=8,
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


def test_softcap_scale_ce_reverse_pass_grad_and_padded_rows():
    """Reverse-order Pass 2 gradient (plain and logit-scaled) matches eager fp32 CE, and ``HAS_PAD_ROWS=True`` zeros
    rows ``>= valid_rows`` without touching ``loss_ptr`` / ``acc_ptr``."""
    script = r"""
import torch
import torch.nn.functional as F
from halo.model_loading.liger.cross_entropy import _softcap_scale_ce_kernel

torch.manual_seed(7)
n_total, n_valid, vocab = 8, 5, 50  # non-multiple of BLOCK_SIZE=16 to exercise masked reverse tiles too
for logit_scale in (1.0, 0.5):
    logits_full = torch.randn(n_total, vocab, dtype=torch.float32)
    targets = torch.randint(0, vocab, (n_valid,), dtype=torch.int64)
    # Reference on the n_valid real rows (kernel omits outer logit_scale on d_logits so caller folds it once).
    ref_x = logits_full[:n_valid].clone().requires_grad_(True)
    ref_loss = F.cross_entropy(ref_x * logit_scale, targets, reduction="none")
    ref_loss.sum().backward()
    ref_dlogits = ref_x.grad / logit_scale

    x = logits_full.clone()
    loss_1d = torch.full((n_valid,), -99.0, dtype=torch.float32)
    acc_1d = torch.full((n_valid,), -99.0, dtype=torch.float32)
    _softcap_scale_ce_kernel[(n_total,)](
        X_ptr=x,
        X_stride=vocab,
        Y_ptr=targets,
        Y_stride=1,
        loss_ptr=loss_1d,
        loss_stride=1,
        token_accuracy_ptr=acc_1d,
        token_accuracy_stride=1,
        predicted_tokens_ptr=targets,
        predicted_tokens_stride=0,
        n_cols=vocab,
        valid_rows=n_valid,
        ignore_index=-100,
        softcap=0.0,
        logit_scale=logit_scale,
        inv_softcap=0.0,
        HAS_SOFTCAP=False,
        HAS_LOGIT_SCALE=logit_scale != 1.0,
        NO_IGNORE=True,
        HAS_PAD_ROWS=True,
        EVEN_COLS=False,
        RETURN_TOKEN_ACCURACY=True,
        RETURN_PREDICTED_TOKENS=False,
        HAS_GRADIENTS=True,
        BLOCK_SIZE=16,
    )
    assert torch.allclose(loss_1d, ref_loss, atol=1e-5, rtol=1e-5), (logit_scale, (loss_1d - ref_loss).abs().max())
    assert torch.allclose(x[:n_valid], ref_dlogits, atol=1e-5, rtol=1e-5), (
        logit_scale,
        (x[:n_valid] - ref_dlogits).abs().max(),
    )
    assert torch.equal(x[n_valid:], torch.zeros_like(x[n_valid:])), f"padded rows not zeroed (scale={logit_scale})"
print("SOFTCAP_CE_PAD_GRAD_PASS")
"""
    env = {**os.environ, "TRITON_INTERPRET": "1"}
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "SOFTCAP_CE_PAD_GRAD_PASS" in proc.stdout


@pytest.mark.parametrize("capability", [90, 100, 103])
@pytest.mark.parametrize("has_softcap", [False, True], ids=["plain_16k", "softcap_8k"])
def test_softcap_scale_ce_block_has_zero_local_spills(capability, has_softcap):
    """Offline PTX compile confirms ``BLOCK_SIZE=16384/16w`` (plain) and ``8192/8w`` (softcap) have zero local-memory
    spills on SM90/100/103."""
    block_size = cross_entropy._SOFTCAP_CE_BLOCK_SIZE if has_softcap else cross_entropy._CE_BLOCK_SIZE
    num_warps = 8 if has_softcap else 16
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
            "n_cols": "i32",
            "valid_rows": "i32",
            "ignore_index": "i32",
            "softcap": "fp32",
            "logit_scale": "fp32",
            "inv_softcap": "fp32",
        },
        constexprs={
            "HAS_SOFTCAP": has_softcap,
            "HAS_LOGIT_SCALE": False,
            "NO_IGNORE": True,
            "HAS_PAD_ROWS": False,
            "EVEN_COLS": True,
            "RETURN_TOKEN_ACCURACY": True,
            "RETURN_PREDICTED_TOKENS": False,
            "HAS_GRADIENTS": True,
            "BLOCK_SIZE": block_size,
        },
    )
    compiled = triton.compile(src, target=GPUTarget("cuda", capability, 64), options={"num_warps": num_warps})
    ptx = compiled.asm["ptx"]
    assert ".local" not in ptx, f"SM{capability} _softcap_scale_ce_kernel (softcap={has_softcap}) spilled to .local"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
