#!/usr/bin/env python
"""Fused no-grad logits accuracy and entropy kernel: eager and Triton-interpreted parity against TRL's
``entropy_from_logits`` + ``torch.argmax``, non-contiguous slices, tie-breaking, and ignored-row skipping."""

import pytest
import torch
from trl.trainer.utils import entropy_from_logits

from halo.kernels.logits_metrics import logits_accuracy_and_entropy
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from tests.common.repo import probe_findings

_MARKER = "LOGITS_METRICS_MISMATCHES:"
_TRITON_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import math
import torch
from trl.trainer.utils import entropy_from_logits
from halo.kernels import logits_metrics
from halo.kernels.logits_metrics import _triton_logits_accuracy_and_entropy
from halo.kernels.logprobs import LABEL_IGNORE_INDEX

# Force small tile width so multi-tile online logsumexp and cross-tile argmax ties are exercised on small vocabs.
logits_metrics._MAX_BLOCK_V = 64
logits_metrics._MIN_BLOCK_V = 64

findings = []

def check_case(name, logits, labels, ref_logits=None):
    correct, ent_sum, tokens = _triton_logits_accuracy_and_entropy(logits, labels, LABEL_IGNORE_INDEX)
    src = logits if ref_logits is None else ref_logits
    mask = labels != LABEL_IGNORE_INDEX
    exp_tokens = int(mask.sum().item())
    if int(tokens.item()) != exp_tokens:
        findings.append(f"{{name}}: tokens {{tokens.item()}} != {{exp_tokens}}")
        return
    if exp_tokens == 0:
        if int(correct.item()) != 0 or float(ent_sum.item()) != 0.0:
            findings.append(f"{{name}}: non-zero output on empty mask")
        return
    exp_correct = int(((src.argmax(dim=-1) == labels) & mask).sum().item())
    # Compute reference entropy only on valid rows so NaN in ignored rows does not poison the oracle.
    valid_src = src[mask].float()
    exp_ent = float(entropy_from_logits(valid_src).sum().item())
    if int(correct.item()) != exp_correct:
        findings.append(f"{{name}}: correct {{correct.item()}} != {{exp_correct}}")
    if not math.isclose(float(ent_sum.item()), exp_ent, rel_tol=1e-4, abs_tol=1e-4):
        findings.append(f"{{name}}: entropy {{ent_sum.item():.6f}} != {{exp_ent:.6f}}")

gen = torch.Generator().manual_seed(42)

# 1. Multi-tile 3-D sliced non-contiguous views across dtypes, with NaN placed in ignored rows to prove early-exit.
for dtype in (torch.float32, torch.bfloat16, torch.float16):
    full_logits = torch.randn(2, 7, 197, generator=gen).to(dtype)
    full_labels = torch.randint(0, 197, (2, 7), generator=gen)
    full_labels[0, 1:4] = LABEL_IGNORE_INDEX
    full_labels[1, 5:] = LABEL_IGNORE_INDEX
    # Poison ignored shifted positions with NaN; skipping them must leave output finite and exact.
    shift_logits = full_logits[:, 1:-1, :]
    shift_labels = full_labels[:, 2:]
    ref_logits = shift_logits.clone()
    shift_logits_poisoned = full_logits.clone()
    shift_logits_poisoned[:, 1:-1, :][shift_labels == LABEL_IGNORE_INDEX] = float("nan")
    check_case(f"sliced_{{dtype}}", shift_logits_poisoned[:, 1:-1, :], shift_labels, ref_logits=ref_logits)

# 2. Exact argmax ties within tile 0 and across tile boundary (index 63 vs index 64 vs index 130).
tie_logits = torch.full((3, 192), -5.0, dtype=torch.float32)
tie_logits[0, 10] = 3.0
tie_logits[0, 11] = 3.0  # within-tile tie -> must pick 10
tie_logits[1, 63] = 4.0
tie_logits[1, 64] = 4.0  # cross-tile tie -> must pick 63
tie_logits[2, 130] = 5.0
tie_logits[2, 10] = 5.0  # cross-tile tie -> must pick 10
tie_labels = torch.tensor([10, 63, 10], dtype=torch.long)
check_case("ties", tie_logits, tie_labels)

# 3. Large logit offset (+1e4) stability + -inf masked vocab entries.
shifted = torch.randn(2, 4, 150, generator=gen) + 1e4
shifted[:, :, 0] = float("-inf")
shifted[:, :, 149] = float("-inf")
shifted_labels = torch.randint(1, 149, (2, 4), generator=gen)
# Replace -inf with a very negative finite number for TRL's softmax*logits (which turns 0 * -inf into NaN).
ref_shifted = shifted.clone()
ref_shifted[ref_shifted == float("-inf")] = -1e9
check_case("large_offset_neg_inf", shifted, shifted_labels, ref_logits=ref_shifted)

# 4. All-ignored labels.
all_ign = torch.full((2, 3), LABEL_IGNORE_INDEX, dtype=torch.long)
check_case("all_ignored", torch.full((2, 3, 130), float("nan")), all_ign)

# 5. NaN in a supervised row must propagate rather than silently zero out.
nan_logits = torch.zeros(1, 2, 130)
nan_logits[0, 1, 70] = float("nan")
nan_labels = torch.tensor([[LABEL_IGNORE_INDEX, 5]])
_, nan_ent, nan_tok = _triton_logits_accuracy_and_entropy(nan_logits, nan_labels, LABEL_IGNORE_INDEX)
if int(nan_tok.item()) != 1 or not math.isnan(float(nan_ent.item())):
    findings.append(f"nan_propagation: ent={{nan_ent.item()}} tok={{nan_tok.item()}}")

# 6. Exercise the short-seq split-V combine path (ties across chunks + ignored rows + NaN propagation).
logits_metrics._SPLIT_V_MIN_VOCAB = 128
check_case("split_v_ties", tie_logits, tie_labels)
check_case("split_v_large_offset", shifted, shifted_labels, ref_logits=ref_shifted)
_, nan_ent_sv, nan_tok_sv = _triton_logits_accuracy_and_entropy(nan_logits, nan_labels, LABEL_IGNORE_INDEX)
if int(nan_tok_sv.item()) != 1 or not math.isnan(float(nan_ent_sv.item())):
    findings.append(f"split_v_nan_propagation: ent={{nan_ent_sv.item()}} tok={{nan_tok_sv.item()}}")

print({_MARKER!r} + "|".join(findings))
"""


def test_eager_matches_trl_on_non_contiguous_slice_and_skips_ignored_rows():
    gen = torch.Generator().manual_seed(7)
    full_logits = torch.randn(2, 6, 48, generator=gen)
    full_labels = torch.randint(0, 48, (2, 6), generator=gen)
    full_labels[0, 2:4] = LABEL_IGNORE_INDEX

    shift_logits = full_logits[:, :-1, :]
    shift_labels = full_labels[:, 1:]
    assert not shift_logits.is_contiguous()

    # Poison ignored positions with NaN to verify ignored rows are skipped.
    poisoned = full_logits.clone()
    poisoned[:, :-1, :][shift_labels == LABEL_IGNORE_INDEX] = float("nan")

    correct, entropy_sum, tokens = logits_accuracy_and_entropy(poisoned[:, :-1, :], shift_labels)

    mask = shift_labels != LABEL_IGNORE_INDEX
    expected_tokens = int(mask.sum().item())
    expected_correct = int(((shift_logits.argmax(dim=-1) == shift_labels) & mask).sum().item())
    expected_entropy = float(entropy_from_logits(shift_logits[mask]).sum().item())

    assert int(tokens.item()) == expected_tokens
    assert int(correct.item()) == expected_correct
    assert float(entropy_sum.item()) == pytest.approx(expected_entropy, rel=1e-6)


def test_empty_and_all_ignored_return_zeros():
    empty_logits = torch.empty(2, 0, 32)
    empty_labels = torch.empty(2, 0, dtype=torch.long)
    correct, entropy_sum, tokens = logits_accuracy_and_entropy(empty_logits, empty_labels)
    assert (correct.item(), entropy_sum.item(), tokens.item()) == (0, 0.0, 0)

    all_ignored = torch.full((2, 4), LABEL_IGNORE_INDEX, dtype=torch.long)
    correct, entropy_sum, tokens = logits_accuracy_and_entropy(torch.randn(2, 4, 32), all_ignored)
    assert (correct.item(), entropy_sum.item(), tokens.item()) == (0, 0.0, 0)


def test_rejects_mismatched_shapes():
    with pytest.raises(ValueError, match="logits_accuracy_and_entropy"):
        logits_accuracy_and_entropy(torch.randn(2, 4, 16), torch.zeros(2, 3, dtype=torch.long))
    with pytest.raises(ValueError, match="logits_accuracy_and_entropy"):
        logits_accuracy_and_entropy(torch.randn(16), torch.zeros((), dtype=torch.long))


def test_triton_kernel_matches_oracle_interpreted():
    assert probe_findings(_TRITON_PROBE, _MARKER) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
