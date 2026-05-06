"""PhysioNet/CinC Challenge 2022 (CirCor) scoring.

Murmur class indices: 0=Absent, 1=Present, 2=Unknown.
Class weights for the official metric: Absent=1, Present=5, Unknown=3.

The PhysioNet 2022 weighted accuracy is

    weighted_acc = sum_i w_i * c_ii  /  sum_i w_i * sum_j c_ij

i.e. weighted recall (each class weighted by its clinical importance).
The challenge's full cost metric also penalizes false negatives by an
additional outcome cost; we report a simplified version (`outcome_cost_simple`)
that is sufficient for paper-level comparisons against the top-3 leaderboard
entries.

Top-3 PhysioNet 2022 weighted-accuracies (test set): ~0.776 / 0.748 / 0.736.
"""

from __future__ import annotations
from typing import Dict, Sequence, Union

import numpy as np
import torch

ArrayLike = Union[torch.Tensor, np.ndarray, Sequence[int]]

CIRCOR_CLASS_WEIGHTS = torch.tensor([1.0, 5.0, 3.0])  # Absent, Present, Unknown


def _to_long_tensor(x: ArrayLike) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.long().cpu()
    return torch.as_tensor(x, dtype=torch.long)


def _confusion_matrix(predictions, targets, n_classes=3) -> torch.Tensor:
    p = _to_long_tensor(predictions)
    t = _to_long_tensor(targets)
    valid = (p >= 0) & (p < n_classes) & (t >= 0) & (t < n_classes)
    p, t = p[valid], t[valid]
    flat = t * n_classes + p
    return torch.bincount(flat, minlength=n_classes * n_classes).reshape(n_classes, n_classes)


def circor_murmur_score(predictions: ArrayLike, targets: ArrayLike) -> Dict:
    """Weighted murmur recall with PhysioNet 2022 class weights [1, 5, 3]."""
    cm = _confusion_matrix(predictions, targets, n_classes=3).float()
    weights = CIRCOR_CLASS_WEIGHTS

    correct = cm.diag()                         # [3]
    totals = cm.sum(dim=1)                      # [3]

    weighted_correct = (weights * correct).sum().item()
    weighted_total = (weights * totals).sum().item()
    weighted_acc = weighted_correct / max(weighted_total, 1.0)

    per_class_recall = [
        (correct[i].item() / totals[i].item()) if totals[i].item() > 0 else 0.0
        for i in range(3)
    ]
    plain_acc = correct.sum().item() / max(cm.sum().item(), 1.0)

    return {
        'weighted_accuracy': weighted_acc,
        'accuracy':          plain_acc,
        'recall_absent':     per_class_recall[0],
        'recall_present':    per_class_recall[1],
        'recall_unknown':    per_class_recall[2],
        'confusion_matrix':  cm.long().tolist(),
    }


def outcome_cost_simple(
    predictions: ArrayLike,
    targets: ArrayLike,
    cost_fn: float = 5.0,
    cost_fp: float = 1.0,
    cost_unknown_as_present: float = 0.5,
) -> float:
    """Simplified PhysioNet 2022 outcome cost (false-negative-heavy).

    A clinically usable proxy: missing a Present murmur (FN) is more costly
    than over-calling a murmur (FP). Unknown -> Present is partial cost.
    """
    p = _to_long_tensor(predictions)
    t = _to_long_tensor(targets)
    cost = 0.0
    for pi, ti in zip(p.tolist(), t.tolist()):
        if pi == ti:
            continue
        if ti == 1 and pi != 1:                       # missed Present
            cost += cost_fn
        elif ti != 1 and pi == 1:                     # false-positive Present
            cost += cost_fp
        elif ti == 2 and pi == 1:                     # Unknown predicted Present
            cost += cost_unknown_as_present
    return cost / max(len(p), 1)
