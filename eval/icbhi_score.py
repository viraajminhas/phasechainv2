"""Official ICBHI 2017 challenge score.

The cycle-level 4-class task uses labels {0=normal, 1=crackle, 2=wheeze, 3=both}.
Standard scoring (Rocha et al., 2017):

    Specificity (Sp) = c_00 / sum(c_0j)
    Sensitivity (Se) = (c_11 + c_22 + c_33) / sum_{i in {1,2,3}, j} c_ij
    ICBHI score      = (Sp + Se) / 2

i.e. Sp is recall of normal, Se is the strict 4-class diagonal recall over
the three abnormal classes.

Range [0, 1], higher is better. Patch-Mix CL (Interspeech 2023) reports ~63.6,
BTS (Interspeech 2024) reports ~64.5, LungAdapter (Interspeech 2024) ~64.7.
"""

from __future__ import annotations
from typing import Dict, Sequence, Union

import numpy as np
import torch

ArrayLike = Union[torch.Tensor, np.ndarray, Sequence[int]]


def _to_long_tensor(x: ArrayLike) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.long().cpu()
    return torch.as_tensor(x, dtype=torch.long)


def confusion_matrix(predictions: ArrayLike, targets: ArrayLike, n_classes: int = 4) -> torch.Tensor:
    """[n_classes, n_classes] long. cm[i, j] = count of true=i, pred=j."""
    p = _to_long_tensor(predictions)
    t = _to_long_tensor(targets)
    cm = torch.zeros(n_classes, n_classes, dtype=torch.long)
    valid = (p >= 0) & (p < n_classes) & (t >= 0) & (t < n_classes)
    p, t = p[valid], t[valid]
    flat = t * n_classes + p
    cm = torch.bincount(flat, minlength=n_classes * n_classes).reshape(n_classes, n_classes)
    return cm


def icbhi_score(predictions: ArrayLike, targets: ArrayLike) -> Dict:
    """Official ICBHI 4-class cycle score.

    Returns dict with icbhi_score, sensitivity, specificity, confusion_matrix,
    and per-class recall.
    """
    cm = confusion_matrix(predictions, targets, n_classes=4)
    cm_f = cm.float()

    n_normal = cm_f[0].sum().item()
    sp = (cm_f[0, 0].item() / n_normal) if n_normal > 0 else 0.0

    abnormal_correct = (cm_f[1, 1] + cm_f[2, 2] + cm_f[3, 3]).item()
    abnormal_total = (cm_f[1].sum() + cm_f[2].sum() + cm_f[3].sum()).item()
    se = (abnormal_correct / abnormal_total) if abnormal_total > 0 else 0.0

    per_class_recall = [
        (cm_f[i, i].item() / cm_f[i].sum().item()) if cm_f[i].sum() > 0 else 0.0
        for i in range(4)
    ]

    return {
        'icbhi_score':      (sp + se) / 2,
        'sensitivity':      se,
        'specificity':      sp,
        'per_class_recall': per_class_recall,
        'confusion_matrix': cm.tolist(),
    }


def diagnosis_accuracy(predictions: ArrayLike, targets: ArrayLike, n_classes: int = 8) -> Dict:
    """Recording-level 8-class disease accuracy (the secondary ICBHI task)."""
    cm = confusion_matrix(predictions, targets, n_classes=n_classes)
    cm_f = cm.float()
    n = cm.sum().item()
    acc = cm_f.diag().sum().item() / max(n, 1)
    per_class_recall = [
        (cm_f[i, i].item() / cm_f[i].sum().item()) if cm_f[i].sum() > 0 else 0.0
        for i in range(n_classes)
    ]
    return {
        'accuracy':         acc,
        'macro_recall':     float(np.mean(per_class_recall)),
        'per_class_recall': per_class_recall,
        'confusion_matrix': cm.tolist(),
    }
