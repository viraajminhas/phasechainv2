"""Per-step error attribution metrics for AuscultPRM.

Two questions answered here:

  1. Did the PRM correctly identify when each step failed?
     (per-step precision/recall/accuracy treating step-label=1 as positive)

  2. Among samples where the PRM triggered abstention, did it pick the
     correct step as the source of failure?
     (predicted-vs-actual first-failing-step confusion matrix)

Inputs are (PRM scores, step labels) as produced by build_step_labels.py:
    prm_scores  : [N, 4]   in [0, 1]
    step_labels : dict with 'step1'..'step4', each [N] in {0, 1}.
                  step_label=1 means "this step's output was correct" per
                  programmatic / dataset-GT supervision.
"""

from __future__ import annotations
from typing import Dict

import torch


def _binary_metrics(positive_pred: torch.Tensor, positive_true: torch.Tensor) -> Dict:
    """Binary classification metrics where 'positive' = step is correct."""
    tp = (positive_pred & positive_true).sum().item()
    fp = (positive_pred & ~positive_true).sum().item()
    tn = (~positive_pred & ~positive_true).sum().item()
    fn = (~positive_pred & positive_true).sum().item()
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    accuracy = (tp + tn) / max(tp + fp + tn + fn, 1)
    return {
        'precision': precision, 'recall': recall, 'accuracy': accuracy,
        'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn,
    }


def per_step_prm_metrics(
    prm_scores: torch.Tensor,
    step_labels: Dict[str, torch.Tensor],
    tau: float = 0.6,
) -> Dict[str, Dict]:
    """Per-step PRM accuracy/precision/recall using threshold tau.

    For each of the 4 steps, treats:
      positive predicted = PRM score >= tau ('PRM says correct')
      positive true      = step label == 1   ('step actually correct')
    """
    if not torch.is_tensor(prm_scores):
        prm_scores = torch.as_tensor(prm_scores)
    out = {}
    for i, key in enumerate(('step1', 'step2', 'step3', 'step4')):
        labels = step_labels[key]
        if not torch.is_tensor(labels):
            labels = torch.as_tensor(labels)
        prm_says_correct = prm_scores[:, i] >= tau
        actually_correct = labels.bool()
        out[key] = _binary_metrics(prm_says_correct, actually_correct)
    return out


def first_failing_step(step_labels: Dict[str, torch.Tensor]) -> torch.Tensor:
    """Return [N] long: index of the first step (0..3) where label==0, or 4 if none failed."""
    keys = ('step1', 'step2', 'step3', 'step4')
    N = len(step_labels[keys[0]])
    actual = torch.full((N,), 4, dtype=torch.long)
    for i, k in enumerate(keys):
        labels = step_labels[k]
        if not torch.is_tensor(labels):
            labels = torch.as_tensor(labels)
        not_yet_failed = actual == 4
        failed_now = labels == 0
        actual = torch.where(not_yet_failed & failed_now, torch.full_like(actual, i), actual)
    return actual


def first_below_threshold_step(prm_scores: torch.Tensor, tau: float = 0.6) -> torch.Tensor:
    """[N] long: first step with PRM < tau (0..3), or 4 if none below."""
    below = prm_scores < tau
    has_below = below.any(dim=1)
    first = below.long().argmax(dim=1)
    return torch.where(has_below, first, torch.full_like(first, 4))


def attribution_confusion_matrix(
    prm_scores: torch.Tensor,
    step_labels: Dict[str, torch.Tensor],
    tau: float = 0.6,
) -> torch.Tensor:
    """[5, 5] long. Rows = step PRM flagged (0..3) or 4 (no abstention).
    Cols = step that actually failed first (0..3) or 4 (no failure).

    Diagonal entries (i, i) for i in {0..3} are 'correct attributions'
    (PRM caught the step that actually failed). Off-diagonal entries
    quantify which kinds of mis-attribution happen.
    """
    if not torch.is_tensor(prm_scores):
        prm_scores = torch.as_tensor(prm_scores)
    pred_step = first_below_threshold_step(prm_scores, tau=tau)
    actual_step = first_failing_step(step_labels)
    cm = torch.zeros(5, 5, dtype=torch.long)
    flat = actual_step * 5 + pred_step
    counts = torch.bincount(flat, minlength=25).reshape(5, 5)
    # actual=row, predicted=col -> match how attribution_confusion_matrix is described
    return counts.T   # transpose so rows = predicted step, cols = actual step


def attribution_summary(cm: torch.Tensor) -> Dict:
    """Top-line stats from the [5, 5] confusion matrix."""
    diag_correct = sum(cm[i, i].item() for i in range(4))     # correct attributions over 4 step classes
    actual_failures = cm[:, :4].sum().item()                  # cols 0-3 sum = total chains where some step failed
    pred_abstentions = cm[:4, :].sum().item()                 # rows 0-3 sum = total abstentions PRM made
    correct_no_abstain = cm[4, 4].item()                      # PRM correctly let pristine chains through
    fp_abstentions = cm[:4, 4].sum().item()                   # abstained but nothing actually failed
    fn_passes = cm[4, :4].sum().item()                        # passed but something actually failed
    return {
        'attribution_accuracy_among_failures': diag_correct / max(actual_failures, 1),
        'no_abstain_precision': correct_no_abstain / max(cm[4].sum().item(), 1),
        'false_positive_abstentions': fp_abstentions,
        'false_negative_passes': fn_passes,
        'total': cm.sum().item(),
    }
