"""Calibration metrics: Expected Calibration Error (ECE) + Brier score.

These are the differentiating metrics for the BIBM paper. Even when raw
accuracy ties existing baselines, PhaseVerify's PRM-driven inference should
produce better-calibrated outputs (lower ECE, lower Brier) and a meaningfully
abstainable confidence signal (the coverage-accuracy curves in
inference/abstention.py).
"""

from __future__ import annotations
from typing import Dict, Sequence, Union

import numpy as np
import torch

ArrayLike = Union[torch.Tensor, np.ndarray]


def _ensure_tensor(x: ArrayLike, dtype) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.to(dtype).cpu()
    return torch.as_tensor(x, dtype=dtype)


def expected_calibration_error(
    probs: ArrayLike,
    targets: ArrayLike,
    n_bins: int = 15,
) -> Dict:
    """Multi-class Expected Calibration Error.

    Args
    ----
    probs   : [N, C] softmax probabilities
    targets : [N]    long
    n_bins  : number of equal-width confidence bins

    Returns dict with overall 'ece' plus per-bin diagnostics.
    """
    probs = _ensure_tensor(probs, torch.float32)
    targets = _ensure_tensor(targets, torch.long)
    confidences, predictions = probs.max(dim=1)
    accuracies = (predictions == targets).float()

    bin_edges = torch.linspace(0, 1, n_bins + 1)
    ece = 0.0
    bin_diags = []
    n = len(targets)
    for i in range(n_bins):
        lo, hi = bin_edges[i].item(), bin_edges[i + 1].item()
        in_bin = (confidences > lo) & (confidences <= hi) if i > 0 else (confidences <= hi)
        n_in = in_bin.sum().item()
        if n_in > 0:
            avg_conf = confidences[in_bin].mean().item()
            avg_acc = accuracies[in_bin].mean().item()
            ece += (n_in / n) * abs(avg_conf - avg_acc)
            bin_diags.append({
                'lo': lo, 'hi': hi, 'count': int(n_in),
                'avg_conf': avg_conf, 'avg_acc': avg_acc,
            })
        else:
            bin_diags.append({
                'lo': lo, 'hi': hi, 'count': 0,
                'avg_conf': float('nan'), 'avg_acc': float('nan'),
            })
    return {'ece': float(ece), 'bins': bin_diags}


def brier_score(probs: ArrayLike, targets: ArrayLike) -> float:
    """Multi-class Brier score: mean over examples of sum_c (p_c - y_c)^2."""
    probs = _ensure_tensor(probs, torch.float32)
    targets = _ensure_tensor(targets, torch.long)
    n_classes = probs.shape[1]
    one_hot = torch.zeros_like(probs)
    one_hot.scatter_(1, targets.unsqueeze(1), 1.0)
    return float(((probs - one_hot) ** 2).sum(dim=1).mean().item())


def temperature_scale_search(
    probs: ArrayLike,
    targets: ArrayLike,
    temperatures: Sequence[float] = None,
) -> Dict:
    """Find the temperature T that minimizes NLL on (probs, targets).

    Use post-hoc: convert probs back to logits via log(p), divide by T, softmax,
    and pick T that minimizes the negative log likelihood.
    Returns the best T plus its NLL and ECE.

    Note: this re-derives logits from the input probs (assumed pre-softmax /
    after-softmax is OK as long as we treat them as a fixed multinomial).
    """
    if temperatures is None:
        temperatures = np.concatenate([
            np.linspace(0.3, 1.0, 8),
            np.linspace(1.0, 3.0, 11),
            np.linspace(3.0, 10.0, 8),
        ]).tolist()

    probs = _ensure_tensor(probs, torch.float32).clamp(min=1e-9)
    targets = _ensure_tensor(targets, torch.long)
    log_probs = probs.log()                              # treat as "logits up to constant"

    best_T, best_nll = 1.0, float('inf')
    best_ece = None
    for T in temperatures:
        scaled = torch.softmax(log_probs / float(T), dim=1).clamp(min=1e-9)
        nll = -scaled.gather(1, targets.unsqueeze(1)).log().mean().item()
        if nll < best_nll:
            best_nll = nll
            best_T = float(T)
            best_ece = expected_calibration_error(scaled, targets)['ece']

    return {
        'temperature': best_T,
        'nll':         best_nll,
        'ece':         best_ece,
    }
