"""Bootstrap confidence intervals for all paper metrics.

Resamples the test set with replacement N times and reports 2.5/97.5
percentiles for each scalar metric. Adds reviewer-grade rigor with
~30 lines of code.

Usage from eval.run_eval:
    from eval.bootstrap import bootstrap_metric, bootstrap_dict_metric
    ci = bootstrap_metric(icbhi_score, preds, targets, key='icbhi_score')
"""

from __future__ import annotations
from typing import Any, Callable, Dict, Iterable, Tuple

import numpy as np
import torch


def _to_numpy(x):
    if torch.is_tensor(x):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def bootstrap_indices(n: int, n_boot: int = 1000, seed: int = 42) -> np.ndarray:
    """[n_boot, n] integer array of resampled indices (with replacement)."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, n, size=(n_boot, n))


def bootstrap_metric(
    metric_fn: Callable,
    predictions,
    targets,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
    key: str = None,
    **metric_kwargs,
) -> Dict[str, float]:
    """Bootstrap CI for one scalar metric.

    Args
    ----
    metric_fn      : callable(predictions, targets, **kw) -> scalar OR dict
    predictions    : [n] array/tensor
    targets        : [n] array/tensor
    n_boot         : number of bootstrap resamples
    alpha          : 1 - confidence (0.05 -> 95% CI)
    key            : if metric_fn returns a dict, extract this key
    metric_kwargs  : passed through to metric_fn

    Returns dict with 'mean', 'lo', 'hi', 'std', 'n_boot'.
    """
    p = _to_numpy(predictions)
    t = _to_numpy(targets)
    n = len(p)
    if n == 0:
        return {'mean': float('nan'), 'lo': float('nan'), 'hi': float('nan'),
                'std': float('nan'), 'n_boot': 0}

    idx = bootstrap_indices(n, n_boot=n_boot, seed=seed)
    samples = []
    for boot_idx in idx:
        result = metric_fn(p[boot_idx], t[boot_idx], **metric_kwargs)
        val = result[key] if (key is not None and isinstance(result, dict)) else result
        samples.append(float(val))
    samples = np.asarray(samples, dtype=np.float64)

    return {
        'mean':   float(samples.mean()),
        'lo':     float(np.percentile(samples, 100 * alpha / 2)),
        'hi':     float(np.percentile(samples, 100 * (1 - alpha / 2))),
        'std':    float(samples.std()),
        'n_boot': int(n_boot),
    }


def bootstrap_dict_metric(
    metric_fn: Callable,
    predictions,
    targets,
    keys: Iterable[str],
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
    **metric_kwargs,
) -> Dict[str, Dict[str, float]]:
    """Bootstrap CI for a metric_fn that returns a dict, computing CIs for several keys at once."""
    p = _to_numpy(predictions)
    t = _to_numpy(targets)
    n = len(p)
    idx = bootstrap_indices(n, n_boot=n_boot, seed=seed)

    samples = {k: [] for k in keys}
    for boot_idx in idx:
        result = metric_fn(p[boot_idx], t[boot_idx], **metric_kwargs)
        for k in keys:
            samples[k].append(float(result.get(k, float('nan'))))

    out = {}
    for k, vals in samples.items():
        a = np.asarray(vals, dtype=np.float64)
        out[k] = {
            'mean':   float(a.mean()),
            'lo':     float(np.percentile(a, 100 * alpha / 2)),
            'hi':     float(np.percentile(a, 100 * (1 - alpha / 2))),
            'std':    float(a.std()),
            'n_boot': int(n_boot),
        }
    return out


def fmt_ci(ci: Dict[str, float], digits: int = 3) -> str:
    """Pretty-print a CI dict like 'mean (lo, hi)'."""
    return f"{ci['mean']:.{digits}f} ({ci['lo']:.{digits}f}, {ci['hi']:.{digits}f})"
