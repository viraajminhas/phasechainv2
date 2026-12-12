"""Metrics. Every confidence interval resamples PATIENTS, not recordings or cycles: recordings
from one patient are not independent (ICBHI has ~7 per patient), so recording-level
bootstraps are too narrow."""
from __future__ import annotations
import numpy as np
from sklearn.metrics import roc_auc_score


def auroc(y, s) -> float:
    y = np.asarray(y).astype(int); s = np.asarray(s, dtype=float)
    ok = np.isfinite(s)
    y, s = y[ok], s[ok]
    if len(y) == 0 or y.min() == y.max():
        return float('nan')
    return float(roc_auc_score(y, s))


def patient_groups(patients):
    patients = np.asarray(patients)
    uniq = np.unique(patients)
    return [np.flatnonzero(patients == p) for p in uniq]


def cluster_boot(groups, fn, n_boot: int = 2000, seed: int = 0):
    """fn(index_array) -> float or 1-D array. Returns array [n_boot, ...] of replicates."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        idx = np.concatenate([groups[g] for g in pick])
        out.append(fn(idx))
    return np.array(out, dtype=float)


def ci(reps, lo=2.5, hi=97.5):
    reps = np.asarray(reps, dtype=float)
    reps = reps[np.isfinite(reps)] if reps.ndim == 1 else reps
    if reps.size == 0:
        return (float('nan'), float('nan'))
    return (float(np.nanpercentile(reps, lo, axis=0)), float(np.nanpercentile(reps, hi, axis=0)))


def macro_recall(scores, y, defd):
    """Attribution on naturally failed recordings. scores [n,K] (higher = more trusted),
    y [n,K] bool (step correct), defd [n,K] bool. Uses recordings where every step is defined
    and at least one is wrong; blame = argmin score. For each step k: P(blame k | k wrong),
    averaged over steps with support. Any constant rule scores exactly 1/K."""
    scores, y, defd = np.asarray(scores, float), np.asarray(y, bool), np.asarray(defd, bool)
    use = defd.all(1) & (~y).any(1) & np.isfinite(scores).all(1)
    if use.sum() == 0:
        return float('nan'), [float('nan')] * y.shape[1], [0] * y.shape[1]
    s, wrong = scores[use], ~y[use]
    blame = s.argmin(1)
    rec, sup = [], []
    for k in range(y.shape[1]):
        m = wrong[:, k]
        sup.append(int(m.sum()))
        rec.append(float((blame[m] == k).mean()) if m.any() else float('nan'))
    return float(np.nanmean(rec)), rec, sup


def aurc(correct, conf):
    """Area under the risk-coverage curve (lower is better) and accuracy at 80% coverage."""
    correct, conf = np.asarray(correct, float), np.asarray(conf, float)
    order = np.argsort(-conf, kind='stable')
    c = correct[order]
    cum_acc = np.cumsum(c) / np.arange(1, len(c) + 1)
    risk = 1.0 - cum_acc
    k80 = max(int(round(0.8 * len(c))), 1)
    return float(risk.mean()), float(cum_acc[k80 - 1])
