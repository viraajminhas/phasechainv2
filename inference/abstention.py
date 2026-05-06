"""Step-level abstention from PRM scores + coverage-accuracy curves.

Two policies:
  - first-below-threshold: abstain at the *first* step whose PRM score is < tau,
    consistent with the PhaseChain framing where each step depends on the
    previous one. The 'abstain_step' tells you *where* the chain broke.
  - chain-level: a chain is "kept" iff every step's PRM score >= tau,
    equivalent to using the *minimum* per-step score as a chain confidence.

For the BIBM coverage-vs-accuracy table we sweep tau and report the
chain-level fraction kept (coverage) and accuracy of the kept fraction.
"""

from __future__ import annotations
from typing import Iterable, List, Tuple

import torch


def abstention_first_below(scores: torch.Tensor, tau: float = 0.6) -> dict:
    """Return per-element first-below-threshold step (or -1 if all pass).

    scores: [B, 4]
    Returns
    -------
    {
      'abstain_step' : [B] long, -1 = chain accepted, 0..3 = step index that triggered abstention
      'abstain_mask' : [B] bool, True = abstaining
    }
    """
    B, n_steps = scores.shape
    below = scores < tau                                              # [B, n_steps]
    has_below = below.any(dim=1)                                      # [B]
    # argmax(below.long()) gives the index of the first True in each row, or 0 if all False
    first = below.long().argmax(dim=1)                                # [B]
    abstain_step = torch.where(
        has_below, first, torch.full_like(first, -1)
    )
    return {
        'abstain_step': abstain_step,
        'abstain_mask': abstain_step >= 0,
    }


def chain_confidence(scores: torch.Tensor) -> torch.Tensor:
    """Per-chain confidence = min PRM score across steps. Shape [B]."""
    return scores.min(dim=1).values


def coverage_accuracy_curve(
    scores: torch.Tensor,
    predictions: torch.Tensor,
    targets: torch.Tensor,
    thresholds: Iterable[float] = None,
) -> List[Tuple[float, float, float]]:
    """Coverage-vs-accuracy at various PRM thresholds.

    Args
    ----
    scores      : [B, 4]   PRM per-step scores
    predictions : [B]      argmax diagnosis
    targets     : [B]      ground-truth diagnosis
    thresholds  : iterable of floats; default linspace 0..1 step 0.05

    Returns list of (threshold, coverage, accuracy_of_kept) tuples.
    """
    if thresholds is None:
        thresholds = [i / 20 for i in range(21)]

    conf = chain_confidence(scores)                # [B]
    correct = (predictions == targets)
    out = []
    for t in thresholds:
        kept = conf >= t
        coverage = kept.float().mean().item()
        if kept.sum() > 0:
            acc = correct[kept].float().mean().item()
        else:
            acc = float('nan')
        out.append((float(t), coverage, acc))
    return out


def per_step_abstention_breakdown(
    scores: torch.Tensor,
    tau: float = 0.6,
) -> dict:
    """How often does each step trigger abstention?

    Useful for the per-step error attribution figure (step 30).
    """
    B, n_steps = scores.shape
    out = abstention_first_below(scores, tau=tau)
    counts = torch.zeros(n_steps + 1, dtype=torch.long)   # +1 slot for "no abstention"
    for s in range(-1, n_steps):
        counts[s + 1] = (out['abstain_step'] == s).sum().item()
    # counts[0] = no abstention, counts[1..n_steps] = abstain at step (s)
    return {
        'no_abstain':        int(counts[0]),
        'abstain_at_step':   counts[1:].tolist(),     # [step1_count, step2_count, step3_count, step4_count]
        'total':             B,
        'abstain_rate':      float((B - counts[0]) / B),
    }
