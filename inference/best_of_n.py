"""PRM-guided best-of-N inference for PhaseVerify.

Strategy:
  1. Run N stochastic chains (active dropout in aggregator + heads).
  2. For each chain, encode the step outputs and score with AuscultPRM.
  3. Pick, per batch element, the chain with the highest mean PRM score.

This is the inference-time analogue of process supervision: many candidate
reasoning chains, the PRM picks the best.
"""

from __future__ import annotations
from typing import Any, Dict, List

import torch

from inference.reasoning_chain import run_chain


def _gather_best(stacked: torch.Tensor, best_idx: torch.Tensor) -> torch.Tensor:
    """[N, B, *] + best_idx [B] -> [B, *] picking stacked[best_idx[b], b] for each b."""
    N, B = stacked.shape[0], stacked.shape[1]
    rest = stacked.shape[2:]
    idx = best_idx.view(1, B, *([1] * len(rest))).expand(1, B, *rest)
    return stacked.gather(0, idx).squeeze(0)


@torch.no_grad()
def best_of_n(pipeline, prm, batch: Dict[str, Any], n: int = 8) -> Dict[str, Any]:
    """Run N stochastic chains, score each, return per-element best chain + all scores.

    Args
    ----
    pipeline : PhaseVerifyPipeline
    prm      : AuscultPRM
    batch    : DataModule batch dict
    n        : number of candidate chains

    Returns
    -------
    {
      'best_chain'  : dict matching run_chain output, shapes [B, ...]
      'best_scores' : [B, 4] PRM scores for the best chain per element
      'all_scores'  : [n, B, 4] PRM scores for every (chain, element) pair
      'best_idx'    : [B] which chain was selected per element
    }
    """
    all_chains: List[Dict[str, torch.Tensor]] = []
    all_scores_list: List[torch.Tensor] = []

    for _ in range(n):
        chain = run_chain(pipeline, batch, sample=True)
        step_emb = prm.encode_step_outputs(
            quality_logits=chain['quality_logits'],
            cycle_starts=chain['cycle_starts_sec'],
            cycle_ends=chain['cycle_ends_sec'],
            cycle_mask=chain['cycle_mask'],
            pred_iou=chain['pred_iou'],
            finding_logits=chain['finding_logits'],
            diagnosis_logits=chain['diagnosis_logits'],
        )
        scores = prm(chain['recording_emb'], step_emb)   # [B, 4]
        all_chains.append(chain)
        all_scores_list.append(scores)

    all_scores = torch.stack(all_scores_list, dim=0)      # [n, B, 4]
    mean_scores = all_scores.mean(dim=2)                  # [n, B]
    best_idx = mean_scores.argmax(dim=0)                  # [B]

    # Build best_chain by gathering each tensor field across chains
    best_chain: Dict[str, torch.Tensor] = {}
    for key in all_chains[0]:
        stacked = torch.stack([c[key] for c in all_chains], dim=0)
        best_chain[key] = _gather_best(stacked, best_idx)

    # Best per-step scores per element: gather from all_scores
    best_scores = _gather_best(all_scores, best_idx)      # [B, 4]

    return {
        'best_chain':  best_chain,
        'best_scores': best_scores,
        'all_scores':  all_scores,
        'best_idx':    best_idx,
    }
