"""Supervised Contrastive Loss (SupCon, Khosla et al. 2020) for cycle embeddings.

Adapted to PhaseVerify: applied at the per-cycle level (positions where
cycle_mask==True and cycle_findings != IGNORE_INDEX).

For each anchor cycle, positives are other cycles in the batch with the same
finding label, negatives are cycles with different finding labels. InfoNCE-style
log-sum-exp over the similarity matrix.

This is auxiliary to the per-cycle CE loss and pulls same-class cycle
embeddings together in the representation space, which empirically improves
finding accuracy on imbalanced clinical-audio tasks.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SupConLoss(nn.Module):
    def __init__(self, temperature: float = 0.1):
        super().__init__()
        self.temperature = temperature

    def forward(
        self,
        features: torch.Tensor,        # [N, D]   per-cycle embeddings
        labels: torch.Tensor,          # [N]      finding labels (long)
        mask_valid: torch.Tensor,      # [N] bool valid positions only
    ) -> torch.Tensor:
        """Compute supervised contrastive loss over valid positions only.

        If there are no positives for some anchor, that anchor is skipped.
        Returns a scalar loss (zero tensor if no valid (anchor, positive) pairs).
        """
        valid = mask_valid.bool()
        if valid.sum() < 2:
            return features.sum() * 0.0      # no pairs, return 0 (preserve graph)

        feat = features[valid]               # [M, D]
        lbl = labels[valid]                  # [M]

        feat = F.normalize(feat, dim=-1)

        sim = feat @ feat.T / self.temperature   # [M, M]
        # Numerical stability: subtract per-row max
        sim = sim - sim.amax(dim=1, keepdim=True).detach()

        # Mask: 1 if labels match, 0 otherwise. Diagonal excluded.
        match = (lbl.unsqueeze(0) == lbl.unsqueeze(1)).float()    # [M, M]
        diag = torch.eye(match.shape[0], device=feat.device, dtype=match.dtype)
        match = match - diag                                       # remove self-pairs
        match = match.clamp(min=0.0)

        exp_sim = torch.exp(sim) * (1.0 - diag)                    # exclude self
        denom = exp_sim.sum(dim=1, keepdim=True).clamp(min=1e-9)
        log_prob = sim - torch.log(denom)

        # For each anchor, average log-prob over its positives
        n_pos_per_anchor = match.sum(dim=1)
        # Avoid division by zero for anchors with no positives
        keep = n_pos_per_anchor > 0
        if not keep.any():
            return features.sum() * 0.0

        per_anchor = (match * log_prob).sum(dim=1) / n_pos_per_anchor.clamp(min=1.0)
        loss = -per_anchor[keep].mean()
        return loss


if __name__ == '__main__':
    """Smoke test."""
    torch.manual_seed(0)
    N, D = 16, 64
    feats = torch.randn(N, D)
    labels = torch.randint(0, 4, (N,))
    mask = torch.ones(N, dtype=torch.bool)
    mask[0] = False           # one invalid position

    loss_fn = SupConLoss(temperature=0.1)
    loss = loss_fn(feats, labels, mask)
    print(f'SupCon loss (random init): {loss.item():.4f}')
