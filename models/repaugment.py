"""RepAugment (Kim et al., EMBC 2024) -- representation-level augmentation.

Two operations applied to encoder output features (or AST input mel features):

  Rep-Mask: zero out k random bands of length L (similar to SpecAugment but at
            representation level rather than mel level). Applied to all classes.
  Rep-Gen:  add Gaussian noise (mu=0, sigma=1) ONLY to minority class samples.
            Pushes the encoder to be robust on the rare classes.

Reported on AST-AudioSet baseline ICBHI (Kim 2024 EMBC):
  Wheeze recall: 35.56 -> 40.08
  Both recall:   14.54 -> 21.68
  Overall ICBHI: small but consistent gain on rare classes

Usage: call inside the training step on the [B, ...] feature tensor.
"""

from __future__ import annotations
from typing import Iterable, Optional, Sequence

import torch
import torch.nn as nn


def rep_mask(
    features: torch.Tensor,
    n_bands: int = 2,
    band_len: int = 288,
    p: float = 0.5,
) -> torch.Tensor:
    """Zero out k random bands of length L along the LAST dim of features.

    features: [..., D]. Modifies a per-example random subset.
    p: per-example probability of applying the mask.
    """
    if not features.requires_grad and not torch.is_grad_enabled():
        # No need to clone if it's a no-op context
        out = features.clone()
    else:
        out = features.clone()
    *leading, D = features.shape
    if D < band_len:
        return out
    flat = out.reshape(-1, D)
    B = flat.shape[0]
    for b in range(B):
        if torch.rand(1, device=features.device).item() > p:
            continue
        for _ in range(n_bands):
            start = int(torch.randint(0, D - band_len + 1, (1,)).item())
            flat[b, start:start + band_len] = 0.0
    return out.reshape(*leading, D)


def rep_gen_minority(
    features: torch.Tensor,
    labels: torch.Tensor,
    minority_classes: Sequence[int],
    sigma: float = 1.0,
    p: float = 0.5,
) -> torch.Tensor:
    """Add Gaussian noise N(0, sigma) to features ONLY for minority class samples.

    features : [B, D]
    labels   : [B] long
    minority_classes : iterable of class IDs to perturb
    p : per-sample probability of applying noise (when class is minority)
    """
    minority_set = set(int(c) for c in minority_classes)
    out = features.clone()
    B = features.shape[0]
    for b in range(B):
        c = int(labels[b].item())
        if c in minority_set and torch.rand(1, device=features.device).item() < p:
            noise = torch.randn_like(features[b]) * sigma
            out[b] = features[b] + noise
    return out


class RepAugment(nn.Module):
    """Convenience module bundling Rep-Mask + Rep-Gen."""

    def __init__(
        self,
        n_mask_bands: int = 2,
        mask_band_len: int = 288,
        mask_p: float = 0.5,
        minority_classes: Optional[Sequence[int]] = None,
        gen_sigma: float = 1.0,
        gen_p: float = 0.5,
    ):
        super().__init__()
        self.n_mask_bands = n_mask_bands
        self.mask_band_len = mask_band_len
        self.mask_p = mask_p
        self.minority_classes = list(minority_classes) if minority_classes else []
        self.gen_sigma = gen_sigma
        self.gen_p = gen_p

    def forward(self, features: torch.Tensor, labels: Optional[torch.Tensor] = None) -> torch.Tensor:
        if not self.training:
            return features
        # Rep-Mask on everything
        out = rep_mask(features, n_bands=self.n_mask_bands,
                       band_len=self.mask_band_len, p=self.mask_p)
        # Rep-Gen on minority classes only
        if labels is not None and self.minority_classes:
            out = rep_gen_minority(out, labels,
                                   minority_classes=self.minority_classes,
                                   sigma=self.gen_sigma, p=self.gen_p)
        return out


if __name__ == '__main__':
    """Smoke test."""
    torch.manual_seed(0)
    feats = torch.randn(8, 768)
    labels = torch.tensor([0, 1, 2, 3, 0, 2, 3, 1])
    aug = RepAugment(minority_classes=[2, 3])  # wheeze + both
    aug.train()
    out = aug(feats, labels)
    print(f'In:  {feats.shape}, mean={feats.mean():.3f}')
    print(f'Out: {out.shape}, mean={out.mean():.3f}')
    n_changed = (out != feats).any(dim=-1).sum().item()
    print(f'Modified examples: {n_changed} / 8')
