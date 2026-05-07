"""LDAM (Label-Distribution-Aware Margin) loss for long-tail classification.

Cao et al., 'Learning Imbalanced Datasets with Label-Distribution-Aware Margin
Loss', NeurIPS 2019.

Idea: add a class-specific margin to the logits, inversely proportional to
the fourth root of class frequency. Forces a wider decision boundary around
rare classes -> better generalization on them.

    margin_i = max_m / (cls_count_i)^{1/4}    (renormalized so max = max_m)

LDAM combines well with:
  - class weights (passed as `weight`)
  - DRW (Deferred Reweighting): use uniform weights early, switch to inv-freq
    weights late in training. Easy to implement by setting `weight` per epoch.
  - oversampling

Reported gains on long-tail CIFAR/ImageNet: +5-10% accuracy on rare classes.
"""

from __future__ import annotations
from typing import Sequence, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class LDAMLoss(nn.Module):
    def __init__(
        self,
        cls_num_list: Sequence[int],
        max_m: float = 0.5,
        scale: float = 30.0,
        weight: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        cls_num = np.array(cls_num_list, dtype=np.float32)
        # margin_i = max_m / sqrt(sqrt(cls_num_i)), then normalize so max = max_m
        m_list = 1.0 / np.sqrt(np.sqrt(cls_num + 1e-9))
        m_list = m_list * (max_m / m_list.max())
        self.register_buffer('m_list', torch.tensor(m_list, dtype=torch.float32))
        self.scale = float(scale)
        if weight is not None:
            self.register_buffer('weight', weight.float())
        else:
            self.weight = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # logits: [B, C], targets: [B]
        index = torch.zeros_like(logits, dtype=torch.bool)
        index.scatter_(1, targets.unsqueeze(1), True)
        # batch margins: [B] -> broadcast to [B, C] only on the target column
        batch_m = self.m_list[targets].unsqueeze(1)              # [B, 1]
        x_m = logits - batch_m * index.float()                   # subtract margin only at target index
        return F.cross_entropy(self.scale * x_m, targets, weight=self.weight)


if __name__ == '__main__':
    """Smoke test."""
    cls_counts = [3000, 1500, 700, 400]    # mimics ICBHI: normal/crackle/wheeze/both
    loss_fn = LDAMLoss(cls_counts, max_m=0.5)
    print(f'LDAM margins: {loss_fn.m_list.tolist()}')

    logits = torch.randn(8, 4)
    targets = torch.tensor([0, 1, 2, 3, 0, 2, 3, 1])
    loss = loss_fn(logits, targets)
    print(f'LDAM loss (random init): {loss.item():.3f}')
