"""Patch-Mix Contrastive Learning for AST (Bae et al., Interspeech 2023).

T-Patch-Mix variant: replaces a contiguous block of *time* patches in
sample A with the corresponding patches from sample B at the AST input
spectrogram level. The mixed mel-spec is then passed through AST.

The contrastive head treats the mixed CLS embedding as the anchor and
the two source CLS embeddings as positives, with the rest of the batch as
negatives. InfoNCE-style log-sum-exp.

Per the original paper, the contrastive term is what works -- pure
interpolated CE on Patch-Mixed inputs *fails*. Use both, weighted via
cfg.training.loss_weights.patchmix_cont.

Reported result: 62.37 ICBHI score (full AST fine-tune); we use it on
frozen-AST + LungAdapter expecting +0.03-0.06 over our v3 baseline.
"""

from __future__ import annotations
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def t_patch_mix(
    input_values_a: torch.Tensor,        # [B, T_time, n_mels]
    input_values_b: torch.Tensor,        # [B, T_time, n_mels]
    mix_ratio: float,
) -> Tuple[torch.Tensor, float, int, int]:
    """Replace a contiguous time-block of A with the matching block from B.

    Args
    ----
    input_values_a, input_values_b : [B, T, n_mels] AST mel inputs (paired)
    mix_ratio : fraction of time frames to replace (e.g. 0.4 -> 40% of frames)

    Returns
    -------
    mixed : [B, T, n_mels] tensor with B's block in A's position
    actual_lambda : 1 - mix_ratio (fraction of A retained), used for label mixing
    start, end : the time-frame indices that were replaced
    """
    B, T, F_dim = input_values_a.shape
    n_replace = int(round(mix_ratio * T))
    n_replace = max(1, min(n_replace, T - 1))
    start = int(torch.randint(0, T - n_replace + 1, (1,)).item())
    end = start + n_replace
    mixed = input_values_a.clone()
    mixed[:, start:end, :] = input_values_b[:, start:end, :]
    actual_lambda = 1.0 - (n_replace / T)
    return mixed, actual_lambda, start, end


def sample_mix_ratio(alpha: float = 0.5) -> float:
    """Beta(alpha, alpha) sample, then take the larger of {x, 1-x} so >=0.5 of
    the original is preserved. Same convention as the Patch-Mix CL repo."""
    if alpha <= 0:
        return 0.0
    x = float(np.random.beta(alpha, alpha))
    return max(x, 1.0 - x)


class PatchMixContrastiveHead(nn.Module):
    """2-layer MLP projection head followed by InfoNCE on CLS embeddings.

    Anchor: mixed CLS. Positives: CLS_a and CLS_b. Negatives: other CLS in batch.
    """

    def __init__(self, d_model: int, projection_dim: int = 128, temperature: float = 0.06):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(inplace=True),
            nn.Linear(d_model, projection_dim),
        )
        self.temperature = float(temperature)

    def project(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.projection(x), dim=-1)

    def forward(
        self,
        cls_mixed: torch.Tensor,         # [B, D]
        cls_a: torch.Tensor,             # [B, D]
        cls_b: torch.Tensor,             # [B, D]
    ) -> torch.Tensor:
        """InfoNCE loss: mixed (anchor) attracted to {a, b} (positives), repelled from rest of batch."""
        z_mixed = self.project(cls_mixed)              # [B, D']
        z_a = self.project(cls_a)
        z_b = self.project(cls_b)

        B = z_mixed.shape[0]
        # Build candidate set for each anchor: all (B-1) other a + all (B-1) other b + own a + own b
        # Simpler form: for each anchor i, similarities to all 2B sources (2*B candidates)
        sources = torch.cat([z_a, z_b], dim=0)         # [2B, D']
        sim = z_mixed @ sources.T / self.temperature  # [B, 2B]

        # Numerical stability
        sim = sim - sim.amax(dim=1, keepdim=True).detach()
        exp_sim = torch.exp(sim)
        denom = exp_sim.sum(dim=1, keepdim=True).clamp(min=1e-9)

        # Positives: index i and index i+B
        pos_a = sim.gather(1, torch.arange(B, device=sim.device).unsqueeze(1))             # [B, 1]
        pos_b = sim.gather(1, torch.arange(B, device=sim.device).unsqueeze(1) + B)         # [B, 1]
        log_prob_a = pos_a - torch.log(denom)
        log_prob_b = pos_b - torch.log(denom)

        # Average over both positives
        loss = -(log_prob_a + log_prob_b).mean() / 2.0
        return loss


if __name__ == '__main__':
    """Smoke test."""
    torch.manual_seed(0)
    np.random.seed(0)

    B, T, F_mel, D = 4, 1024, 128, 768
    a = torch.randn(B, T, F_mel)
    b = torch.randn(B, T, F_mel)

    mixed, lam, s, e = t_patch_mix(a, b, mix_ratio=0.4)
    print(f't_patch_mix: shape={tuple(mixed.shape)}, lambda={lam:.3f}, range=[{s}, {e}]')
    # Verify: outside [s, e] equals a; inside equals b
    assert torch.allclose(mixed[:, :s, :], a[:, :s, :])
    assert torch.allclose(mixed[:, s:e, :], b[:, s:e, :])
    assert torch.allclose(mixed[:, e:, :], a[:, e:, :])

    head = PatchMixContrastiveHead(d_model=D)
    cls_mixed = torch.randn(B, D)
    cls_a = torch.randn(B, D)
    cls_b = torch.randn(B, D)
    loss = head(cls_mixed, cls_a, cls_b)
    print(f'PatchMixContrastive loss (random init): {loss.item():.4f}')
