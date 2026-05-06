"""AuscultPRM: process reward model for clinical-audio reasoning.

Second of the two novel architectural pieces of PhaseVerify.

Each PhaseChain step produces a different shape of output:
    Step 1 quality   : logits  [B, 2]
    Step 2 cycles    : variable-length list, summarized as
                       [n_cycles, mean_dur, std_dur, iou_vs_detector] -> [B, 4]
    Step 3 findings  : per-cycle logits [B, N, n_find] aggregated to mean over
                       valid cycles -> [B, n_find]
    Step 4 diagnosis : logits [B, n_diag]

The PRM has a small per-step encoder that maps each into a shared hidden space,
adds a step-type embedding + the audio recording embedding, then a shared scorer
emits a scalar in [0, 1] per step.

Forward:
    prm(audio_emb, step_outputs_dict) -> [B, 4]   per-step probability of correctness

This independent-per-step formulation skips the "history" / sequential conditioning
mentioned in the proposal -- a deliberate simplification to keep training tractable
in the 8-week budget. Sequential conditioning can be added later (residual addition
of prior step embeddings) without breaking the API.
"""

from __future__ import annotations
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

# Step indices used as keys both in the dict input and in the type embedding
STEPS = ('step1', 'step2', 'step3', 'step4')


# -----------------------------------------------------------------------------
# Helpers to compute step-output features from raw pipeline outputs
# -----------------------------------------------------------------------------

def step2_features(
    cycle_starts: torch.Tensor,
    cycle_ends: torch.Tensor,
    cycle_mask: torch.Tensor,
    pred_iou: torch.Tensor,
) -> torch.Tensor:
    """Summarize cycle segmentation into [B, 4]: count, mean dur, std dur, IoU."""
    B = cycle_starts.shape[0]
    mask_f = cycle_mask.float()
    n_cycles = mask_f.sum(dim=1)                                        # [B]
    durations = (cycle_ends - cycle_starts) * mask_f                    # [B, N]
    sum_dur = durations.sum(dim=1)
    mean_dur = sum_dur / (n_cycles + 1e-6)
    var_dur = (((durations - mean_dur.unsqueeze(1)) ** 2) * mask_f).sum(dim=1) / (n_cycles + 1e-6)
    std_dur = torch.sqrt(var_dur + 1e-6)
    return torch.stack([n_cycles, mean_dur, std_dur, pred_iou], dim=1)  # [B, 4]


def step3_features(finding_logits: torch.Tensor, cycle_mask: torch.Tensor) -> torch.Tensor:
    """Mean per-cycle finding logits over valid cycles -> [B, n_findings]."""
    mask = cycle_mask.unsqueeze(-1).float()                             # [B, N, 1]
    masked = finding_logits * mask
    return masked.sum(dim=1) / (mask.sum(dim=1) + 1e-6)                 # [B, n_find]


# -----------------------------------------------------------------------------
# AuscultPRM
# -----------------------------------------------------------------------------

class AuscultPRM(nn.Module):
    """Process reward model that scores each PhaseChain step independently."""

    def __init__(
        self,
        audio_dim: int = 768,
        n_findings: int = 4,
        n_diagnoses: int = 8,
        hidden_dim: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.audio_dim = audio_dim
        self.hidden_dim = hidden_dim

        # Audio recording embedding -> shared hidden space
        self.audio_proj = nn.Linear(audio_dim, hidden_dim)

        # Per-step encoders: each maps the step's raw output features into hidden_dim
        self.step1_enc = nn.Linear(2, hidden_dim)               # quality logits
        self.step2_enc = nn.Linear(4, hidden_dim)               # cycle stats
        self.step3_enc = nn.Linear(n_findings, hidden_dim)      # finding logits (mean-pooled)
        self.step4_enc = nn.Linear(n_diagnoses, hidden_dim)     # diagnosis logits

        # Step-type embedding so the shared scorer knows which step it's scoring
        self.step_type_emb = nn.Embedding(len(STEPS), hidden_dim)

        # Shared scorer: (audio || step) -> scalar
        self.scorer = nn.Sequential(
            nn.LayerNorm(2 * hidden_dim),
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def encode_step_outputs(
        self,
        quality_logits: torch.Tensor,        # [B, 2]
        cycle_starts: torch.Tensor,          # [B, N]
        cycle_ends: torch.Tensor,            # [B, N]
        cycle_mask: torch.Tensor,            # [B, N] bool
        pred_iou: torch.Tensor,              # [B]
        finding_logits: torch.Tensor,        # [B, N, n_find]
        diagnosis_logits: torch.Tensor,      # [B, n_diag]
    ) -> Dict[str, torch.Tensor]:
        """Map raw pipeline outputs into the dict shape `forward()` expects."""
        s2 = step2_features(cycle_starts, cycle_ends, cycle_mask, pred_iou)
        s3 = step3_features(finding_logits, cycle_mask)
        return {
            'step1': self.step1_enc(quality_logits),
            'step2': self.step2_enc(s2),
            'step3': self.step3_enc(s3),
            'step4': self.step4_enc(diagnosis_logits),
        }

    def forward_logits(
        self,
        audio_emb: torch.Tensor,                     # [B, audio_dim]
        step_embeddings: Dict[str, torch.Tensor],   # each [B, hidden_dim]
    ) -> torch.Tensor:
        """Returns [B, 4] raw logits (pre-sigmoid). Use with BCEWithLogitsLoss for autocast safety."""
        B = audio_emb.shape[0]
        a = self.audio_proj(audio_emb)               # [B, hidden]

        logits = []
        for i, key in enumerate(STEPS):
            step_emb = step_embeddings[key]          # [B, hidden]
            type_emb = self.step_type_emb(
                torch.full((B,), i, device=audio_emb.device, dtype=torch.long)
            )
            combined = step_emb + type_emb
            x = torch.cat([a, combined], dim=-1)     # [B, 2*hidden]
            logits.append(self.scorer(x).squeeze(-1))   # [B]

        return torch.stack(logits, dim=1)            # [B, 4]

    def forward(
        self,
        audio_emb: torch.Tensor,
        step_embeddings: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Returns [B, 4] sigmoid scores in [0, 1]. For inference / scoring."""
        return torch.sigmoid(self.forward_logits(audio_emb, step_embeddings))


if __name__ == '__main__':
    """Smoke test."""
    torch.manual_seed(0)
    B, N, D = 2, 24, 768
    n_findings, n_diagnoses = 4, 8

    prm = AuscultPRM(audio_dim=D, n_findings=n_findings, n_diagnoses=n_diagnoses)
    n_params = sum(p.numel() for p in prm.parameters())
    print(f'AuscultPRM params: {n_params/1e6:.2f} M')

    # Dummy pipeline outputs
    audio_emb = torch.randn(B, D)
    quality_logits = torch.randn(B, 2)
    cycle_starts = torch.tensor([[0.5, 2.0, 3.5, 5.0] + [-1.0] * (N - 4),
                                 [1.0, 3.0, 5.0, 7.0] + [-1.0] * (N - 4)])
    cycle_ends = torch.tensor([[2.0, 3.5, 5.0, 6.5] + [-1.0] * (N - 4),
                               [3.0, 5.0, 7.0, 9.0] + [-1.0] * (N - 4)])
    cycle_mask = torch.zeros(B, N, dtype=torch.bool)
    cycle_mask[:, :4] = True
    pred_iou = torch.tensor([0.7, 0.5])
    finding_logits = torch.randn(B, N, n_findings)
    diagnosis_logits = torch.randn(B, n_diagnoses)

    step_emb = prm.encode_step_outputs(
        quality_logits, cycle_starts, cycle_ends, cycle_mask, pred_iou,
        finding_logits, diagnosis_logits,
    )
    for k, v in step_emb.items():
        print(f'  {k} embedding: {tuple(v.shape)}')

    scores = prm(audio_emb, step_emb)
    logits = prm.forward_logits(audio_emb, step_emb)
    print(f'\nPRM scores: shape={tuple(scores.shape)} (expect [{B}, 4])')
    print(f'Scores: {scores.tolist()}')
    print(f'All in [0,1]: {((scores >= 0) & (scores <= 1)).all().item()}')

    # Loss sanity: BCEWithLogits against random labels
    targets = torch.randint(0, 2, (B, 4)).float()
    loss = F.binary_cross_entropy_with_logits(logits, targets)
    print(f'\nBCEWithLogits loss (random init): {loss.item():.3f}  (expect ~0.7 = ln(2))')
