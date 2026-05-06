"""Classification heads for the PhaseChain steps.

The pipeline ends with three heads, each fed by either the recording-level
embedding (CLS) or the per-cycle embeddings from CycleAggregator:

    QualityHead   : recording_emb [B, D] -> [B, 2]              (Step 1)
    FindingHead   : per_cycle_emb [B, N, D] -> [B, N, n_find]   (Step 3)
    DiagnosisHead : recording_emb [B, D] -> [B, n_diag]         (Step 4)

(Step 2 is cycle segmentation, supervised programmatically; no head needed.)

Note on abstention: the diagnosis head does NOT include an explicit "abstain"
class. Abstention is handled externally by AuscultPRM at inference (step 16);
this keeps the diagnosis head focused and lets PRM gate any of the 4 steps,
not just step 4.
"""

from __future__ import annotations
from typing import Dict

import torch
import torch.nn as nn


class ClassificationHead(nn.Module):
    """LayerNorm -> Linear -> GELU -> Dropout -> Linear -> logits.

    A small 2-layer MLP is enough -- the heavy lifting is upstream in the
    encoder + aggregator. Pre-norm convention matches modern transformers.
    """

    def __init__(self, d_in: int, n_classes: int, hidden_mult: float = 1.0, dropout: float = 0.1):
        super().__init__()
        hidden = max(int(d_in * hidden_mult), n_classes)
        self.norm = nn.LayerNorm(d_in)
        self.fc1 = nn.Linear(d_in, hidden)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(x)
        x = self.fc1(x)
        x = self.act(x)
        x = self.dropout(x)
        return self.fc2(x)


class PhaseVerifyHeads(nn.Module):
    """Bundle of the three PhaseChain heads.

    forward() returns a dict with keys 'quality', 'finding', 'diagnosis'.
    """

    def __init__(
        self,
        d_model: int,
        n_findings: int,
        n_diagnoses: int,
        hidden_mult: float = 1.0,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.quality = ClassificationHead(d_model, 2, hidden_mult, dropout)
        self.finding = ClassificationHead(d_model, n_findings, hidden_mult, dropout)
        self.diagnosis = ClassificationHead(d_model, n_diagnoses, hidden_mult, dropout)

    def forward(
        self,
        recording_emb: torch.Tensor,
        per_cycle_emb: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        return {
            'quality':   self.quality(recording_emb),     # [B, 2]
            'finding':   self.finding(per_cycle_emb),     # [B, N, n_findings]
            'diagnosis': self.diagnosis(recording_emb),   # [B, n_diagnoses]
        }


if __name__ == '__main__':
    """Smoke test."""
    torch.manual_seed(0)
    B, N, D = 2, 24, 768
    n_findings = 4    # ICBHI: normal/crackle/wheeze/both
    n_diagnoses = 8   # ICBHI: 8 diseases

    heads = PhaseVerifyHeads(d_model=D, n_findings=n_findings, n_diagnoses=n_diagnoses)
    n_params = sum(p.numel() for p in heads.parameters())
    print(f'Heads params: {n_params/1e6:.2f} M')

    rec = torch.randn(B, D)
    per_cyc = torch.randn(B, N, D)
    out = heads(rec, per_cyc)
    print(f"quality:   {tuple(out['quality'].shape)}    (expect [{B}, 2])")
    print(f"finding:   {tuple(out['finding'].shape)}   (expect [{B}, {N}, {n_findings}])")
    print(f"diagnosis: {tuple(out['diagnosis'].shape)}    (expect [{B}, {n_diagnoses}])")

    # Loss sanity: try cross-entropy on dummy targets
    import torch.nn.functional as F
    quality_target = torch.tensor([0, 1])
    finding_target = torch.full((B, N), -100, dtype=torch.long)
    finding_target[0, :7] = torch.randint(0, n_findings, (7,))
    finding_target[1, :12] = torch.randint(0, n_findings, (12,))
    diagnosis_target = torch.tensor([2, 5])

    loss_q = F.cross_entropy(out['quality'], quality_target)
    loss_f = F.cross_entropy(
        out['finding'].reshape(-1, n_findings),
        finding_target.reshape(-1),
        ignore_index=-100,
    )
    loss_d = F.cross_entropy(out['diagnosis'], diagnosis_target)
    print(f'\nlosses (random init): q={loss_q.item():.3f}  f={loss_f.item():.3f}  d={loss_d.item():.3f}')
    print('Expected ~ln(n_classes) at init: q~0.69, f~1.39, d~2.08')
