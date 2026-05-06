"""Multimodal 4-location fusion for CirCor (Step 31).

Architecture
------------
The base PhaseVerify pipeline produces a recording-level embedding per
auscultation location. We then aggregate up to L=4 locations per patient
into a single patient-level embedding via cross-attention.

Wraps an existing PhaseVerifyPipeline so the per-recording feature extraction
+ cycle aggregation + heads all stay reusable. Adds:
  - Location positional embedding (learned, indexed by canonical location order)
  - Cross-attention pooler with a learnable global query
  - Patient-level diagnosis head (3-class for CirCor: Absent/Present/Unknown)

Forward expects the patient-level batch produced by data/circor_patient.py.

Loss (during training):
  - Patient-level diagnosis CE on the fused output (primary)
  - Per-location finding + quality losses applied to each constituent recording
    (re-uses the trained pipeline's heads as auxiliary supervision)
"""

from __future__ import annotations
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


N_CIRCOR_LOCATIONS = 5   # AV, PV, TV, MV, Phc -- but max 4 stacked per patient


class LocationCrossAttentionPooler(nn.Module):
    """Multi-head cross-attention pooler over per-location embeddings.

    A learnable global query attends to the L location embeddings; the
    output is the patient-level embedding.
    """

    def __init__(self, d_model: int = 768, n_heads: int = 8, max_locations: int = 4, dropout: float = 0.1):
        super().__init__()
        self.global_query = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.location_emb = nn.Embedding(max_locations, d_model)
        self.norm_in = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True, dropout=dropout)
        self.norm_out = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * d_model, d_model),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        location_embs: torch.Tensor,        # [B, L, D]
        location_mask: torch.Tensor,        # [B, L] bool, True = valid
    ) -> torch.Tensor:
        B, L, D = location_embs.shape
        loc_idx = torch.arange(L, device=location_embs.device).unsqueeze(0).expand(B, L)
        x = location_embs + self.location_emb(loc_idx)
        x = self.norm_in(x)

        q = self.global_query.expand(B, -1, -1)             # [B, 1, D]
        # MultiheadAttention key_padding_mask: True = ignore
        kpm = ~location_mask                                 # [B, L]
        attn_out, _ = self.attn(q, x, x, key_padding_mask=kpm, need_weights=False)
        patient_emb = q + self.dropout(attn_out)             # [B, 1, D]
        patient_emb = patient_emb + self.dropout(self.ffn(self.norm_out(patient_emb)))
        return patient_emb.squeeze(1)                        # [B, D]


class MultimodalPhaseVerify(nn.Module):
    """Patient-level wrapper around a per-recording PhaseVerifyPipeline.

    Args
    ----
    base_pipeline : PhaseVerifyPipeline (loaded, possibly already trained)
    d_model       : aggregator hidden size (must match base pipeline)
    n_diagnoses   : patient-level diagnosis classes (3 for CirCor)
    max_locations : up to 4 (CirCor stacks AV/PV/TV/MV typically)
    freeze_base   : if True, only train the fusion + new patient head
    """

    def __init__(
        self,
        base_pipeline,
        d_model: int = 768,
        n_diagnoses: int = 3,
        max_locations: int = 4,
        freeze_base: bool = True,
        n_heads: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.base = base_pipeline
        self.max_locations = max_locations

        if freeze_base:
            for p in self.base.parameters():
                p.requires_grad = False
            self.base.eval()

        self.fusion = LocationCrossAttentionPooler(
            d_model=d_model, n_heads=n_heads,
            max_locations=max_locations, dropout=dropout,
        )
        self.patient_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, n_diagnoses),
        )

    def encode_locations(self, batch: Dict[str, Any]) -> torch.Tensor:
        """Run the base pipeline once per location -> stacked recording_emb [B, L, D]."""
        audios = batch['audios']                                  # [B, L, T]
        B, L, T = audios.shape

        # Reshape to [B*L, T] and run pipeline once. We need to reshape the
        # cycle data too because the pipeline expects [B, max_cycles] per item.
        per_loc_batch = {
            'audio':            audios.view(B * L, T),
            'cycle_starts_sec': batch['cycle_starts_sec'].view(B * L, -1),
            'cycle_ends_sec':   batch['cycle_ends_sec'].view(B * L, -1),
            'cycle_findings':   batch['cycle_findings'].view(B * L, -1),
            'cycle_mask':       batch['cycle_mask'].view(B * L, -1),
            'phase_ids':        batch['phase_ids'].view(B * L, -1),
            'quality':          batch['quality'].repeat_interleave(L)
                                if batch['quality'].ndim == 1 else batch['quality'].view(-1),
            'diagnosis':        batch['diagnosis'].repeat_interleave(L)
                                if batch['diagnosis'].ndim == 1 else batch['diagnosis'].view(-1),
        }

        # Suppress base's diagnosis loss (we'll do patient-level); just need recording_emb
        out = self.base(per_loc_batch)
        rec_emb = out['recording_emb']                            # [B*L, D]
        return rec_emb.view(B, L, -1)                             # [B, L, D]

    def forward(self, batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        location_embs = self.encode_locations(batch)              # [B, L, D]
        location_mask = batch['location_mask']                    # [B, L]
        patient_emb = self.fusion(location_embs, location_mask)   # [B, D]
        diagnosis_logits = self.patient_head(patient_emb)         # [B, n_diagnoses]
        return {
            'patient_diagnosis': diagnosis_logits,
            'patient_emb':       patient_emb,
            'location_embs':     location_embs,
        }


if __name__ == '__main__':
    """Smoke test with dummy base pipeline."""
    torch.manual_seed(0)

    class DummyBasePipeline(nn.Module):
        def forward(self, batch):
            B = batch['audio'].shape[0]
            return {
                'recording_emb': torch.randn(B, 768),
                'quality':   torch.randn(B, 2),
                'finding':   torch.randn(B, 60, 9),
                'diagnosis': torch.randn(B, 3),
                'per_cycle_emb': torch.randn(B, 60, 768),
            }

    base = DummyBasePipeline()
    model = MultimodalPhaseVerify(base, d_model=768, n_diagnoses=3, max_locations=4)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Trainable params (multimodal head + fusion): {n_params/1e6:.2f} M')

    B, L, T = 2, 4, 480000
    batch = {
        'audios':           torch.randn(B, L, T) * 0.1,
        'cycle_starts_sec': torch.zeros(B, L, 60),
        'cycle_ends_sec':   torch.ones(B, L, 60),
        'cycle_findings':   torch.zeros(B, L, 60, dtype=torch.long),
        'cycle_mask':       torch.ones(B, L, 60, dtype=torch.bool),
        'phase_ids':        torch.zeros(B, L, 60, dtype=torch.long),
        'location_mask':    torch.tensor([[True, True, True, False],
                                          [True, True, False, False]]),
        'quality':          torch.tensor([1, 0]),
        'diagnosis':        torch.tensor([0, 1]),
    }
    out = model(batch)
    print(f'patient_diagnosis shape: {tuple(out["patient_diagnosis"].shape)} (expect [{B}, 3])')
    print(f'patient_emb shape:       {tuple(out["patient_emb"].shape)} (expect [{B}, 768])')
    print(f'location_embs shape:     {tuple(out["location_embs"].shape)} (expect [{B}, {L}, 768])')
