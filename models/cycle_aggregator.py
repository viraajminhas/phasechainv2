"""CycleAggregator: phase-aware attention over per-cycle embeddings.

This is one of the two novel architectural pieces of PhaseVerify (the other
being the AuscultPRM in step 16). It operates on the cycle-level embeddings
produced by `pool_frames_to_cycles()` from models/encoder.py and produces:
    - a recording-level embedding (CLS token output)  -> used by the diagnosis head
    - per-cycle refined embeddings                    -> used by the per-cycle finding head

Key novelty
-----------
A learned **phase positional embedding** indexed by cycle phase position
(quantized 0..n_phase_bins-1). For lung audio this is the position-in-recording
quantized; for heart audio it is the cardiac state position. This lets the
model encode "where in the cycle / where in the recording" as a first-class
signal so that, e.g., end-expiratory crackles can be distinguished from
mid-expiratory ones architecturally rather than relying on the encoder alone.

Plus a standard learned cycle positional embedding (which cycle index in
the sequence) and a CLS token for global aggregation.
"""

from __future__ import annotations
from typing import Tuple

import torch
import torch.nn as nn


class CycleAggregatorBlock(nn.Module):
    """One transformer block: pre-norm self-attention + FFN."""

    def __init__(self, d_model: int, n_heads: int, ffn_mult: int = 4, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            d_model, n_heads, batch_first=True, dropout=dropout,
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_mult * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_mult * d_model, d_model),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor) -> torch.Tensor:
        # Pre-norm attention
        x_n = self.norm1(x)
        attn_out, _ = self.attn(
            x_n, x_n, x_n,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        x = x + self.dropout(attn_out)
        # Pre-norm FFN
        x = x + self.dropout(self.ffn(self.norm2(x)))
        return x


class CycleAggregator(nn.Module):
    """Phase-aware transformer over per-cycle embeddings.

    Input
    -----
    cycle_embs : [B, N, D]       per-cycle embeddings from pool_frames_to_cycles
    phase_ids  : [B, N] long     phase position per cycle, in [0, n_phase_bins)
    cycle_mask : [B, N] bool     True = valid cycle (False = padding)

    Output
    ------
    recording_emb : [B, D]       CLS-token output for diagnosis head
    per_cycle_emb : [B, N, D]    refined per-cycle embeddings for finding head
    """

    def __init__(
        self,
        d_model: int = 768,
        n_heads: int = 8,
        n_phase_bins: int = 8,
        max_cycles: int = 64,
        ffn_mult: int = 4,
        dropout: float = 0.1,
        num_layers: int = 1,
    ):
        super().__init__()
        self.d_model = d_model
        self.max_cycles = max_cycles

        # Learned positional embeddings
        # +1 cycle position for the CLS slot at index 0
        self.cycle_pos_emb = nn.Embedding(max_cycles + 1, d_model)
        self.phase_pos_emb = nn.Embedding(n_phase_bins, d_model)

        # CLS token (small init so it doesn't dominate at init)
        self.cls = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        self.layers = nn.ModuleList([
            CycleAggregatorBlock(d_model, n_heads, ffn_mult, dropout)
            for _ in range(num_layers)
        ])
        self.norm_out = nn.LayerNorm(d_model)

        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.cycle_pos_emb.weight, std=0.02)
        nn.init.normal_(self.phase_pos_emb.weight, std=0.02)

    def forward(
        self,
        cycle_embs: torch.Tensor,
        phase_ids: torch.Tensor,
        cycle_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, N, D = cycle_embs.shape
        assert N <= self.max_cycles, f'N={N} > max_cycles={self.max_cycles}'

        # Per-cycle positional embeddings (positions 1..N; CLS gets position 0)
        cycle_idx = torch.arange(1, N + 1, device=cycle_embs.device).unsqueeze(0).expand(B, N)
        cycle_pe = self.cycle_pos_emb(cycle_idx)

        # Phase positional embeddings
        phase_pe = self.phase_pos_emb(phase_ids)

        # Add positional info to cycle embeddings (only valid cycles get masked
        # later by attention; padding embeddings are still summed but irrelevant)
        x = cycle_embs + cycle_pe + phase_pe   # [B, N, D]

        # Prepend CLS token (with its own position-0 embedding)
        cls_pe = self.cycle_pos_emb(torch.zeros(B, 1, dtype=torch.long, device=x.device))
        cls = self.cls.expand(B, -1, -1) + cls_pe
        x = torch.cat([cls, x], dim=1)         # [B, N+1, D]

        # Build padding mask: True = ignore. CLS is never padding.
        cls_mask = torch.zeros(B, 1, dtype=torch.bool, device=cycle_mask.device)
        key_padding_mask = torch.cat([cls_mask, ~cycle_mask], dim=1)   # [B, N+1]

        # Transformer blocks
        for layer in self.layers:
            x = layer(x, key_padding_mask=key_padding_mask)

        x = self.norm_out(x)

        recording_emb = x[:, 0]                # [B, D]
        per_cycle_emb = x[:, 1:]               # [B, N, D]
        return recording_emb, per_cycle_emb


if __name__ == '__main__':
    """Smoke test: forward pass + parameter count."""
    torch.manual_seed(0)
    B, N, D = 2, 24, 768
    n_phase_bins = 8
    max_cycles = 24

    agg = CycleAggregator(
        d_model=D, n_heads=8, n_phase_bins=n_phase_bins,
        max_cycles=max_cycles, num_layers=1,
    )
    n_params = sum(p.numel() for p in agg.parameters())
    print(f'CycleAggregator params: {n_params/1e6:.2f} M')

    cycle_embs = torch.randn(B, N, D)
    phase_ids = torch.randint(0, n_phase_bins, (B, N))
    # Simulate: batch element 0 has 7 valid cycles, element 1 has 12
    cycle_mask = torch.zeros(B, N, dtype=torch.bool)
    cycle_mask[0, :7] = True
    cycle_mask[1, :12] = True

    rec, per_cyc = agg(cycle_embs, phase_ids, cycle_mask)
    print(f'recording_emb: {tuple(rec.shape)}  (expect [{B}, {D}])')
    print(f'per_cycle_emb: {tuple(per_cyc.shape)}  (expect [{B}, {N}, {D}])')

    # Sanity: with masks, no NaN/inf and output norms reasonable
    assert torch.isfinite(rec).all() and torch.isfinite(per_cyc).all()
    print(f'recording_emb norms: {rec.norm(dim=-1).tolist()}')
    print(f'per-cycle norms[0]:  {per_cyc[0].norm(dim=-1).tolist()[:5]}...')
