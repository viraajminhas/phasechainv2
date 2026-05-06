"""Run the PhaseChain reasoning chain end-to-end on a batch.

A "chain" is one full forward pass through the pipeline that produces all the
step outputs the AuscultPRM needs to score:
    - step1 quality   : quality_logits   [B, 2]
    - step2 cycle bounds + IoU vs detector
    - step3 finding   : finding_logits   [B, N, n_findings]
    - step4 diagnosis : diagnosis_logits [B, n_diagnoses]
plus the recording_emb [B, D] used as audio context for PRM scoring.

The deterministic version (sample=False) is what we use for plain inference and
for evaluation. The stochastic version (sample=True) keeps dropout active so
each call samples a slightly different chain -- the basis of best-of-N (next file).
"""

from __future__ import annotations
from typing import Any, Dict

import torch
import torch.nn as nn


def _set_dropout_mode(module: nn.Module, sample: bool):
    """Toggle dropout layers between train (sample) and eval (deterministic) modes.

    We don't put the whole module into train() because that would also flip
    BatchNorm running stats, which we don't want. Instead, walk submodules and
    flip only Dropout-like layers.
    """
    for m in module.modules():
        if isinstance(m, (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d)):
            m.train(mode=sample)


@torch.no_grad()
def run_chain(pipeline, batch: Dict[str, Any], sample: bool = False) -> Dict[str, torch.Tensor]:
    """Run one PhaseChain pass.

    Args
    ----
    pipeline : PhaseVerifyPipeline (encoder + aggregator + heads)
    batch    : dict from PhaseVerifyDataModule (audio, cycle bounds, phase ids, ...)
    sample   : if True, keep dropout active in aggregator + heads (Monte Carlo).
               Encoder is always deterministic (frozen, no dropout matters).

    Returns
    -------
    dict with all tensors needed by AuscultPRM.encode_step_outputs() plus recording_emb
    """
    pipeline.encoder.eval()
    if sample:
        _set_dropout_mode(pipeline.aggregator, sample=True)
        _set_dropout_mode(pipeline.heads, sample=True)
    else:
        _set_dropout_mode(pipeline.aggregator, sample=False)
        _set_dropout_mode(pipeline.heads, sample=False)

    out = pipeline(batch)

    return {
        'quality_logits':   out['quality'],          # [B, 2]
        'finding_logits':   out['finding'],          # [B, N, n_findings]
        'diagnosis_logits': out['diagnosis'],        # [B, n_diagnoses]
        'recording_emb':    out['recording_emb'],    # [B, D]
        'cycle_starts_sec': batch['cycle_starts_sec'],
        'cycle_ends_sec':   batch['cycle_ends_sec'],
        'cycle_mask':       batch['cycle_mask'],
        'pred_iou':         batch['pred_iou'],
    }
