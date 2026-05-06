"""Test-time augmentation for PhaseVerify inference.

Runs the pipeline on multiple augmented views of the same audio and averages
the diagnosis logits. Standard reliability boost; ~30 sec extra per epoch
of inference.

The augmentation here is mild on purpose -- audio shifts could disturb cycle
alignment, so we only apply gain perturbation.
"""

from __future__ import annotations
from typing import Any, Dict, List

import torch

from inference.reasoning_chain import run_chain


@torch.no_grad()
def tta_predict(
    pipeline,
    batch: Dict[str, Any],
    n_views: int = 4,
    gain_db_range: float = 2.0,
) -> Dict[str, torch.Tensor]:
    """Run pipeline on n_views audio variants, return averaged predictions.

    Returns dict with averaged 'quality_logits', 'finding_logits',
    'diagnosis_logits', plus 'recording_emb' and the rest from a representative chain.
    """
    audios = batch['audio']
    accumulators: Dict[str, torch.Tensor] = {}
    template_chain = None

    for i in range(n_views):
        # First view: clean. Subsequent: random gain in [-gain_db_range, +gain_db_range] dB
        if i == 0:
            aug_audio = audios
        else:
            gain_db = (torch.rand(1, device=audios.device).item() * 2 - 1) * gain_db_range
            aug_audio = audios * (10.0 ** (gain_db / 20.0))
        aug_batch = {**batch, 'audio': aug_audio}
        chain = run_chain(pipeline, aug_batch, sample=False)

        if template_chain is None:
            template_chain = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in chain.items()}
        for key in ('quality_logits', 'finding_logits', 'diagnosis_logits'):
            if key not in accumulators:
                accumulators[key] = chain[key].clone()
            else:
                accumulators[key] = accumulators[key] + chain[key]

    # Mean across views
    for key in accumulators:
        accumulators[key] = accumulators[key] / n_views
        template_chain[key] = accumulators[key]

    return template_chain
