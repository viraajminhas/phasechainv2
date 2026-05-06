"""Chain perturbation generator for AuscultPRM training.

The PRM needs balanced training data: examples of step outputs at varying
levels of correctness. Real model outputs (after pipeline training) are
mostly correct on most steps -- not enough negatives to train the PRM.

Solution: synthesize chains from ground truth, controlled by a `severity`
parameter in [0, 1]:
    severity = 0.0  -> chain perfectly matches GT (positive examples)
    severity = 0.5  -> moderate perturbations
    severity = 1.0  -> heavy perturbations (hard negatives)

We also support running the trained pipeline stochastically (Monte Carlo
dropout) for "real" chains that match the inference distribution.

Each "chain" is a dict with the same shape AuscultPRM.encode_step_outputs()
expects. Step labels (binary 0/1 per step) are computed by comparing the
chain's outputs to ground truth in the batch.
"""

from __future__ import annotations
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from data.cycle_segment import boundary_iou


IGNORE_INDEX = -100


# -----------------------------------------------------------------------------
# Logit/label perturbation primitives
# -----------------------------------------------------------------------------

def labels_to_logits(labels: torch.Tensor, n_classes: int, confidence: float = 5.0) -> torch.Tensor:
    """Hard label -> peaky logit. labels [B] -> [B, n_classes]; works for [B, N] too."""
    safe = labels.clamp(min=0).long()
    one_hot = F.one_hot(safe, num_classes=n_classes).float()
    return one_hot * confidence


def perturb_logits(logits: torch.Tensor, severity: float, noise_scale: float = 4.0) -> torch.Tensor:
    """Add Gaussian noise to logits. severity=0 keeps them clean; severity=1 makes them ~uniform."""
    if severity <= 0.0:
        return logits
    return logits + torch.randn_like(logits) * severity * noise_scale


def jitter_cycle_boundaries(
    starts: torch.Tensor, ends: torch.Tensor, mask: torch.Tensor, jitter_sec: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Uniform [-jitter_sec, jitter_sec] noise on valid cycle boundaries."""
    if jitter_sec <= 0.0:
        return starts, ends
    noise = (torch.rand_like(starts) * 2.0 - 1.0) * jitter_sec
    mask_f = mask.float()
    return starts + noise * mask_f, ends + noise * mask_f


# -----------------------------------------------------------------------------
# Synthesize a single chain from GT + severity
# -----------------------------------------------------------------------------

def synthesize_chain_from_gt(
    batch: Dict[str, torch.Tensor],
    severity: float,
    n_findings: int,
    n_diagnoses: int,
    jitter_max_sec: float = 0.5,
    confidence: float = 5.0,
) -> Dict[str, torch.Tensor]:
    """Build a chain by perturbing GT step outputs by `severity` in [0, 1].

    Returns a dict matching the keys AuscultPRM.encode_step_outputs() expects:
      quality_logits   : [B, 2]
      cycle_starts_sec : [B, N]
      cycle_ends_sec   : [B, N]
      cycle_mask       : [B, N] bool
      pred_iou         : [B]   recomputed against GT cycles
      finding_logits   : [B, N, n_findings]
      diagnosis_logits : [B, n_diagnoses]
    """
    severity = float(max(0.0, min(severity, 1.0)))

    quality_logits = labels_to_logits(batch['quality'], n_classes=2, confidence=confidence)
    quality_logits = perturb_logits(quality_logits, severity)

    diagnosis_logits = labels_to_logits(batch['diagnosis'], n_classes=n_diagnoses, confidence=confidence)
    diagnosis_logits = perturb_logits(diagnosis_logits, severity)

    safe_findings = batch['cycle_findings'].clamp(min=0)                 # [B, N]
    finding_logits = labels_to_logits(safe_findings, n_classes=n_findings, confidence=confidence)
    finding_logits = perturb_logits(finding_logits, severity)
    finding_logits = finding_logits * batch['cycle_mask'].unsqueeze(-1).float()   # zero out padding

    new_starts, new_ends = jitter_cycle_boundaries(
        batch['cycle_starts_sec'], batch['cycle_ends_sec'], batch['cycle_mask'],
        jitter_sec=jitter_max_sec * severity,
    )

    # Recompute IoU per element vs GT cycles (loop over batch is fine; B=16-ish)
    B, N = batch['cycle_mask'].shape
    pred_iou = torch.zeros(B, dtype=torch.float32, device=new_starts.device)
    for b in range(B):
        m = batch['cycle_mask'][b]
        if not m.any():
            continue
        gt = list(zip(batch['cycle_starts_sec'][b][m].tolist(), batch['cycle_ends_sec'][b][m].tolist()))
        pred = list(zip(new_starts[b][m].tolist(), new_ends[b][m].tolist()))
        pred_iou[b] = boundary_iou(pred, gt)

    return {
        'quality_logits':   quality_logits,
        'finding_logits':   finding_logits,
        'diagnosis_logits': diagnosis_logits,
        'cycle_starts_sec': new_starts,
        'cycle_ends_sec':   new_ends,
        'cycle_mask':       batch['cycle_mask'].clone(),
        'pred_iou':         pred_iou,
    }


# -----------------------------------------------------------------------------
# Step labels (binary 0/1 per step) by comparing chain vs GT
# -----------------------------------------------------------------------------

def step_labels_for_chain(
    chain: Dict[str, torch.Tensor],
    batch: Dict[str, torch.Tensor],
    iou_threshold: float = 0.5,
    finding_acc_threshold: float = 0.7,
) -> torch.Tensor:
    """Returns [B, 4] long: 1 = step output is correct, 0 = incorrect.

    Step thresholds reflect what we'd consider "good enough":
      step1 quality:    exact match against GT quality label
      step2 cycles:     IoU vs GT cycles >= iou_threshold
      step3 findings:   per-cycle finding accuracy on valid cycles >= finding_acc_threshold
      step4 diagnosis:  exact argmax match against GT diagnosis
    """
    quality_pred = chain['quality_logits'].argmax(dim=-1)               # [B]
    step1 = (quality_pred == batch['quality']).long()

    step2 = (chain['pred_iou'] >= iou_threshold).long()

    finding_pred = chain['finding_logits'].argmax(dim=-1)               # [B, N]
    valid = batch['cycle_findings'] != IGNORE_INDEX                     # [B, N]
    correct = (finding_pred == batch['cycle_findings']) & valid         # [B, N]
    n_valid = valid.sum(dim=1).clamp(min=1).float()
    finding_acc = correct.sum(dim=1).float() / n_valid                  # [B]
    step3 = (finding_acc >= finding_acc_threshold).long()

    diagnosis_pred = chain['diagnosis_logits'].argmax(dim=-1)
    step4 = (diagnosis_pred == batch['diagnosis']).long()

    return torch.stack([step1, step2, step3, step4], dim=1)             # [B, 4]


# -----------------------------------------------------------------------------
# Generate K chains for a batch
# -----------------------------------------------------------------------------

DEFAULT_SEVERITIES = (0.0, 0.05, 0.15, 0.30, 0.50, 0.70, 0.85, 1.00)


def make_real_training_chains(
    pipeline,
    batch: Dict[str, torch.Tensor],
    n_chains: int = 8,
) -> List[Tuple[Dict[str, torch.Tensor], torch.Tensor]]:
    """Generate K *real* chains by running the pipeline N times with MC dropout.

    Each chain has the actual failure distribution of the trained pipeline,
    which is what the PRM sees at inference -- avoids the train/test distribution
    mismatch of pure-synthetic chains.

    Pipeline must be in eval() mode (dropout layers re-enabled by run_chain
    when sample=True). Returns same shape as make_training_chains.
    """
    from inference.reasoning_chain import run_chain
    out: List[Tuple[Dict[str, torch.Tensor], torch.Tensor]] = []
    for _ in range(n_chains):
        chain = run_chain(pipeline, batch, sample=True)
        labels = step_labels_for_chain(chain, batch)
        out.append((chain, labels))
    return out


def make_mixed_training_chains(
    pipeline,
    batch: Dict[str, torch.Tensor],
    n_findings: int,
    n_diagnoses: int,
    n_chains: int = 8,
    n_real: Optional[int] = None,
    severities: Optional[Sequence[float]] = None,
) -> List[Tuple[Dict[str, torch.Tensor], torch.Tensor]]:
    """Mix of real (MC-dropout) chains and synthesized perturbations.

    n_real chains come from the pipeline's actual failure distribution;
    the remaining n_chains - n_real are synthesized at high severity to ensure
    the PRM sees enough hard negatives even when the pipeline is mostly correct.

    Default: half real, half synthesized at severities {0.5, 0.7, 0.85, 1.0}.
    """
    if n_real is None:
        n_real = n_chains // 2
    if severities is None:
        # Use only mid-to-high severities for the synthesized half
        severities = [0.5, 0.7, 0.85, 1.0][: max(0, n_chains - n_real)]

    chains = make_real_training_chains(pipeline, batch, n_chains=n_real)
    for sev in severities[: n_chains - n_real]:
        chain = synthesize_chain_from_gt(batch, severity=sev,
                                         n_findings=n_findings, n_diagnoses=n_diagnoses)
        labels = step_labels_for_chain(chain, batch)
        chains.append((chain, labels))
    return chains


def make_training_chains(
    batch: Dict[str, torch.Tensor],
    n_findings: int,
    n_diagnoses: int,
    n_chains: int = 8,
    severities: Optional[Sequence[float]] = None,
) -> List[Tuple[Dict[str, torch.Tensor], torch.Tensor]]:
    """For each batch, return a list of (chain, step_labels) pairs.

    Default severities sweep from 0 (matches GT) to 1 (heavy perturbation),
    giving the PRM a balanced mix of positives and negatives across the
    severity spectrum.
    """
    if severities is None:
        severities = list(DEFAULT_SEVERITIES[:n_chains])
    elif len(severities) > n_chains:
        severities = severities[:n_chains]
    elif len(severities) < n_chains:
        severities = list(severities) + [1.0] * (n_chains - len(severities))

    out: List[Tuple[Dict[str, torch.Tensor], torch.Tensor]] = []
    for sev in severities:
        chain = synthesize_chain_from_gt(batch, severity=sev, n_findings=n_findings, n_diagnoses=n_diagnoses)
        labels = step_labels_for_chain(chain, batch)
        out.append((chain, labels))
    return out


if __name__ == '__main__':
    """Smoke test: generate K chains and inspect step-label distributions."""
    torch.manual_seed(0)
    B, N = 4, 24
    n_find, n_diag = 4, 8

    batch = {
        'audio':            torch.zeros(B, 320000),
        'cycle_starts_sec': torch.tensor([[1.0, 3.0, 5.0, 7.0] + [-1.0] * (N - 4)] * B),
        'cycle_ends_sec':   torch.tensor([[2.5, 4.5, 6.5, 8.5] + [-1.0] * (N - 4)] * B),
        'cycle_mask':       torch.zeros(B, N, dtype=torch.bool),
        'cycle_findings':   torch.full((B, N), IGNORE_INDEX, dtype=torch.long),
        'quality':          torch.tensor([1, 0, 1, 1]),
        'diagnosis':        torch.tensor([2, 5, 0, 7]),
        'pred_iou':         torch.tensor([0.7, 0.5, 0.6, 0.8]),
    }
    batch['cycle_mask'][:, :4] = True
    batch['cycle_findings'][:, :4] = torch.tensor([[0, 1, 2, 0]] * B)

    chains = make_training_chains(batch, n_find, n_diag, n_chains=8)
    print(f'{len(chains)} chains generated')
    print(f'\nSeverity     | step1  step2  step3  step4   (mean over batch)')
    for i, (chain, labels) in enumerate(chains):
        sev = DEFAULT_SEVERITIES[i]
        means = labels.float().mean(dim=0).tolist()
        print(f'  sev={sev:.2f}    | {means[0]:.2f}   {means[1]:.2f}   {means[2]:.2f}   {means[3]:.2f}')
    print('\nExpected: severity 0 -> all 1.0, severity 1 -> mostly 0 (especially step3/step4)')
