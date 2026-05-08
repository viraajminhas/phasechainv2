"""Cycle-level PRM-guided abstention test for the ICBHI primary metric.

Tests Claim 2 on the right metric: each cycle inherits its parent recording's
PRM step3 (finding) score, and we measure how the ICBHI 4-class score changes
when we keep the top-confidence X% of cycles vs random X%.

Why this test was needed:
- prm_calibration.py tested abstention on the 8-class recording diagnosis,
  where the baseline is already 94% -- too little error mass to beat random
  with n=381 recordings.
- ICBHI cycle-level finding has ~49% baseline error and ~2756 cycles, so
  statistical power for the permutation test is much higher.

Granularity note: PRM produces one score per RECORDING (4 steps), so
all cycles in the same recording share the same step3 confidence. This is
"recording-level abstention measured on cycle-level ICBHI" -- still
principled, but coarser than per-cycle scoring would be.

Usage:
    python -m eval.cycle_abstention lung \\
        --pipeline-ckpt 'checkpoints/icbhi_v7_seed42/epoch=20-finding_acc=0.765.ckpt' \\
        --prm-ckpt 'checkpoints/icbhi_prm/epoch=13-prm_loss=0.287.ckpt' \\
        --best-of-n 8 --n-perm 10000
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from training.train_classifier import build_cfg
from training.train_prm import load_pipeline as load_pipeline_state
from data.dataloaders import PhaseVerifyDataModule
from inference.reasoning_chain import run_chain
from inference.best_of_n import best_of_n
from eval.run_eval import load_prm
from eval.icbhi_score import icbhi_score


# ---------------------------------------------------------------------------
# Collect cycle-level predictions WITH recording linkage
# ---------------------------------------------------------------------------

@torch.no_grad()
def collect_cycle_with_recording_ids(
    pipeline, prm, dataloader, n: int = 8, device: str = 'cuda',
) -> Dict:
    """Returns per-cycle finding preds + targets, each labeled with parent recording_id.
    Also returns per-recording PRM step scores from best-of-N inference."""
    pipeline.eval().to(device)
    prm.eval().to(device)

    all_finding_preds: List[np.ndarray] = []
    all_finding_targets: List[np.ndarray] = []
    all_cycle_recording_ids: List[List] = []
    rec_to_prm_scores: Dict = {}                 # recording_id -> [4]

    for batch in tqdm(dataloader, desc='collect cycle+rec'):
        batch_on_dev = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}

        # Deterministic chain for cycle finding predictions
        det_chain = run_chain(pipeline, batch_on_dev, sample=False)
        finding_pred = det_chain['finding_logits'].argmax(dim=-1).cpu()    # [B, max_cycles]
        cycle_findings = batch['cycle_findings']                            # [B, max_cycles]
        cycle_mask = batch['cycle_mask']                                    # [B, max_cycles]

        # PRM scores from best-of-N (per recording)
        bon = best_of_n(pipeline, prm, batch_on_dev, n=n)
        prm_scores = bon['best_scores'].cpu().numpy()                       # [B, 4]

        rids = batch['recording_id']
        for b in range(finding_pred.shape[0]):
            rid = rids[b]
            rec_to_prm_scores[rid] = prm_scores[b]
            valid_mask = cycle_mask[b].bool() & (cycle_findings[b] != -100)
            if not valid_mask.any():
                continue
            preds_b = finding_pred[b][valid_mask].numpy()
            tgts_b = cycle_findings[b][valid_mask].numpy()
            all_finding_preds.append(preds_b)
            all_finding_targets.append(tgts_b)
            all_cycle_recording_ids.append([rid] * len(preds_b))

    finding_preds = np.concatenate(all_finding_preds)
    finding_targets = np.concatenate(all_finding_targets)
    cycle_rids = np.array([r for sub in all_cycle_recording_ids for r in sub], dtype=object)

    return {
        'finding_preds':       finding_preds,
        'finding_targets':     finding_targets,
        'cycle_recording_ids': cycle_rids,
        'rec_to_prm_scores':   rec_to_prm_scores,
    }


# ---------------------------------------------------------------------------
# Abstention test on ICBHI score
# ---------------------------------------------------------------------------

def icbhi_at_coverage_prm(
    finding_preds: np.ndarray, finding_targets: np.ndarray,
    cycle_confidence: np.ndarray, coverage: float,
) -> float:
    """Keep cycles in the top `coverage` fraction by confidence, return ICBHI score."""
    n_keep = max(1, int(round(coverage * len(cycle_confidence))))
    # Highest-confidence cycles kept
    keep_idx = np.argsort(-cycle_confidence)[:n_keep]
    return float(icbhi_score(finding_preds[keep_idx], finding_targets[keep_idx])['icbhi_score'])


def icbhi_at_coverage_random(
    finding_preds: np.ndarray, finding_targets: np.ndarray,
    coverage: float, rng: np.random.Generator,
) -> float:
    n_keep = max(1, int(round(coverage * len(finding_preds))))
    keep_idx = rng.choice(len(finding_preds), size=n_keep, replace=False)
    return float(icbhi_score(finding_preds[keep_idx], finding_targets[keep_idx])['icbhi_score'])


def permutation_prm_vs_random_cycle(
    finding_preds: np.ndarray, finding_targets: np.ndarray,
    cycle_confidence: np.ndarray, coverage: float,
    n_perm: int = 10000, seed: int = 42,
) -> Dict:
    rng = np.random.default_rng(seed)
    prm_score = icbhi_at_coverage_prm(finding_preds, finding_targets, cycle_confidence, coverage)
    n = len(finding_preds)
    n_keep = max(1, int(round(coverage * n)))

    rand_scores = np.empty(n_perm, dtype=np.float64)
    for i in range(n_perm):
        keep = rng.choice(n, size=n_keep, replace=False)
        rand_scores[i] = icbhi_score(finding_preds[keep], finding_targets[keep])['icbhi_score']

    p = (np.sum(rand_scores >= prm_score - 1e-12) + 1) / (n_perm + 1)
    return {
        'coverage':         coverage,
        'n_kept':           n_keep,
        'prm_icbhi':        prm_score,
        'random_icbhi_mean': float(rand_scores.mean()),
        'random_icbhi_std':  float(rand_scores.std()),
        'random_icbhi_95':   float(np.percentile(rand_scores, 95)),
        'lift_over_random': float(prm_score - rand_scores.mean()),
        'p_value':          float(p),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument('dataset', choices=['lung', 'heart'])
    p.add_argument('--pipeline-ckpt', required=True)
    p.add_argument('--prm-ckpt', required=True)
    p.add_argument('--best-of-n', type=int, default=8)
    p.add_argument('--n-perm', type=int, default=10000)
    p.add_argument('--coverages', nargs='+', type=float, default=[0.9, 0.7, 0.5])
    p.add_argument('--prm-step', type=int, default=2,
                   help='Which PRM step score to use for cycle confidence: 0..3 (default 2 = step3 finding)')
    p.add_argument('--out', default=None)
    args = p.parse_args()

    cfg = build_cfg(args.dataset)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    print(f'Loading pipeline: {args.pipeline_ckpt}')
    pipeline = load_pipeline_state(cfg, args.pipeline_ckpt)
    print(f'Loading PRM:      {args.prm_ckpt}')
    prm = load_prm(cfg, args.prm_ckpt)

    dm = PhaseVerifyDataModule(
        dataset_name=cfg.dataset.name,
        batch_size=int(cfg.training.batch_size),
        num_workers=int(cfg.training.num_workers),
        max_cycles=int(cfg.cycle.max_cycles),
        n_phase_bins=int(cfg.cycle.n_phase_bins),
    )
    dm.setup()
    test_loader = dm.val_dataloader()
    print(f'Test set size (recordings): {len(test_loader.dataset)}')

    print('\nCollecting cycle predictions + per-recording PRM scores...')
    data = collect_cycle_with_recording_ids(
        pipeline, prm, test_loader, n=args.best_of_n, device=device,
    )
    finding_preds = data['finding_preds']
    finding_targets = data['finding_targets']
    cycle_rids = data['cycle_recording_ids']
    rec_to_prm = data['rec_to_prm_scores']

    print(f'Total cycles after masking: {len(finding_preds)}')

    # Build per-cycle confidence: PRM step score for the parent recording
    cycle_confidence = np.array([
        float(rec_to_prm[rid][args.prm_step]) for rid in cycle_rids
    ])
    step_name = ['quality', 'segmentation', 'finding', 'diagnosis'][args.prm_step]
    print(f'Using PRM step {args.prm_step} ({step_name}) score as cycle confidence')
    print(f'Confidence distribution: min={cycle_confidence.min():.3f} '
          f'mean={cycle_confidence.mean():.3f} max={cycle_confidence.max():.3f}')

    # Baseline ICBHI (full coverage)
    base = icbhi_score(finding_preds, finding_targets)
    print(f'\nBaseline ICBHI (cov=1.0): {base["icbhi_score"]:.4f}  '
          f'(Sp {base["specificity"]:.3f} / Se {base["sensitivity"]:.3f})')

    # ---- Cycle-level abstention permutation test ----
    print(f'\n========== CYCLE-LEVEL ABSTENTION (ICBHI score) ==========')
    print('         (one-sided permutation test: PRM-ranked vs random retention)')
    results = {
        'n_test_cycles':    int(len(finding_preds)),
        'baseline_icbhi':   base,
        'prm_step_used':    int(args.prm_step),
        'best_of_n':        args.best_of_n,
        'coverages':        {},
    }
    for cov in args.coverages:
        r = permutation_prm_vs_random_cycle(
            finding_preds, finding_targets, cycle_confidence,
            coverage=cov, n_perm=args.n_perm,
        )
        results['coverages'][f'coverage_{cov:.2f}'] = r
        print(f'  cov={cov:.2f}  PRM_ICBHI={r["prm_icbhi"]:.4f}  '
              f'rand={r["random_icbhi_mean"]:.4f}±{r["random_icbhi_std"]:.4f}  '
              f'lift={r["lift_over_random"]:+.4f}  p={r["p_value"]:.5f}')

    out_path = args.out or f'results/{cfg.dataset.name}_cycle_abstention.json'
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f'\nSaved: {out_path}')


if __name__ == '__main__':
    main()
