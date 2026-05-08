"""Paired permutation test for PRM-gated vs argmax baseline.

For each test recording (or cycle), we compare two predictions:
  - Baseline:  deterministic chain, argmax of finding/diagnosis logits
  - PRM-gated: best-of-N chains scored by PRM, argmax of best chain

The paired permutation test answers: is the difference in means statistically
significant, accounting for the fact that the same recording was scored by
both systems? Standard approach for comparing systems on a shared test set
(Yeh 2000, Riezler & Maxwell 2005).

Procedure:
  1. Compute observed difference  d_obs = metric(PRM) - metric(baseline)
  2. For each of B permutations: randomly swap baseline/PRM labels per recording,
     recompute the metric difference d_b
  3. p-value = fraction of |d_b| >= |d_obs|

Usage:
    python -m eval.paired_permutation lung \\
        --pipeline-ckpt checkpoints/icbhi_v7_seed42/<best>.ckpt \\
        --prm-ckpt checkpoints/icbhi_prm/<best>.ckpt \\
        --best-of-n 8 --n-perm 10000
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
from tqdm.auto import tqdm

from training.train_classifier import build_cfg
from training.train_prm import load_pipeline as load_pipeline_state
from data.dataloaders import PhaseVerifyDataModule
from eval.run_eval import load_prm, collect_deterministic, collect_best_of_n
from eval.icbhi_score import icbhi_score
from eval.circor_score import circor_murmur_score


def _icbhi(preds: np.ndarray, targets: np.ndarray) -> float:
    return float(icbhi_score(preds, targets)['icbhi_score'])


def _circor(preds: np.ndarray, targets: np.ndarray) -> float:
    return float(circor_murmur_score(preds, targets)['weighted_accuracy'])


def paired_permutation_test(
    preds_a: np.ndarray, preds_b: np.ndarray, targets: np.ndarray,
    metric_fn, n_perm: int = 10000, seed: int = 42,
) -> Dict:
    """Two-sided paired permutation test.

    For each item, we have two predictions (system A vs system B) and one target.
    Permutation: with prob 0.5, swap the predictions for that item, recompute
    metric_fn(A_perm) - metric_fn(B_perm). p = fraction of |perm diffs| >= |obs|.
    """
    rng = np.random.default_rng(seed)
    n = len(targets)
    assert len(preds_a) == n and len(preds_b) == n
    metric_a = metric_fn(preds_a, targets)
    metric_b = metric_fn(preds_b, targets)
    d_obs = metric_a - metric_b

    diffs = np.empty(n_perm, dtype=np.float64)
    for i in tqdm(range(n_perm), desc='permutation', leave=False):
        swap = rng.integers(0, 2, size=n).astype(bool)
        perm_a = np.where(swap, preds_b, preds_a)
        perm_b = np.where(swap, preds_a, preds_b)
        diffs[i] = metric_fn(perm_a, targets) - metric_fn(perm_b, targets)

    extreme = np.sum(np.abs(diffs) >= np.abs(d_obs) - 1e-12)
    p_value = (extreme + 1) / (n_perm + 1)        # +1 smoothing to avoid p=0

    return {
        'metric_a':       metric_a,
        'metric_b':       metric_b,
        'observed_diff':  d_obs,
        'p_value':        float(p_value),
        'n_perm':         n_perm,
        'n_items':        n,
        'perm_mean':      float(diffs.mean()),
        'perm_std':       float(diffs.std()),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument('dataset', choices=['lung', 'heart'])
    p.add_argument('--pipeline-ckpt', required=True)
    p.add_argument('--prm-ckpt', required=True)
    p.add_argument('--best-of-n', type=int, default=8)
    p.add_argument('--n-perm', type=int, default=10000)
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
    print(f'Test set size: {len(test_loader.dataset)}')

    # Deterministic baseline (single argmax chain)
    print('\n[1/2] Collecting deterministic baseline...')
    det = collect_deterministic(pipeline, test_loader, device=device)
    # PRM-gated (best-of-N stochastic chains scored by PRM)
    print('\n[2/2] Collecting PRM best-of-N...')
    bon = collect_best_of_n(pipeline, prm, test_loader, n=args.best_of_n, device=device)

    results: Dict = {}

    if args.dataset == 'lung':
        # ICBHI cycle-level finding (4-class) is the primary metric
        # Note: PRM operates on chains so finding predictions might be the same
        # across deterministic and BoN unless dropout in the head changes them.
        # We test on diagnosis (8-class recording-level) which DOES vary across chains.
        print('\n========== ICBHI: cycle finding (4-class, primary) ==========')
        det_finding = det['finding_preds'].numpy()
        det_finding_t = det['finding_targets'].numpy()
        # Note: BoN doesn't expose per-cycle finding predictions in current run_eval,
        # so we report cycle-finding deterministic only and run permutation on diagnosis.
        sc_det = icbhi_score(det_finding, det_finding_t)
        print(f'  Deterministic ICBHI: {sc_det["icbhi_score"]:.4f}')
        results['icbhi_finding_det'] = sc_det

        # Recording-level diagnosis: the metric where PRM-gated should help
        print('\n========== ICBHI: recording diagnosis (8-class) — PERMUTATION TEST ==========')
        det_diag = det['diag_preds'].numpy()
        bon_diag = bon['diag_preds'].numpy()
        diag_t = det['diag_targets'].numpy()
        # 8-class accuracy as the metric
        acc_metric = lambda p, t: float((p == t).mean())
        perm_diag = paired_permutation_test(
            preds_a=bon_diag, preds_b=det_diag, targets=diag_t,
            metric_fn=acc_metric, n_perm=args.n_perm,
        )
        results['diag_permutation'] = perm_diag
        print(f'  Baseline (det) acc:  {perm_diag["metric_b"]:.4f}')
        print(f'  PRM-gated acc:       {perm_diag["metric_a"]:.4f}')
        print(f'  Observed diff:       {perm_diag["observed_diff"]:+.4f}')
        print(f'  p-value (paired):    {perm_diag["p_value"]:.5f}  (n_perm={args.n_perm})')

    elif args.dataset == 'heart':
        print('\n========== CirCor: weighted murmur accuracy — PERMUTATION TEST ==========')
        det_diag = det['diag_preds'].numpy()
        bon_diag = bon['diag_preds'].numpy()
        diag_t = det['diag_targets'].numpy()
        perm = paired_permutation_test(
            preds_a=bon_diag, preds_b=det_diag, targets=diag_t,
            metric_fn=_circor, n_perm=args.n_perm,
        )
        results['circor_permutation'] = perm
        print(f'  Baseline (det) weighted-acc: {perm["metric_b"]:.4f}')
        print(f'  PRM-gated weighted-acc:      {perm["metric_a"]:.4f}')
        print(f'  Observed diff:               {perm["observed_diff"]:+.4f}')
        print(f'  p-value (paired):            {perm["p_value"]:.5f}  (n_perm={args.n_perm})')

    out_path = args.out or f'results/{cfg.dataset.name}_paired_permutation.json'
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f'\nSaved: {out_path}')


if __name__ == '__main__':
    main()
