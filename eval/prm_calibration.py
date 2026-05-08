"""PRM calibration evaluation -- the real significance tests for the paper.

Tests three independent claims:

  1. PRM scores are calibrated to step correctness.
     Metric: per-step AUROC (PRM score vs binary correctness label).
     Significance: bootstrap 95% CI; an AUROC CI strictly above 0.5 is the
     evidence that PRM is informative. We also report a one-sided p-value
     under H0: AUROC = 0.5.

  2. PRM-guided abstention is better than random abstention at matched coverage.
     Metric: accuracy on retained recordings at coverage levels {0.9, 0.7, 0.5}.
     Significance: paired permutation test against random abstention at the
     SAME coverage (resample which items are kept under each system).

  3. PRM correctly identifies the failing step in failed chains.
     Metric: attribution accuracy on the subset of failed chains.
     Significance: one-sided binomial test against chance = 1/n_steps.

Reuses the same data-collection code as run_eval.py so numbers match exactly.

Usage:
    python -m eval.prm_calibration lung \\
        --pipeline-ckpt 'checkpoints/icbhi_v7_seed42/epoch=20-finding_acc=0.765.ckpt' \\
        --prm-ckpt 'checkpoints/icbhi_prm/epoch=13-prm_loss=0.287.ckpt' \\
        --best-of-n 8
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score
from tqdm.auto import tqdm

from training.train_classifier import build_cfg
from training.train_prm import load_pipeline as load_pipeline_state
from data.dataloaders import PhaseVerifyDataModule
from eval.run_eval import load_prm, collect_best_of_n
from eval.bootstrap import bootstrap_indices


STEP_NAMES = ['step1_quality', 'step2_segmentation', 'step3_finding', 'step4_diagnosis']


# ---------------------------------------------------------------------------
# Claim 1: per-step AUROC of PRM score vs correctness
# ---------------------------------------------------------------------------

def per_step_auroc(prm_scores: np.ndarray, step_labels: np.ndarray) -> Dict:
    """prm_scores: [N, 4] in [0,1]; step_labels: [N, 4] binary correctness.
    Returns per-step AUROC + macro AUROC."""
    out = {}
    aurocs = []
    for i in range(4):
        y, s = step_labels[:, i], prm_scores[:, i]
        if y.sum() == 0 or y.sum() == len(y):
            out[STEP_NAMES[i]] = float('nan')
            aurocs.append(float('nan'))
            continue
        a = float(roc_auc_score(y, s))
        out[STEP_NAMES[i]] = a
        aurocs.append(a)
    valid = [v for v in aurocs if not np.isnan(v)]
    out['macro'] = float(np.mean(valid)) if valid else float('nan')
    return out


def bootstrap_per_step_auroc(
    prm_scores: np.ndarray, step_labels: np.ndarray,
    n_boot: int = 1000, seed: int = 42,
) -> Dict:
    n = len(prm_scores)
    idx = bootstrap_indices(n, n_boot=n_boot, seed=seed)
    samples = {k: [] for k in STEP_NAMES + ['macro']}
    for boot_idx in idx:
        m = per_step_auroc(prm_scores[boot_idx], step_labels[boot_idx])
        for k in samples:
            samples[k].append(m[k])
    out = {}
    for k, vals in samples.items():
        a = np.asarray(vals, dtype=np.float64)
        finite = a[np.isfinite(a)]
        if len(finite) == 0:
            out[k] = {'mean': float('nan'), 'lo': float('nan'), 'hi': float('nan'),
                      'p_above_0.5': float('nan')}
            continue
        out[k] = {
            'mean': float(finite.mean()),
            'lo':   float(np.percentile(finite, 2.5)),
            'hi':   float(np.percentile(finite, 97.5)),
            # One-sided permutation p-value under H0: AUROC = 0.5.
            # Approximated as the bootstrap fraction <= 0.5; this is the
            # achieved significance level (ASL) interpretation.
            'p_above_0.5': float((finite <= 0.5).mean()),
        }
    return out


# ---------------------------------------------------------------------------
# Claim 2: PRM abstention vs random abstention at matched coverage
# ---------------------------------------------------------------------------

def chain_confidence(prm_scores: np.ndarray) -> np.ndarray:
    """Confidence per recording = min PRM step score (the weakest link)."""
    return prm_scores.min(axis=-1)


def accuracy_at_coverage_prm(
    confidence: np.ndarray, correct: np.ndarray, coverage: float,
) -> float:
    """Keep the top `coverage` fraction by PRM confidence; return accuracy on kept."""
    n_keep = max(1, int(round(coverage * len(confidence))))
    threshold_idx = np.argsort(-confidence)[:n_keep]
    return float(correct[threshold_idx].mean())


def accuracy_at_coverage_random(
    correct: np.ndarray, coverage: float, rng: np.random.Generator,
) -> float:
    """Keep a random `coverage` fraction; return accuracy on kept."""
    n_keep = max(1, int(round(coverage * len(correct))))
    keep = rng.choice(len(correct), size=n_keep, replace=False)
    return float(correct[keep].mean())


def permutation_prm_vs_random(
    confidence: np.ndarray, correct: np.ndarray, coverage: float,
    n_perm: int = 10000, seed: int = 42,
) -> Dict:
    """One-sided permutation test: H1 = PRM-abstention beats random-abstention
    at the given coverage. Permutation distribution is built by drawing
    n_perm random kept-subsets of the same size."""
    rng = np.random.default_rng(seed)
    prm_acc = accuracy_at_coverage_prm(confidence, correct, coverage)
    n = len(correct)
    n_keep = max(1, int(round(coverage * n)))

    rand_accs = np.empty(n_perm, dtype=np.float64)
    for i in range(n_perm):
        keep = rng.choice(n, size=n_keep, replace=False)
        rand_accs[i] = correct[keep].mean()

    # One-sided p: P(random_acc >= prm_acc)
    p = (np.sum(rand_accs >= prm_acc - 1e-12) + 1) / (n_perm + 1)
    return {
        'coverage':         coverage,
        'n_kept':           n_keep,
        'prm_accuracy':     prm_acc,
        'random_acc_mean':  float(rand_accs.mean()),
        'random_acc_std':   float(rand_accs.std()),
        'random_acc_95':    float(np.percentile(rand_accs, 95)),
        'p_value':          float(p),
        'lift_over_random': float(prm_acc - rand_accs.mean()),
    }


# ---------------------------------------------------------------------------
# Claim 3: Per-step error attribution accuracy
# ---------------------------------------------------------------------------

def attribution_test(
    prm_scores: np.ndarray, step_labels: np.ndarray,
) -> Dict:
    """For chains where any step is wrong, does the lowest PRM score correspond
    to a wrong step? Reported as accuracy + binomial p-value vs chance=1/4."""
    is_wrong = (step_labels == 0)                  # [N, 4] -- True where the step is incorrect
    chain_failed = is_wrong.any(axis=1)            # [N] -- True if any step is wrong
    n_failed = int(chain_failed.sum())
    if n_failed == 0:
        return {'n_failed_chains': 0, 'attribution_accuracy': float('nan'),
                'p_value_vs_chance': float('nan'), 'chance': 0.25}

    # On failed chains, PRM's "blame" = argmin score
    blame = prm_scores[chain_failed].argmin(axis=1)              # [n_failed]
    failed_steps = is_wrong[chain_failed]                        # [n_failed, 4]
    # Correct attribution if the blamed step is actually wrong
    correct_attribution = failed_steps[np.arange(n_failed), blame]  # [n_failed] bool

    n_correct = int(correct_attribution.sum())
    acc = n_correct / n_failed
    chance = 1.0 / 4.0
    binom = binomtest(n_correct, n_failed, p=chance, alternative='greater')
    return {
        'n_failed_chains':     n_failed,
        'n_correct_attributions': n_correct,
        'attribution_accuracy': acc,
        'chance':              chance,
        'p_value_vs_chance':   float(binom.pvalue),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument('dataset', choices=['lung', 'heart'])
    p.add_argument('--pipeline-ckpt', required=True)
    p.add_argument('--prm-ckpt', required=True)
    p.add_argument('--best-of-n', type=int, default=8)
    p.add_argument('--n-perm', type=int, default=10000)
    p.add_argument('--n-boot', type=int, default=1000)
    p.add_argument('--coverages', nargs='+', type=float, default=[0.9, 0.7, 0.5])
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

    print('\nCollecting PRM best-of-N + step labels...')
    bon = collect_best_of_n(pipeline, prm, test_loader, n=args.best_of_n, device=device)
    prm_scores = bon['prm_scores'].numpy()                       # [N, 4]
    step_labels = np.stack([bon['step_labels'][k].numpy() for k in
                            ('step1', 'step2', 'step3', 'step4')], axis=1)  # [N, 4]
    diag_correct = (bon['diag_preds'] == bon['diag_targets']).numpy().astype(np.int32)
    confidence = chain_confidence(prm_scores)

    results = {
        'n_test_recordings': int(len(prm_scores)),
        'best_of_n':         args.best_of_n,
    }

    # ---- Claim 1: per-step AUROC ----
    print('\n========== CLAIM 1: PRM step scores are calibrated to correctness ==========')
    print('         (per-step AUROC of PRM score vs binary step correctness)')
    auroc_pt = per_step_auroc(prm_scores, step_labels)
    auroc_ci = bootstrap_per_step_auroc(prm_scores, step_labels, n_boot=args.n_boot)
    results['per_step_auroc'] = auroc_pt
    results['per_step_auroc_ci'] = auroc_ci
    print(f'  {"step":<22} {"AUROC":>7} {"95% CI":>20}  p (>0.5)')
    for k in STEP_NAMES + ['macro']:
        ci = auroc_ci[k]
        print(f'  {k:<22} {ci["mean"]:>7.3f}  '
              f'({ci["lo"]:.3f}, {ci["hi"]:.3f})    {ci["p_above_0.5"]:.4f}')

    # ---- Claim 2: PRM abstention vs random ----
    print('\n========== CLAIM 2: PRM-guided abstention beats random abstention ==========')
    print('         (one-sided permutation test at matched coverage)')
    abstention_results = {}
    for cov in args.coverages:
        r = permutation_prm_vs_random(
            confidence, diag_correct, coverage=cov, n_perm=args.n_perm,
        )
        abstention_results[f'coverage_{cov:.2f}'] = r
        print(f'  coverage={cov:.2f}  PRM_acc={r["prm_accuracy"]:.4f}  '
              f'random_acc={r["random_acc_mean"]:.4f}±{r["random_acc_std"]:.4f}  '
              f'lift={r["lift_over_random"]:+.4f}  p={r["p_value"]:.5f}')
    results['abstention'] = abstention_results

    # ---- Claim 3: per-step error attribution ----
    print('\n========== CLAIM 3: PRM identifies the failing step in failed chains ==========')
    print('         (one-sided binomial test vs chance=0.25)')
    attr = attribution_test(prm_scores, step_labels)
    results['attribution'] = attr
    print(f'  Failed chains:        {attr["n_failed_chains"]}')
    print(f'  Correct attributions: {attr["n_correct_attributions"]} / {attr["n_failed_chains"]}')
    print(f'  Attribution accuracy: {attr["attribution_accuracy"]:.3f}  (chance: {attr["chance"]:.3f})')
    print(f'  p-value (one-sided):  {attr["p_value_vs_chance"]:.5f}')

    # Save
    out_path = args.out or f'results/{cfg.dataset.name}_prm_calibration.json'
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f'\nSaved: {out_path}')


if __name__ == '__main__':
    main()
