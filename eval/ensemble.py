"""Ensemble evaluation: average predictions across multiple seed runs.

Loads each run's best checkpoint, runs deterministic inference on the test set,
and averages diagnosis logits + finding logits across the seeds. Reports both
per-seed metrics (mean +/- std) and ensemble metrics (single combined model).

Usage:
    python -m eval.ensemble lung --run-prefix icbhi_v6 --seeds 42 123 456
"""

from __future__ import annotations
import argparse
import json
import os
import re
from pathlib import Path
from typing import List

import numpy as np
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from training.train_classifier import build_cfg
from training.train_prm import load_pipeline as load_pipeline_state
from data.dataloaders import PhaseVerifyDataModule
from inference.reasoning_chain import run_chain
from eval.icbhi_score import icbhi_score, diagnosis_accuracy
from eval.circor_score import circor_murmur_score
from eval.calibration import expected_calibration_error
from eval.bootstrap import bootstrap_dict_metric, fmt_ci


def find_best_checkpoint(ckpt_dir: Path, metric_key: str = 'finding_acc') -> Path:
    """Pick checkpoint with highest metric_key in filename."""
    best_path = None
    best_score = float('-inf')
    for f in ckpt_dir.iterdir():
        if f.suffix != '.ckpt' or 'last' in f.name:
            continue
        m = re.search(rf'{metric_key}=(\d+\.\d+)', f.name)
        if m and float(m.group(1)) > best_score:
            best_score = float(m.group(1))
            best_path = f
    if best_path is None:
        # Fall back to last.ckpt
        last = ckpt_dir / 'last.ckpt'
        if last.exists():
            return last
        raise FileNotFoundError(f'No checkpoint found in {ckpt_dir}')
    return best_path


@torch.no_grad()
def collect_per_seed(pipeline, dataloader, device='cuda'):
    """Returns dict with diag_logits, finding_logits, targets."""
    pipeline.eval().to(device)
    all_diag_logits = []
    all_finding_logits = []
    all_diag_targets = []
    all_finding_targets = []
    all_finding_valid = []

    for batch in tqdm(dataloader, desc='eval'):
        batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
        chain = run_chain(pipeline, batch, sample=False)
        all_diag_logits.append(chain['diagnosis_logits'].cpu())
        all_finding_logits.append(chain['finding_logits'].cpu())
        all_diag_targets.append(batch['diagnosis'].cpu())
        all_finding_targets.append(batch['cycle_findings'].cpu())
        all_finding_valid.append((batch['cycle_findings'] != -100).cpu())

    return {
        'diag_logits':     torch.cat(all_diag_logits, dim=0),
        'finding_logits':  torch.cat(all_finding_logits, dim=0),
        'diag_targets':    torch.cat(all_diag_targets, dim=0),
        'finding_targets': torch.cat(all_finding_targets, dim=0),
        'finding_valid':   torch.cat(all_finding_valid, dim=0),
    }


def per_seed_icbhi_score(seed_data) -> float:
    valid = seed_data['finding_valid']
    fp = seed_data['finding_logits'].argmax(dim=-1)[valid].numpy()
    ft = seed_data['finding_targets'][valid].numpy()
    return icbhi_score(fp, ft)['icbhi_score']


def main():
    p = argparse.ArgumentParser()
    p.add_argument('dataset', choices=['lung', 'heart'])
    p.add_argument('--run-prefix', default='icbhi_v6')
    p.add_argument('--seeds', nargs='+', type=int, default=[42, 123, 456])
    p.add_argument('--ckpt-dir-root', default='checkpoints')
    p.add_argument('--out', default=None)
    args = p.parse_args()

    cfg = build_cfg(args.dataset)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # Build TEST dataloader (test split only -- never the held-out val)
    dm = PhaseVerifyDataModule(
        dataset_name=cfg.dataset.name,
        batch_size=int(cfg.training.batch_size),
        num_workers=int(cfg.training.num_workers),
        max_cycles=int(cfg.cycle.max_cycles),
        n_phase_bins=int(cfg.cycle.n_phase_bins),
        use_val_split=bool(getattr(cfg.training, 'use_val_split', False)),
        val_frac=float(getattr(cfg.training, 'val_frac', 0.20)),
        val_seed=int(getattr(cfg.training, 'val_seed', 42)),
    )
    dm.setup()
    test_loader = dm.test_dataloader()
    print(f'Test set size: {len(test_loader.dataset)}')

    per_seed = []
    icbhi_scores = []
    diag_logits_sum = None
    finding_logits_sum = None
    n_seeds = 0

    for seed in args.seeds:
        run_name = f'{args.run_prefix}_seed{seed}'
        ckpt_dir = Path(args.ckpt_dir_root) / run_name
        if not ckpt_dir.exists():
            print(f'[ensemble] WARNING: missing {ckpt_dir}, skipping seed {seed}')
            continue
        ckpt_path = find_best_checkpoint(ckpt_dir)
        print(f'\n--- seed {seed}: {ckpt_path.name} ---')

        pipeline = load_pipeline_state(cfg, str(ckpt_path))
        data = collect_per_seed(pipeline, test_loader, device=device)
        sc = per_seed_icbhi_score(data)
        per_seed.append({'seed': seed, 'ckpt': str(ckpt_path), 'icbhi_score': sc})
        icbhi_scores.append(sc)
        print(f'  ICBHI score: {sc:.4f}')

        if diag_logits_sum is None:
            diag_logits_sum = data['diag_logits'].clone()
            finding_logits_sum = data['finding_logits'].clone()
            ref_targets = data
        else:
            diag_logits_sum += data['diag_logits']
            finding_logits_sum += data['finding_logits']
        n_seeds += 1

    if n_seeds == 0:
        print('No seed runs found. Exiting.')
        return

    print(f'\n=== PER-SEED SUMMARY ({n_seeds} seeds) ===')
    print(f'  ICBHI scores: {[round(s, 4) for s in icbhi_scores]}')
    print(f'  Mean: {np.mean(icbhi_scores):.4f}')
    print(f'  Std:  {np.std(icbhi_scores):.4f}')
    print(f'  Min:  {np.min(icbhi_scores):.4f}')
    print(f'  Max:  {np.max(icbhi_scores):.4f}')

    print(f'\n=== ENSEMBLE (avg logits) ===')
    diag_logits_avg = diag_logits_sum / n_seeds
    finding_logits_avg = finding_logits_sum / n_seeds

    # Compute ensemble ICBHI score on findings
    valid = ref_targets['finding_valid']
    fp_ens = finding_logits_avg.argmax(dim=-1)[valid].numpy()
    ft_ens = ref_targets['finding_targets'][valid].numpy()
    ens_score = icbhi_score(fp_ens, ft_ens)
    print(f'  ICBHI score:   {ens_score["icbhi_score"]:.4f}')
    print(f'  Sensitivity:   {ens_score["sensitivity"]:.4f}')
    print(f'  Specificity:   {ens_score["specificity"]:.4f}')

    # Bootstrap CI on ensemble
    ci = bootstrap_dict_metric(
        icbhi_score, fp_ens, ft_ens,
        keys=['icbhi_score', 'sensitivity', 'specificity'],
    )
    print(f'\n  ICBHI score (95% CI): {fmt_ci(ci["icbhi_score"])}')
    print(f'  Sensitivity   (95% CI): {fmt_ci(ci["sensitivity"])}')
    print(f'  Specificity   (95% CI): {fmt_ci(ci["specificity"])}')

    # Save
    out_path = args.out or f'results/{cfg.dataset.name}_ensemble_{args.run_prefix}.json'
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump({
            'per_seed':      per_seed,
            'mean_score':    float(np.mean(icbhi_scores)),
            'std_score':     float(np.std(icbhi_scores)),
            'ensemble':      {'score': ens_score, 'ci': ci},
        }, f, indent=2)
    print(f'\nResults saved to: {out_path}')


if __name__ == '__main__':
    main()
