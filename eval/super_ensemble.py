"""Super-ensemble across multiple ICBHI pipeline variants.

Combines per-cycle predictions from:
  - v7 (recording-level + cycle aggregator)         -> 3 seeds
  - v8 base (per-cycle, frozen, no aggregator)       -> 3 seeds
  - v8bc (per-cycle, full fine-tune)                 -> 3 seeds

For each test cycle, we collect predictions from every available model and
average them in logit space (where defined; otherwise in probability space).
Different pipelines have different inductive biases so the average often
beats any single model.

Usage:
    python -m eval.super_ensemble lung
"""

from __future__ import annotations
import argparse
import json
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from training.train_classifier import build_cfg
from training.train_prm import load_pipeline as load_v7_pipeline
from training.train_per_cycle import PerCyclePipeline
from data.dataloaders import PhaseVerifyDataModule
from data.per_cycle import PerCycleDataModule, DEFAULT_CLIP_SEC
from inference.reasoning_chain import run_chain
from eval.icbhi_score import icbhi_score
from eval.bootstrap import bootstrap_dict_metric, fmt_ci


def find_best_ckpt(ckpt_dir: Path, key: str = 'finding_acc') -> Path | None:
    """Return the checkpoint with highest metric in filename."""
    if not ckpt_dir.exists():
        return None
    best_path, best_score = None, -1.0
    for f in ckpt_dir.iterdir():
        if f.suffix != '.ckpt' or 'last' in f.name:
            continue
        m = re.search(rf'{key}=(\d+\.\d+)', f.name)
        if m and float(m.group(1)) > best_score:
            best_score = float(m.group(1))
            best_path = f
    return best_path


def load_per_cycle_pipeline(cfg, ckpt_path: str) -> PerCyclePipeline:
    pipeline = PerCyclePipeline(cfg)
    state = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    sd = state['state_dict'] if 'state_dict' in state else state
    pipeline.load_state_dict(sd, strict=False)
    pipeline.eval()
    for p in pipeline.parameters():
        p.requires_grad = False
    return pipeline


@torch.no_grad()
def collect_v7_per_cycle_predictions(pipeline, dataloader, device='cuda'):
    """For v7 (recording-level pipeline): expand finding_logits to per-cycle dict.

    Returns dict mapping (recording_id, cycle_idx) -> [4] logits tensor.
    """
    pipeline.eval().to(device)
    out: Dict = {}
    for batch in tqdm(dataloader, desc='v7'):
        batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
        chain = run_chain(pipeline, batch, sample=False)
        finding_logits = chain['finding_logits'].cpu()           # [B, max_cycles, n_findings]
        cycle_mask = batch['cycle_mask'].cpu()                   # [B, max_cycles]
        cycle_findings = batch['cycle_findings'].cpu()
        for b in range(finding_logits.shape[0]):
            rid = batch['recording_id'][b]
            for c in range(cycle_mask.shape[1]):
                if not cycle_mask[b, c]:
                    continue
                if cycle_findings[b, c].item() == -100:
                    continue
                out[(rid, c)] = finding_logits[b, c].clone()
    return out


@torch.no_grad()
def collect_per_cycle_predictions(pipeline, dataloader, device='cuda', desc='per-cycle'):
    """For per-cycle pipeline: dict (recording_id, cycle_idx) -> [4] logits."""
    pipeline.eval().to(device)
    out: Dict = {}
    for batch in tqdm(dataloader, desc=desc):
        audio = batch['audio'].to(device)
        logits = pipeline(audio).cpu()
        for i in range(logits.shape[0]):
            rid = batch['recording_id'][i]
            cidx = int(batch['cycle_idx'][i].item())
            out[(rid, cidx)] = logits[i].clone()
    return out


def average_predictions(per_cycle_dicts: List[Dict], targets_dict: Dict) -> Dict:
    """Average logits across multiple model predictions for shared cycles."""
    # Find cycles present in ALL dicts (intersection) so averaging is fair
    common_keys = set(per_cycle_dicts[0].keys())
    for d in per_cycle_dicts[1:]:
        common_keys = common_keys & set(d.keys())
    common_keys = common_keys & set(targets_dict.keys())
    print(f'Common cycles across all sources: {len(common_keys)}')

    averaged: Dict = {}
    for k in common_keys:
        stacked = torch.stack([d[k] for d in per_cycle_dicts], dim=0)
        averaged[k] = stacked.mean(dim=0)
    return averaged, common_keys


def main():
    p = argparse.ArgumentParser()
    p.add_argument('dataset', choices=['lung', 'heart'])
    p.add_argument('--v7-prefix', default='icbhi_v7')
    p.add_argument('--v8-prefix', default='icbhi_pc')
    p.add_argument('--v8bc-prefix', default='icbhi_pc_full')
    p.add_argument('--seeds', nargs='+', type=int, default=[42, 123, 456])
    p.add_argument('--out', default=None)
    args = p.parse_args()

    cfg = build_cfg(args.dataset)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # Build BOTH dataloaders -- v7 needs PhaseVerifyDataModule (recording-level),
    # v8/v8bc need PerCycleDataModule (per-cycle).
    dm_v7 = PhaseVerifyDataModule(
        dataset_name=cfg.dataset.name,
        batch_size=int(cfg.training.batch_size),
        num_workers=int(cfg.training.num_workers),
        max_cycles=int(cfg.cycle.max_cycles),
        n_phase_bins=int(cfg.cycle.n_phase_bins),
        use_val_split=False,    # always eval on real test
    )
    dm_v7.setup()
    test_loader_v7 = dm_v7.test_dataloader()

    dm_pc = PerCycleDataModule(
        dataset_name=cfg.dataset.name,
        batch_size=int(getattr(cfg.training, 'per_cycle_batch_size', 32)),
        num_workers=int(cfg.training.num_workers),
        clip_sec=float(getattr(cfg.training, 'per_cycle_clip_sec', DEFAULT_CLIP_SEC)),
        target_sr=int(cfg.audio.sample_rate),
        use_val_split=False,
    )
    dm_pc.setup()
    test_loader_pc = dm_pc.test_dataloader()

    # Build target dict: (recording_id, cycle_idx) -> finding label
    targets_dict: Dict = {}
    for item in dm_pc.test_ds.items:
        targets_dict[(item['recording_id'], item['cycle_idx'])] = int(item['finding'])
    print(f'Test cycles total: {len(targets_dict)}')

    # ---------- collect predictions per family ----------
    all_pred_dicts = []

    # v7 (recording-level + cycle aggregator)
    for seed in args.seeds:
        ckpt_dir = Path(f'checkpoints/{args.v7_prefix}_seed{seed}')
        ckpt = find_best_ckpt(ckpt_dir)
        if ckpt is None:
            print(f'[v7 seed {seed}] no ckpt found, skipping')
            continue
        print(f'\n[v7 seed {seed}] loading {ckpt.name}')
        pipeline = load_v7_pipeline(cfg, str(ckpt))
        preds = collect_v7_per_cycle_predictions(pipeline, test_loader_v7, device=device)
        print(f'  collected {len(preds)} per-cycle predictions')
        all_pred_dicts.append(preds)

    # v8 (per-cycle frozen)
    for seed in args.seeds:
        ckpt_dir = Path(f'checkpoints/{args.v8_prefix}_seed{seed}')
        ckpt = find_best_ckpt(ckpt_dir)
        if ckpt is None:
            print(f'[v8 seed {seed}] no ckpt found, skipping')
            continue
        print(f'\n[v8 seed {seed}] loading {ckpt.name}')
        pipeline = load_per_cycle_pipeline(cfg, str(ckpt))
        preds = collect_per_cycle_predictions(pipeline, test_loader_pc, device=device, desc=f'v8 s{seed}')
        print(f'  collected {len(preds)} per-cycle predictions')
        all_pred_dicts.append(preds)

    # v8bc (per-cycle full FT)
    for seed in args.seeds:
        ckpt_dir = Path(f'checkpoints/{args.v8bc_prefix}_seed{seed}')
        ckpt = find_best_ckpt(ckpt_dir)
        if ckpt is None:
            print(f'[v8bc seed {seed}] no ckpt found, skipping')
            continue
        print(f'\n[v8bc seed {seed}] loading {ckpt.name}')
        pipeline = load_per_cycle_pipeline(cfg, str(ckpt))
        preds = collect_per_cycle_predictions(pipeline, test_loader_pc, device=device, desc=f'v8bc s{seed}')
        print(f'  collected {len(preds)} per-cycle predictions')
        all_pred_dicts.append(preds)

    print(f'\nTotal models in super-ensemble: {len(all_pred_dicts)}')

    if len(all_pred_dicts) == 0:
        print('No models found. Exiting.')
        return

    # ---------- average + score ----------
    averaged, common_keys = average_predictions(all_pred_dicts, targets_dict)

    # Convert dict -> aligned numpy arrays
    sorted_keys = sorted(common_keys)
    pred_logits = torch.stack([averaged[k] for k in sorted_keys], dim=0)
    preds = pred_logits.argmax(dim=-1).numpy()
    targets = np.array([targets_dict[k] for k in sorted_keys])

    sc = icbhi_score(preds, targets)
    ci = bootstrap_dict_metric(
        icbhi_score, preds, targets,
        keys=['icbhi_score', 'sensitivity', 'specificity'],
    )
    print('\n=========== SUPER-ENSEMBLE ===========')
    print(f'  Models combined : {len(all_pred_dicts)}')
    print(f'  Cycles evaluated: {len(sorted_keys)}')
    print(f'  ICBHI score    : {fmt_ci(ci["icbhi_score"])}')
    print(f'  Sensitivity    : {fmt_ci(ci["sensitivity"])}')
    print(f'  Specificity    : {fmt_ci(ci["specificity"])}')
    print(f'  Per-class recall: {sc["per_class_recall"]}')

    out_path = args.out or f'results/icbhi_super_ensemble.json'
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump({
            'n_models':         len(all_pred_dicts),
            'n_cycles':         len(sorted_keys),
            'icbhi_score':      sc,
            'icbhi_score_ci':   ci,
        }, f, indent=2)
    print(f'\nSaved: {out_path}')


if __name__ == '__main__':
    main()
