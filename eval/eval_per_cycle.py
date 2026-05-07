"""Evaluate a per-cycle ICBHI model. Reports ICBHI score on the cycle-level
4-class task plus bootstrap 95% CIs.

Usage:
    python -m eval.eval_per_cycle --pipeline-ckpt checkpoints/icbhi_pc_seed42/last.ckpt
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import List

import numpy as np
import torch
from tqdm.auto import tqdm

from training.train_per_cycle import PerCyclePipeline, build_cfg
from data.per_cycle import PerCycleDataModule, DEFAULT_CLIP_SEC
from eval.icbhi_score import icbhi_score
from eval.bootstrap import bootstrap_dict_metric, fmt_ci


def load_per_cycle(cfg, ckpt_path: str) -> PerCyclePipeline:
    pipeline = PerCyclePipeline(cfg)
    state = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    sd = state['state_dict'] if 'state_dict' in state else state
    pipeline.load_state_dict(sd, strict=False)
    pipeline.eval()
    for p in pipeline.parameters():
        p.requires_grad = False
    return pipeline


@torch.no_grad()
def collect_predictions(pipeline, dataloader, device='cuda'):
    pipeline.to(device).eval()
    all_preds, all_targets = [], []
    for batch in tqdm(dataloader, desc='per-cycle eval'):
        audio = batch['audio'].to(device)
        target = batch['finding'].to(device)
        logits = pipeline(audio)
        preds = logits.argmax(dim=-1)
        all_preds.append(preds.cpu())
        all_targets.append(target.cpu())
    return torch.cat(all_preds), torch.cat(all_targets)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--pipeline-ckpt', required=True)
    p.add_argument('--out', default=None)
    args = p.parse_args()

    cfg = build_cfg('lung')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Loading: {args.pipeline_ckpt}')
    pipeline = load_per_cycle(cfg, args.pipeline_ckpt)

    dm = PerCycleDataModule(
        dataset_name=cfg.dataset.name,
        batch_size=int(getattr(cfg.training, 'per_cycle_batch_size', 32)),
        num_workers=int(cfg.training.num_workers),
        clip_sec=float(getattr(cfg.training, 'per_cycle_clip_sec', DEFAULT_CLIP_SEC)),
        target_sr=int(cfg.audio.sample_rate),
        use_val_split=False,           # always eval on real test
    )
    dm.setup()
    test_loader = dm.test_dataloader()
    print(f'Test cycles: {len(dm.test_ds)}')

    preds, targets = collect_predictions(pipeline, test_loader, device=device)
    p_np, t_np = preds.numpy(), targets.numpy()

    sc = icbhi_score(p_np, t_np)
    ci = bootstrap_dict_metric(
        icbhi_score, p_np, t_np,
        keys=['icbhi_score', 'sensitivity', 'specificity'],
    )

    print('\n========== ICBHI per-cycle DETERMINISTIC ==========')
    print(f'  ICBHI score:  {fmt_ci(ci["icbhi_score"])}')
    print(f'  Sensitivity:  {fmt_ci(ci["sensitivity"])}')
    print(f'  Specificity:  {fmt_ci(ci["specificity"])}')
    print(f'  Per-class recall: {sc["per_class_recall"]}')

    out_path = args.out or f'results/icbhi_per_cycle_eval.json'
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump({
            'icbhi_score': sc,
            'icbhi_score_ci': ci,
            'pipeline_ckpt': args.pipeline_ckpt,
        }, f, indent=2)
    print(f'\nSaved: {out_path}')


if __name__ == '__main__':
    main()
