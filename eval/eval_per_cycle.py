"""Evaluate a per-cycle ICBHI model. Reports the official ICBHI score
(Sp+Se)/2, per-class recall, AUROC (per-class one-vs-rest + macro + weighted),
and bootstrap 95% CIs for everything.

Also dumps per-cycle logits to results/<run_name>_per_cycle_logits.npz so
super_ensemble.py / multi-seed averaging can consume them later.

Usage (v8/v9, zero-padding default):
    python -m eval.eval_per_cycle --pipeline-ckpt checkpoints/icbhi_pc_seed42/last.ckpt

Usage (v10, full SAM-paper recipe -- MUST pass --cyclic-pad to match training):
    python -m eval.eval_per_cycle \\
        --pipeline-ckpt checkpoints/icbhi_v10_seed42/last.ckpt \\
        --cyclic-pad --run-name icbhi_v10_seed42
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
from sklearn.metrics import roc_auc_score, f1_score

from training.train_per_cycle import PerCyclePipeline, build_cfg
from data.per_cycle import PerCycleDataModule, DEFAULT_CLIP_SEC
from eval.icbhi_score import icbhi_score
from eval.bootstrap import bootstrap_dict_metric, fmt_ci


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_per_cycle(cfg, ckpt_path: str) -> PerCyclePipeline:
    """Construct pipeline from cfg and overlay weights from ckpt.

    Note: training-time-only flags (use_sam, use_repaugment) don't affect
    inference. RepAugment is a no-op in eval mode and has no learnable params,
    so cfg can omit them and load_state_dict(strict=False) will be happy.
    """
    pipeline = PerCyclePipeline(cfg)
    state = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    sd = state['state_dict'] if 'state_dict' in state else state
    missing, unexpected = pipeline.load_state_dict(sd, strict=False)
    if missing:
        print(f'  [load] missing keys (n={len(missing)}, sample): {missing[:3]}')
    if unexpected:
        print(f'  [load] unexpected keys (n={len(unexpected)}, sample): {unexpected[:3]}')
    pipeline.eval()
    for p in pipeline.parameters():
        p.requires_grad = False
    return pipeline


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

@torch.no_grad()
def collect_predictions(pipeline, dataloader, device='cuda'):
    """Run the pipeline over the dataloader. Returns (logits, targets, keys)
    where keys is a list of (recording_id, cycle_idx) for ensembling reuse.
    """
    pipeline.to(device).eval()
    all_logits, all_targets = [], []
    keys: List = []
    for batch in tqdm(dataloader, desc='per-cycle eval'):
        audio = batch['audio'].to(device)
        target = batch['finding'].to(device)
        logits = pipeline(audio)                      # [B, n_findings]
        all_logits.append(logits.cpu())
        all_targets.append(target.cpu())
        rids = batch['recording_id']
        cidxs = batch['cycle_idx']
        for i in range(logits.shape[0]):
            cidx = int(cidxs[i].item()) if torch.is_tensor(cidxs) else int(cidxs[i])
            keys.append((rids[i], cidx))
    return torch.cat(all_logits), torch.cat(all_targets), keys


# ---------------------------------------------------------------------------
# AUROC (one-vs-rest, multiclass)
# ---------------------------------------------------------------------------

def auroc_metrics(probs: np.ndarray, targets: np.ndarray, n_classes: int = 4) -> Dict:
    """Per-class one-vs-rest AUROC + macro + weighted averages.

    Returns NaN for any class that doesn't appear in `targets` (degenerate
    case for that bootstrap resample).
    """
    out: Dict = {}
    per_class: List[float] = []
    for c in range(n_classes):
        y_true = (targets == c).astype(np.int32)
        if y_true.sum() == 0 or y_true.sum() == len(y_true):
            per_class.append(float('nan'))
            continue
        try:
            per_class.append(float(roc_auc_score(y_true, probs[:, c])))
        except ValueError:
            per_class.append(float('nan'))

    valid = [v for v in per_class if not np.isnan(v)]
    macro = float(np.mean(valid)) if valid else float('nan')
    # Weighted by class prevalence (sklearn's average='weighted' OvR)
    counts = np.array([(targets == c).sum() for c in range(n_classes)], dtype=np.float64)
    if counts.sum() > 0:
        w = counts / counts.sum()
        weighted_terms = [w[c] * per_class[c] for c in range(n_classes)
                          if not np.isnan(per_class[c])]
        weighted = float(np.sum(weighted_terms) / np.sum(
            [w[c] for c in range(n_classes) if not np.isnan(per_class[c])]
        )) if weighted_terms else float('nan')
    else:
        weighted = float('nan')

    out['per_class_auroc'] = per_class
    out['macro_auroc'] = macro
    out['weighted_auroc'] = weighted
    return out


def _auroc_macro(predictions, targets, probs_for_boot=None):
    """Helper for bootstrap_dict_metric. predictions arg here is actually the
    [N, C] probability matrix (we hijack the bootstrap_metric API)."""
    return auroc_metrics(predictions, targets)


def bootstrap_auroc(probs: np.ndarray, targets: np.ndarray,
                    n_boot: int = 1000, alpha: float = 0.05, seed: int = 42) -> Dict:
    """Bootstrap CI for AUROC metrics. Mirrors bootstrap_dict_metric but
    keeps probs as a 2D matrix instead of 1D predictions."""
    rng = np.random.default_rng(seed)
    n = len(targets)
    keys = ['macro_auroc', 'weighted_auroc'] + [f'auroc_class_{i}' for i in range(probs.shape[1])]
    samples: Dict[str, list] = {k: [] for k in keys}
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        m = auroc_metrics(probs[idx], targets[idx], n_classes=probs.shape[1])
        samples['macro_auroc'].append(m['macro_auroc'])
        samples['weighted_auroc'].append(m['weighted_auroc'])
        for i, v in enumerate(m['per_class_auroc']):
            samples[f'auroc_class_{i}'].append(v)

    out: Dict[str, Dict] = {}
    for k, vals in samples.items():
        a = np.asarray(vals, dtype=np.float64)
        finite = a[np.isfinite(a)]
        if len(finite) == 0:
            out[k] = {'mean': float('nan'), 'lo': float('nan'), 'hi': float('nan'),
                      'std': float('nan'), 'n_boot': 0}
            continue
        out[k] = {
            'mean':   float(finite.mean()),
            'lo':     float(np.percentile(finite, 100 * alpha / 2)),
            'hi':     float(np.percentile(finite, 100 * (1 - alpha / 2))),
            'std':    float(finite.std()),
            'n_boot': int(len(finite)),
        }
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--pipeline-ckpt', required=True)
    p.add_argument('--out', default=None,
                   help='Path for results JSON. Default: results/<run_name>_eval.json')
    p.add_argument('--run-name', default=None,
                   help='Used for output filenames. Default: derived from ckpt path.')
    p.add_argument('--cyclic-pad', action='store_true',
                   help='Use cyclic padding (REQUIRED for v10 checkpoints).')
    p.add_argument('--save-logits', action='store_true', default=True,
                   help='Save per-cycle logits .npz for downstream ensembling (default on).')
    p.add_argument('--no-save-logits', dest='save_logits', action='store_false')
    p.add_argument('--n-boot', type=int, default=1000)
    args = p.parse_args()

    cfg = build_cfg('lung')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    run_name = args.run_name or Path(args.pipeline_ckpt).parent.name

    print(f'Loading: {args.pipeline_ckpt}')
    print(f'Run name: {run_name}')
    print(f'Cyclic padding: {args.cyclic_pad}')
    pipeline = load_per_cycle(cfg, args.pipeline_ckpt)

    dm = PerCycleDataModule(
        dataset_name=cfg.dataset.name,
        batch_size=int(getattr(cfg.training, 'per_cycle_batch_size', 32)),
        num_workers=int(cfg.training.num_workers),
        clip_sec=float(getattr(cfg.training, 'per_cycle_clip_sec', DEFAULT_CLIP_SEC)),
        target_sr=int(cfg.audio.sample_rate),
        use_val_split=False,           # always eval on real held-out test
        cyclic_pad=bool(args.cyclic_pad),
    )
    dm.setup()
    test_loader = dm.test_dataloader()
    print(f'Test cycles: {len(dm.test_ds)}')

    logits, targets, keys = collect_predictions(pipeline, test_loader, device=device)
    probs = F.softmax(logits, dim=-1).numpy()
    preds = logits.argmax(dim=-1).numpy()
    targets_np = targets.numpy()

    # ---- ICBHI score + bootstrap CI ----
    sc = icbhi_score(preds, targets_np)
    icbhi_ci = bootstrap_dict_metric(
        icbhi_score, preds, targets_np,
        keys=['icbhi_score', 'sensitivity', 'specificity'],
        n_boot=args.n_boot,
    )

    # ---- AUROC + bootstrap CI ----
    auroc_pt = auroc_metrics(probs, targets_np)
    auroc_ci = bootstrap_auroc(probs, targets_np, n_boot=args.n_boot)

    # ---- Macro-F1 (paper secondary metric) ----
    macro_f1 = float(f1_score(targets_np, preds, average='macro', zero_division=0))

    # ---- Print ----
    print('\n========== ICBHI per-cycle DETERMINISTIC ==========')
    print(f'  ICBHI score:    {fmt_ci(icbhi_ci["icbhi_score"])}')
    print(f'  Sensitivity:    {fmt_ci(icbhi_ci["sensitivity"])}')
    print(f'  Specificity:    {fmt_ci(icbhi_ci["specificity"])}')
    print(f'  Per-class recall: {[f"{v:.3f}" for v in sc["per_class_recall"]]}')
    print(f'  Macro-F1:       {macro_f1:.3f}')
    print('\n----- AUROC (one-vs-rest) -----')
    print(f'  Macro AUROC:    {fmt_ci(auroc_ci["macro_auroc"])}')
    print(f'  Weighted AUROC: {fmt_ci(auroc_ci["weighted_auroc"])}')
    for i, name in enumerate(['normal', 'crackle', 'wheeze', 'both']):
        ci_i = auroc_ci.get(f'auroc_class_{i}')
        if ci_i is not None:
            print(f'  AUROC {name:<8}: {fmt_ci(ci_i)}')

    # ---- Save ----
    out_path = args.out or f'results/{run_name}_eval.json'
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump({
            'pipeline_ckpt':    args.pipeline_ckpt,
            'run_name':         run_name,
            'cyclic_pad':       bool(args.cyclic_pad),
            'n_test_cycles':    int(len(targets_np)),
            'icbhi_score':      sc,
            'icbhi_score_ci':   icbhi_ci,
            'macro_f1':         macro_f1,
            'auroc':            auroc_pt,
            'auroc_ci':         auroc_ci,
        }, f, indent=2)
    print(f'\nSaved metrics: {out_path}')

    if args.save_logits:
        # NPZ with logits + targets + parallel arrays of recording_id / cycle_idx
        # so super_ensemble.py can index into [(rid, cidx)] -> logits.
        logits_path = f'results/{run_name}_per_cycle_logits.npz'
        Path(logits_path).parent.mkdir(parents=True, exist_ok=True)
        rids = np.array([k[0] for k in keys], dtype=object)
        cidxs = np.array([k[1] for k in keys], dtype=np.int32)
        np.savez(
            logits_path,
            logits=logits.numpy(),
            targets=targets_np,
            recording_ids=rids,
            cycle_idxs=cidxs,
        )
        print(f'Saved logits: {logits_path}')


if __name__ == '__main__':
    main()
