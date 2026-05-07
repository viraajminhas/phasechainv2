"""Multi-seed ensemble for per-cycle ICBHI checkpoints.

Loads the per-cycle logits .npz files saved by eval_per_cycle.py, intersects
the cycles they all cover, averages logits across seeds, and reports ICBHI
score + AUROC + bootstrap 95% CIs on the ensemble.

Usage (after running eval_per_cycle.py for each seed):
    python -m eval.ensemble_per_cycle \\
        --logits results/icbhi_v10_seed42_per_cycle_logits.npz \\
                 results/icbhi_v10_seed123_per_cycle_logits.npz \\
                 results/icbhi_v10_seed456_per_cycle_logits.npz \\
        --run-name icbhi_v10_ensemble
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score

from eval.icbhi_score import icbhi_score
from eval.bootstrap import bootstrap_dict_metric, fmt_ci
from eval.eval_per_cycle import auroc_metrics, bootstrap_auroc


def load_npz(path: str) -> Dict[tuple, np.ndarray]:
    """Returns dict (recording_id, cycle_idx) -> [n_findings] logits, plus targets dict."""
    data = np.load(path, allow_pickle=True)
    logits = data['logits']                      # [N, n_findings]
    targets = data['targets']                    # [N]
    rids = data['recording_ids']                 # [N] object array
    cidxs = data['cycle_idxs']                   # [N] int32
    logits_dict = {(str(rids[i]), int(cidxs[i])): logits[i] for i in range(len(rids))}
    targets_dict = {(str(rids[i]), int(cidxs[i])): int(targets[i]) for i in range(len(rids))}
    return logits_dict, targets_dict


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--logits', nargs='+', required=True,
                   help='Paths to per-cycle logits .npz files (one per seed)')
    p.add_argument('--run-name', default='per_cycle_ensemble')
    p.add_argument('--out', default=None)
    p.add_argument('--n-boot', type=int, default=1000)
    args = p.parse_args()

    print(f'Loading {len(args.logits)} logits files:')
    all_logits_dicts: List[Dict] = []
    targets_dict: Dict = {}
    for path in args.logits:
        print(f'  {path}')
        ld, td = load_npz(path)
        all_logits_dicts.append(ld)
        if not targets_dict:
            targets_dict = td
        else:
            # Merge in case different runs cover slightly different cycles
            targets_dict.update(td)

    # Intersect cycles across all sources
    common = set(all_logits_dicts[0].keys())
    for d in all_logits_dicts[1:]:
        common = common & set(d.keys())
    common = common & set(targets_dict.keys())
    print(f'Common cycles across all {len(args.logits)} sources: {len(common)}')

    sorted_keys = sorted(common)
    # [n_models, n_cycles, n_findings]
    stacked = np.stack(
        [np.stack([d[k] for k in sorted_keys], axis=0) for d in all_logits_dicts],
        axis=0,
    )
    avg_logits = stacked.mean(axis=0)            # [n_cycles, n_findings]
    targets = np.array([targets_dict[k] for k in sorted_keys], dtype=np.int64)
    preds = avg_logits.argmax(axis=-1)
    probs = F.softmax(torch.from_numpy(avg_logits), dim=-1).numpy()

    # ---- ICBHI ----
    sc = icbhi_score(preds, targets)
    icbhi_ci = bootstrap_dict_metric(
        icbhi_score, preds, targets,
        keys=['icbhi_score', 'sensitivity', 'specificity'],
        n_boot=args.n_boot,
    )

    # ---- AUROC ----
    auroc_pt = auroc_metrics(probs, targets)
    auroc_ci = bootstrap_auroc(probs, targets, n_boot=args.n_boot)

    # ---- Macro-F1 ----
    macro_f1 = float(f1_score(targets, preds, average='macro', zero_division=0))

    # ---- Print ----
    print(f'\n========== ENSEMBLE ({len(args.logits)} models) ==========')
    print(f'  Cycles evaluated: {len(sorted_keys)}')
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
    out_path = args.out or f'results/{args.run_name}_eval.json'
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump({
            'run_name':         args.run_name,
            'sources':          args.logits,
            'n_models':         len(args.logits),
            'n_cycles':         len(sorted_keys),
            'icbhi_score':      sc,
            'icbhi_score_ci':   icbhi_ci,
            'macro_f1':         macro_f1,
            'auroc':            auroc_pt,
            'auroc_ci':         auroc_ci,
        }, f, indent=2)
    print(f'\nSaved: {out_path}')


if __name__ == '__main__':
    main()
