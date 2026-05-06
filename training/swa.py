"""Stochastic Weight Averaging utility.

Averages weights of the top-K checkpoints (by metric) into a single set,
producing a model that often generalizes better than any single checkpoint.
Free accuracy boost on small-data tasks like ICBHI.

Usage:
    python -m training.swa --ckpt-dir checkpoints/icbhi_baseline_v5 --top-k 3 \
                           --out checkpoints/icbhi_baseline_v5/swa.ckpt
"""

from __future__ import annotations
import argparse
import re
from pathlib import Path
from typing import List, Tuple

import torch


def parse_metric_from_filename(fname: str, metric_key: str = 'finding_acc') -> float:
    """Extract metric value from a Lightning checkpoint filename like
       'epoch=13-finding_acc=0.558.ckpt'."""
    # Match digit(s).digit(s); avoids gobbling the trailing '.' before '.ckpt'
    match = re.search(rf'{metric_key}=(\d+\.\d+)', fname)
    if not match:
        return float('-inf')
    return float(match.group(1))


def average_state_dicts(state_dicts: List[dict]) -> dict:
    """Element-wise mean over a list of state_dicts (must share the same keys)."""
    keys = list(state_dicts[0].keys())
    avg = {}
    for k in keys:
        # Some state_dict entries are non-tensor (e.g. integers); skip those
        v0 = state_dicts[0][k]
        if not torch.is_tensor(v0):
            avg[k] = v0
            continue
        stacked = torch.stack([sd[k].float() for sd in state_dicts], dim=0)
        avg[k] = stacked.mean(dim=0).to(dtype=v0.dtype)
    return avg


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt-dir', required=True)
    p.add_argument('--top-k', type=int, default=3)
    p.add_argument('--metric', default='finding_acc',
                   help='Metric key in filename to rank by (default: finding_acc)')
    p.add_argument('--out', required=True, help='Output checkpoint path')
    args = p.parse_args()

    ckpt_dir = Path(args.ckpt_dir)
    ckpts = [f for f in ckpt_dir.iterdir()
             if f.suffix == '.ckpt' and 'last' not in f.name]
    ranked: List[Tuple[float, Path]] = sorted(
        ((parse_metric_from_filename(f.name, args.metric), f) for f in ckpts),
        key=lambda x: x[0], reverse=True,
    )
    top = ranked[: args.top_k]
    print(f'Averaging top {len(top)} checkpoints by {args.metric}:')
    for score, f in top:
        print(f'  {f.name}  ({args.metric}={score:.3f})')

    state_dicts = []
    base_ckpt = None
    for _, f in top:
        ckpt = torch.load(f, map_location='cpu', weights_only=False)
        state_dicts.append(ckpt['state_dict'] if 'state_dict' in ckpt else ckpt)
        if base_ckpt is None:
            base_ckpt = ckpt

    avg_sd = average_state_dicts(state_dicts)
    base_ckpt['state_dict'] = avg_sd
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(base_ckpt, out_path)
    print(f'Saved averaged checkpoint to {out_path}')


if __name__ == '__main__':
    main()
