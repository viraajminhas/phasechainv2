"""Multi-seed training runner for ICBHI/CirCor pipelines.

For BIBM rigor: train the same config under N different seeds, then report
mean +/- std on the test set. Optionally aggregate predictions for an ensemble.

Usage:
    python -m training.multi_seed lung --run-prefix icbhi_v6 --seeds 42 123 456
    python -m training.multi_seed lung --run-prefix icbhi_v6 --seeds 42 123 456 \
        --skip-train  # only ensembles existing runs
"""

from __future__ import annotations
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import List


def train_one_seed(dataset: str, seed: int, run_name: str) -> int:
    """Run training for one seed via train_classifier.main(). Returns exit code."""
    cmd = [sys.executable, '-m', 'training.train_classifier', dataset,
           '--seed', str(seed), '--run-name', run_name]
    print(f'\n=== [multi_seed] training {run_name} (seed={seed}) ===')
    return subprocess.run(cmd).returncode


def main():
    p = argparse.ArgumentParser()
    p.add_argument('dataset', choices=['lung', 'heart'])
    p.add_argument('--run-prefix', default='icbhi_v6',
                   help='Prefix for run names (each seed gets _seed{N} suffix)')
    p.add_argument('--seeds', nargs='+', type=int, default=[42, 123, 456])
    p.add_argument('--skip-train', action='store_true',
                   help='Skip training (assumes runs already exist)')
    args = p.parse_args()

    failures = []
    for seed in args.seeds:
        run_name = f'{args.run_prefix}_seed{seed}'
        if args.skip_train:
            print(f'[multi_seed] skipping training for {run_name}')
            continue
        ret = train_one_seed(args.dataset, seed, run_name)
        if ret != 0:
            failures.append((seed, run_name))
            print(f'[multi_seed] WARNING: training failed for {run_name} (return code {ret})')

    print('\n=== [multi_seed] summary ===')
    print(f'Seeds attempted: {args.seeds}')
    if failures:
        print(f'FAILURES: {failures}')
    else:
        print('All seeds completed successfully.')

    print(f'\nNext: run eval/run_eval.py on each best checkpoint, then')
    print(f'      python -m eval.ensemble --run-prefix {args.run_prefix} --seeds {" ".join(str(s) for s in args.seeds)}')


if __name__ == '__main__':
    main()
