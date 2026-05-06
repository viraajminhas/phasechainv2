"""Figure generators for the BIBM paper.

Produces publication-quality figures from the JSON results dumped by
eval/run_eval.py:
    1. Coverage-accuracy curve
    2. Per-step attribution heatmap (5x5 confusion matrix)
    3. Per-cycle finding confusion matrix
    4. Calibration reliability diagram

Usage:
    python -m eval.figures --results results/icbhi_eval.json --out figures/
"""

from __future__ import annotations
import argparse
import json
import os
from pathlib import Path

import numpy as np


def _import_mpl():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt


def coverage_accuracy_figure(coverage_curve, baseline_acc: float, save_path: str):
    plt.subplots = None  # placeholder so flake doesn't complain
    plt = _import_mpl()
    taus = [t for (t, _, _) in coverage_curve]
    covs = [c for (_, c, _) in coverage_curve]
    accs = [a for (_, _, a) in coverage_curve]

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(covs, accs, 'o-', linewidth=2, markersize=4)
    ax.axhline(baseline_acc, color='gray', linestyle='--', linewidth=1, label=f'no-abstain ({baseline_acc:.3f})')
    ax.set_xlabel('Coverage (fraction of test set kept)')
    ax.set_ylabel('Accuracy on kept fraction')
    ax.set_title('Coverage-vs-accuracy via PRM-guided abstention')
    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(0.5, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(loc='lower left')
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def attribution_heatmap_figure(cm_5x5, save_path: str):
    plt = _import_mpl()
    cm = np.asarray(cm_5x5)
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap='Blues')
    labels = ['step1\nquality', 'step2\nsegment', 'step3\nfinding', 'step4\ndiagnosis', 'no\nfailure']
    ax.set_xticks(range(5)); ax.set_xticklabels(labels, fontsize=8)
    ax.set_yticks(range(5)); ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel('Actual failing step (ground truth)')
    ax.set_ylabel('Step PRM flagged (predicted)')
    ax.set_title('Per-step error attribution')
    for i in range(5):
        for j in range(5):
            v = int(cm[i, j])
            ax.text(j, i, str(v), ha='center', va='center',
                    color='white' if v > cm.max() / 2 else 'black', fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def finding_confusion_figure(cm, classes, save_path: str):
    plt = _import_mpl()
    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(4, 4))
    cm_norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    im = ax.imshow(cm_norm, cmap='Blues', vmin=0, vmax=1)
    ax.set_xticks(range(len(classes))); ax.set_xticklabels(classes, rotation=45, ha='right', fontsize=8)
    ax.set_yticks(range(len(classes))); ax.set_yticklabels(classes, fontsize=8)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Ground truth')
    ax.set_title('Per-cycle finding confusion (row-normalized)')
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f'{cm_norm[i, j]:.2f}', ha='center', va='center',
                    color='white' if cm_norm[i, j] > 0.5 else 'black', fontsize=7)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def calibration_diagram(bins, save_path: str):
    plt = _import_mpl()
    valid = [b for b in bins if b.get('count', 0) > 0]
    if not valid:
        return
    confs = [b['avg_conf'] for b in valid]
    accs = [b['avg_acc'] for b in valid]
    counts = [b['count'] for b in valid]

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar(confs, accs, width=1 / len(bins), alpha=0.8, edgecolor='black', label='accuracy in bin')
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='perfect calibration')
    for c, a, n in zip(confs, accs, counts):
        ax.text(c, a + 0.02, str(n), ha='center', fontsize=7)
    ax.set_xlabel('Confidence bin (avg)')
    ax.set_ylabel('Accuracy in bin')
    ax.set_title('Reliability diagram')
    ax.set_xlim(0.0, 1.02); ax.set_ylim(0.0, 1.02)
    ax.grid(alpha=0.3); ax.legend(loc='upper left', fontsize=8)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--results', required=True, help='Path to results JSON from run_eval.py')
    p.add_argument('--out', default='figures', help='Output directory')
    args = p.parse_args()

    with open(args.results) as f:
        results = json.load(f)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    # 1. Coverage-accuracy
    if 'coverage_accuracy_curve' in results:
        baseline_acc = (
            results.get('icbhi_diagnosis', {}).get('accuracy')
            or results.get('circor_murmur', {}).get('weighted_accuracy')
            or 0.0
        )
        coverage_accuracy_figure(
            results['coverage_accuracy_curve'], baseline_acc=float(baseline_acc),
            save_path=str(out / 'coverage_accuracy.png'),
        )
        print(f'Wrote {out / "coverage_accuracy.png"}')

    # 2. Attribution heatmap
    if 'attribution_cm' in results:
        attribution_heatmap_figure(results['attribution_cm'], str(out / 'attribution_heatmap.png'))
        print(f'Wrote {out / "attribution_heatmap.png"}')

    # 3. Finding confusion
    if 'icbhi_finding' in results:
        cm = results['icbhi_finding']['confusion_matrix']
        finding_confusion_figure(cm, ['normal', 'crackle', 'wheeze', 'both'], str(out / 'icbhi_finding_cm.png'))
        print(f'Wrote {out / "icbhi_finding_cm.png"}')

    # 4. Calibration reliability
    cal = results.get('calibration', {}).get('temp_scaling', {})
    if 'bins' in results.get('calibration', {}):
        # Older field name
        bins = results['calibration']['bins']
    else:
        bins = None
    if bins:
        calibration_diagram(bins, str(out / 'calibration.png'))
        print(f'Wrote {out / "calibration.png"}')


if __name__ == '__main__':
    main()
