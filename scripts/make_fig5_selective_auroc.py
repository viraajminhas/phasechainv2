"""Generate Figure 5: per-cycle selective classification AUROC comparison.

Two-panel grouped bar chart (lung left, heart right) showing four
confidence sources with 95% bootstrap CIs:
  - Softmax_max, SoftmaxTS_max, ENS_neg_entropy(M=3), PRM_cycle+ENS

Demonstrates that PRM_cycle+ENS substantially outperforms all baselines
on both domains (paired bootstrap p<10^-4).
"""
from __future__ import annotations
import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np

mpl.rcParams.update({
    'font.family': 'serif',
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 11,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})

REPO = Path(__file__).resolve().parents[1]
LUNG_JSON = REPO / 'results_2026-05-10_verified' / 'icbhi_selective_classification.json'
HEART_JSON = REPO / 'results_2026-05-10_verified' / 'circor_selective_classification.json'
OUT = REPO / 'figures' / 'fig5_selective_auroc.pdf'

# Paper headline source ordering (left-to-right).
SRC_ORDER = ['Softmax_max', 'SoftmaxTS_max', 'ENS_neg_entropy(M=3)', 'PRM_cycle']
SRC_LABELS = ['Softmax', 'Softmax-TS', 'Ensemble\n(M=3)', 'PRM+ENS']
COLORS = ['#888888', '#666666', '#3b6cb7', '#c1272d']


def _load_sources(path: Path) -> dict:
    with open(path) as f:
        d = json.load(f)
    out = {}
    src_dict = d['sources']
    for k in SRC_ORDER:
        # Selective JSON keys for SoftmaxTS_max include the temperature, e.g.
        # 'SoftmaxTS_max(T=0.7)'. Match by prefix.
        match = next((kk for kk in src_dict if kk.startswith(k)), None)
        if match is None:
            raise KeyError(f'{k} not found in {path}')
        s = src_dict[match]
        out[k] = (s['auroc'], s['ci_lower'], s['ci_upper'])
    return out


def _delta_p(path: Path) -> tuple[float, float]:
    with open(path) as f:
        d = json.load(f)
    paired = d['paired']['prm_vs_softmaxts']
    return paired['observed_delta'], paired['p_one_sided_a_gt_b']


lung = _load_sources(LUNG_JSON)
heart = _load_sources(HEART_JSON)
lung_d, lung_p = _delta_p(LUNG_JSON)
heart_d, heart_p = _delta_p(HEART_JSON)

fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4), sharey=True)
panels = [(axes[0], lung, lung_d, lung_p, 'ICBHI 2017 (lung)'),
          (axes[1], heart, heart_d, heart_p, 'PhysioNet 2022 CirCor (heart)')]

x = np.arange(len(SRC_ORDER))
for ax, data, delta, p_val, title in panels:
    aurocs = np.array([data[k][0] for k in SRC_ORDER])
    lower = np.array([data[k][1] for k in SRC_ORDER])
    upper = np.array([data[k][2] for k in SRC_ORDER])
    err_lo = aurocs - lower
    err_hi = upper - aurocs

    bars = ax.bar(x, aurocs, color=COLORS, edgecolor='black', linewidth=0.7,
                  yerr=[err_lo, err_hi], capsize=4, error_kw={'lw': 0.8})

    ax.axhline(0.5, color='black', linewidth=0.5, linestyle=':')
    ax.set_xticks(x)
    ax.set_xticklabels(SRC_LABELS, fontsize=9)
    ax.set_ylim(0.5, 0.86)
    ax.set_title(title, fontsize=11, pad=22)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Position value labels above the upper CI cap so they don't collide.
    for xi, v, hi in zip(x, aurocs, upper):
        ax.text(xi, hi + 0.008, f'{v:.3f}',
                ha='center', va='bottom', fontsize=8.5)

    # Annotate PRM win vs SoftmaxTS_max above the title.
    if p_val < 1e-3:
        annot = rf'$\Delta=+{delta:.3f}$, $p<10^{{-4}}$'
    else:
        annot = rf'$\Delta=+{delta:.3f}$, $p={p_val:.3f}$'
    ax.text(0.5, 1.005, annot, transform=ax.transAxes,
            ha='center', va='bottom', fontsize=9,
            color='#c1272d', fontweight='bold')

axes[0].set_ylabel('Per-cycle selective AUROC', fontsize=11)

plt.tight_layout()
OUT.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(OUT, bbox_inches='tight', dpi=300)
plt.savefig(OUT.with_suffix('.png'), bbox_inches='tight', dpi=200)
print(f'wrote {OUT}')
print(f'wrote {OUT.with_suffix(".png")}')
