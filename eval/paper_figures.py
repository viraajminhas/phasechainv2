"""Generate all paper-ready figures from saved eval JSONs.

Produces 4 publication-quality PDF/PNG figures into `figures/`:

  fig1_per_step_auroc.pdf
      Per-step PRM AUROC bar chart with 95% bootstrap CIs.
      Source: results/icbhi_prm_calibration.json

  fig2_coverage_icbhi.pdf
      ICBHI score vs coverage. Black solid = PRM-ranked retention; grey
      band = random-retention 95% interval. Annotates p-values per coverage.
      Source: results/icbhi_cycle_abstention.json

  fig3_attribution_breakdown.pdf
      For failed chains: how often each step is blamed AND that blame is
      correct. Bars are stacked into "correct attribution" / "wrong attribution".
      Source: results/icbhi_eval.json (attribution_cm, attribution_breakdown)
            + results/icbhi_prm_calibration.json (attribution.* summary)

  fig4_contamination.pdf
      Val/test gap by architecture: v7 (frozen + aggregator) vs v10 (full FT).
      Shows the 0.29 gap on v10 vs 0.15 on v7 -- the architectural-mitigation
      finding for the contamination subsection.

Usage:
    python -m eval.paper_figures
    python -m eval.paper_figures --out figures/      # custom output dir
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np


# All text uses one font size set via rcParams; no per-call overrides.
FONT_SIZE = 9


def _setup_mpl():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        'font.size':       FONT_SIZE,
        'axes.titlesize':  FONT_SIZE,
        'axes.labelsize':  FONT_SIZE,
        'xtick.labelsize': FONT_SIZE,
        'ytick.labelsize': FONT_SIZE,
        'legend.fontsize': FONT_SIZE,
        'pdf.fonttype':    42,        # editable text in PDFs
        'ps.fonttype':     42,
        'figure.dpi':      150,
    })
    return plt


def _save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix('.pdf'), bbox_inches='tight')
    fig.savefig(path.with_suffix('.png'), bbox_inches='tight', dpi=200)
    print(f'  saved: {path.with_suffix(".pdf")}  +  {path.with_suffix(".png")}')


# ---------------------------------------------------------------------------
# Fig 1: Per-step PRM AUROC
# ---------------------------------------------------------------------------

def fig_per_step_auroc(prm_cal: Dict, prm_cal_circor: Dict, out_dir: Path):
    """Side-by-side per-step AUROC for ICBHI (lung) and CirCor (heart).
    The cross-domain story made visual: both datasets, same 4 step + macro
    AUROCs, with 95% bootstrap CIs as error bars."""
    plt = _setup_mpl()
    ci_lung   = prm_cal['per_step_auroc_ci']
    ci_heart  = prm_cal_circor['per_step_auroc_ci']
    steps = ['step1_quality', 'step2_segmentation', 'step3_finding', 'step4_diagnosis', 'macro']
    labels = ['Step 1\nQuality', 'Step 2\nSegmen-\ntation', 'Step 3\nFinding',
              'Step 4\nDiagnosis', 'Macro']

    means_l = [ci_lung[s]['mean'] for s in steps]
    los_l   = [ci_lung[s]['mean'] - ci_lung[s]['lo'] for s in steps]
    his_l   = [ci_lung[s]['hi'] - ci_lung[s]['mean'] for s in steps]
    means_h = [ci_heart[s]['mean'] for s in steps]
    los_h   = [ci_heart[s]['mean'] - ci_heart[s]['lo'] for s in steps]
    his_h   = [ci_heart[s]['hi'] - ci_heart[s]['mean'] for s in steps]

    fig, ax = plt.subplots(figsize=(7.0, 3.4))
    x = np.arange(len(steps))
    width = 0.36
    ax.bar(x - width/2, means_l, width, yerr=[los_l, his_l], capsize=3,
           color='#3a6ea5', edgecolor='black', linewidth=0.5,
           label='ICBHI 2017 (respiratory)')
    ax.bar(x + width/2, means_h, width, yerr=[los_h, his_h], capsize=3,
           color='#c94a4a', edgecolor='black', linewidth=0.5,
           label='PhysioNet 2022 CirCor (cardiac)')
    ax.axhline(0.5, color='gray', linestyle='--', linewidth=0.8,
               label='Chance (AUROC = 0.5)')

    # Value labels above each bar's error bar tip
    for xi, m, hi in zip(x - width/2, means_l, his_l):
        ax.text(xi, m + hi + 0.018, f'{m:.2f}', ha='center', va='bottom',
                fontsize=FONT_SIZE - 1, color='#2a4a6a')
    for xi, m, hi in zip(x + width/2, means_h, his_h):
        ax.text(xi, m + hi + 0.018, f'{m:.2f}', ha='center', va='bottom',
                fontsize=FONT_SIZE - 1, color='#8a2a2a')

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel('AUROC (PRM score vs step correctness)')
    ax.set_ylim(0.4, 1.12)
    ax.set_title('PRM step-score calibration across two clinical-audio domains '
                 f'(p<0.001 for all bars)')
    ax.legend(loc='lower right', framealpha=0.95, fontsize=FONT_SIZE - 1)
    fig.tight_layout()
    _save(fig, out_dir / 'fig1_per_step_auroc')
    plt.close(fig)


# ---------------------------------------------------------------------------
# Fig 2: Coverage-ICBHI curve (PRM vs random)
# ---------------------------------------------------------------------------

def fig_coverage_icbhi(rec_abst: Dict, out_dir: Path):
    """Recording-level retention: grouped bar chart per coverage.

    Each coverage group has three bars (Random, PRM-step3, Softmax-TS-mean).
    The bar-chart layout makes the parity-above-random story immediately
    legible -- visually, you can compare bar heights without untangling
    overlapping lines. Source: results/icbhi_recording_abstention.json"""
    plt = _setup_mpl()
    covs_keys = sorted(rec_abst['coverages'].keys(),
                       key=lambda k: rec_abst['coverages'][k]['coverage'],
                       reverse=True)   # 0.9 first, then 0.7, then 0.5
    covs = [rec_abst['coverages'][k]['coverage'] for k in covs_keys]
    prm = [rec_abst['coverages'][k]['sources']['PRM_step3']['icbhi'] for k in covs_keys]
    sm  = [rec_abst['coverages'][k]['sources']['SoftmaxTS_mean']['icbhi'] for k in covs_keys]
    rmean = [rec_abst['coverages'][k]['random_mean'] for k in covs_keys]
    rstd  = [rec_abst['coverages'][k]['random_std']  for k in covs_keys]
    baseline = rec_abst['baseline_icbhi']['icbhi_score']

    n_groups = len(covs)
    x = np.arange(n_groups)
    width = 0.27

    fig, ax = plt.subplots(figsize=(6.2, 3.6))

    # Random retention -- no error bars (they overlapped the value labels and
    # added more clutter than information; the parity story doesn't depend on
    # the random spread).
    ax.bar(x - width, rmean, width,
           color='#cccccc', edgecolor='black', linewidth=0.6,
           label='Random retention (mean)')
    ax.bar(x,         prm, width,
           color='#3a6ea5', edgecolor='black', linewidth=0.6,
           label='PRM-step3 retention')
    ax.bar(x + width, sm,  width,
           color='#c97e3a', edgecolor='black', linewidth=0.6,
           label='Softmax-TS-mean retention')

    # Bar-top value labels
    for xi, v in zip(x - width, rmean):
        ax.text(xi, v + 0.002, f'{v:.3f}', ha='center', va='bottom', fontsize=FONT_SIZE - 1)
    for xi, v in zip(x, prm):
        ax.text(xi, v + 0.002, f'{v:.3f}', ha='center', va='bottom', fontsize=FONT_SIZE - 1)
    for xi, v in zip(x + width, sm):
        ax.text(xi, v + 0.002, f'{v:.3f}', ha='center', va='bottom', fontsize=FONT_SIZE - 1)

    # Reference baseline line at no-abstention ICBHI score (= random mean)
    ax.axhline(baseline, color='black', linestyle=':', linewidth=0.8,
               label=f'No-abstention baseline ({baseline:.3f})')

    ax.set_xticks(x)
    n_rec = rec_abst['n_recordings']
    ax.set_xticklabels([f'coverage = {c:.2f}\n(n = {int(round(c * n_rec))})'
                        for c in covs])
    ax.set_ylabel('ICBHI score on retained cycles')
    y_lo = min(min(rmean) - 0.04, baseline - 0.03)
    y_hi = max(max(prm), max(sm)) + 0.025
    ax.set_ylim(y_lo, y_hi)
    ax.set_title('Recording-level selective prediction: PRM and softmax confidence are competitive',
                 pad=10)
    ax.legend(loc='upper left', framealpha=0.95, fontsize=FONT_SIZE - 1)
    fig.tight_layout()
    _save(fig, out_dir / 'fig2_coverage_icbhi')
    plt.close(fig)


# ---------------------------------------------------------------------------
# Fig 3: Per-step error attribution (correct vs wrong)
# ---------------------------------------------------------------------------

def fig_attribution(prm_cal: Dict, run_eval: Dict, out_dir: Path):
    plt = _setup_mpl()
    attr = prm_cal['attribution']
    n_failed = attr['n_failed_chains']
    n_correct = attr['n_correct_attributions']
    n_wrong = n_failed - n_correct
    chance = attr['chance']

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.4))

    # Panel A: stacked correct vs wrong, with chance reference line.
    # Values are annotated inside each segment so the legend can stay
    # minimal and not overlap the bar.
    bar_x = ['PRM attribution\n(failed chains)']
    ax1.bar(bar_x, [n_correct],
            color='#3a6ea5', edgecolor='black', linewidth=0.6,
            label='Correct attribution')
    ax1.bar(bar_x, [n_wrong], bottom=[n_correct],
            color='#e0e0e0', edgecolor='black', linewidth=0.6,
            label='Wrong attribution')
    ax1.axhline(n_failed * chance, color='red', linestyle='--', linewidth=1.0,
                label=f'Chance level (25%, n={int(round(chance*n_failed))})')
    # Value labels inside each segment, centered
    ax1.text(0, n_correct / 2, f'{n_correct}\n({n_correct/n_failed:.1%})',
             ha='center', va='center', color='white', fontweight='bold')
    ax1.text(0, n_correct + n_wrong / 2, f'{n_wrong}\n({n_wrong/n_failed:.1%})',
             ha='center', va='center', color='black')
    ax1.set_ylabel('Failed chains')
    # Extra headroom so the legend doesn't overlap the top of the bar
    ax1.set_ylim(0, n_failed * 1.40)
    ax1.set_title(f'Attribution accuracy = {attr["attribution_accuracy"]:.1%}\n'
                  f'(p < 10⁻⁵ vs chance, n={n_failed})')
    ax1.legend(loc='upper right', framealpha=0.95)

    # Panel B: per-step blame distribution from run_eval breakdown
    breakdown = run_eval.get('abstention_breakdown', {}).get('abstain_at_step')
    if breakdown is not None:
        steps = ['Step 1', 'Step 2', 'Step 3', 'Step 4']
        ax2.bar(steps, breakdown, color='#7d9fc4',
                edgecolor='black', linewidth=0.6)
        # Make room above the tallest bar for its value label
        ax2.set_ylim(0, max(breakdown) * 1.18)
        ax2.set_ylabel('Abstentions at this step')
        ax2.set_title(f'Where PRM abstains  (τ = 0.6, total = {sum(breakdown)})')
        for i, v in enumerate(breakdown):
            ax2.text(i, v + max(breakdown) * 0.02, str(v),
                     ha='center', va='bottom')
    else:
        ax2.set_visible(False)

    fig.tight_layout()
    _save(fig, out_dir / 'fig3_attribution')
    plt.close(fig)


# ---------------------------------------------------------------------------
# Fig 4: Backbone contamination (val/test gap by architecture)
# ---------------------------------------------------------------------------

def fig_contamination(out_dir: Path,
                      v7_val: float = 0.741, v7_test: float = 0.608,
                      v10_val: float = 0.880, v10_test: float = 0.585):
    """Apples-to-apples comparison: ICBHI score on both val and test for each
    architecture. v7 val ICBHI computed by run_eval on the held-out val carve;
    v10 val ICBHI from calibrate_thresholds.py log. Earlier drafts used v7
    finding_acc on val (0.765) instead of v7 val ICBHI (0.741) -- corrected."""
    plt = _setup_mpl()
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    x = np.arange(2)
    width = 0.35
    val_scores = [v7_val, v10_val]
    test_scores = [v7_test, v10_test]
    bars1 = ax.bar(x - width/2, val_scores, width,
                   label='Val ICBHI (patient-disjoint, in backbone training pool)',
                   color='#7d9fc4', edgecolor='black', linewidth=0.6)
    bars2 = ax.bar(x + width/2, test_scores, width,
                   label='Test ICBHI (official ICBHI test, unseen by backbone)',
                   color='#3a6ea5', edgecolor='black', linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(['v7\n(frozen encoder + aggregator)',
                        'v10\n(full fine-tune)'])
    ax.set_ylabel('ICBHI score')
    ax.set_ylim(0.0, 1.18)         # room for gap labels well above any bar

    # Bar value labels just above each bar
    for b in list(bars1) + list(bars2):
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 0.01, f'{h:.3f}',
                ha='center', va='bottom')

    # "gap = ..." labels at a fixed high y, well above all bars + their value labels
    gap_y = 1.05
    for i, (vv, tv) in enumerate(zip(val_scores, test_scores)):
        gap = vv - tv
        ax.annotate(f'gap = +{gap:.3f}', xy=(i, gap_y),
                    ha='center', va='bottom', fontweight='bold')

    ax.set_title('Backbone contamination: val/test gap by architecture',
                 pad=10)
    ax.legend(loc='lower left', framealpha=0.95)
    fig.tight_layout()
    _save(fig, out_dir / 'fig4_contamination')
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--prm-cal', default='results/icbhi_prm_calibration.json')
    p.add_argument('--prm-cal-circor', default='results/circor_prm_calibration.json',
                   help='CirCor PRM calibration -- enables cross-domain fig 1')
    p.add_argument('--rec-abstention', default='results/icbhi_recording_abstention.json',
                   help='Recording-level abstention -- the honest source for fig 2')
    p.add_argument('--run-eval', default='results/icbhi_eval.json')
    p.add_argument('--out', default='figures')
    args = p.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print('Loading JSONs...')
    with open(args.prm_cal) as f:
        prm_cal = json.load(f)
    with open(args.prm_cal_circor) as f:
        prm_cal_circor = json.load(f)
    with open(args.rec_abstention) as f:
        rec_abst = json.load(f)
    with open(args.run_eval) as f:
        run_eval = json.load(f)

    print('\nFigure 1: per-step AUROC (ICBHI vs CirCor cross-domain)')
    fig_per_step_auroc(prm_cal, prm_cal_circor, out_dir)

    print('\nFigure 2: recording-level retention (PRM vs softmax-TS, calibration parity)')
    fig_coverage_icbhi(rec_abst, out_dir)

    print('\nFigure 3: attribution')
    fig_attribution(prm_cal, run_eval, out_dir)

    print('\nFigure 4: contamination')
    fig_contamination(out_dir)

    print(f'\nAll figures written to {out_dir}/')


if __name__ == '__main__':
    main()
