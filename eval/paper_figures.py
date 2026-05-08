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
      Source: hardcoded numbers from prior runs (no JSON dump for these
      historical comparisons).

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


def _setup_mpl():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        'font.size':       9,
        'axes.titlesize':  10,
        'axes.labelsize':  9,
        'xtick.labelsize': 8,
        'ytick.labelsize': 8,
        'legend.fontsize': 8,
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

def fig_per_step_auroc(prm_cal: Dict, out_dir: Path):
    plt = _setup_mpl()
    ci = prm_cal['per_step_auroc_ci']
    steps = ['step1_quality', 'step2_segmentation', 'step3_finding', 'step4_diagnosis']
    labels = ['Step 1\nQuality', 'Step 2\nSegmentation', 'Step 3\nFinding', 'Step 4\nDiagnosis']
    means = [ci[s]['mean'] for s in steps]
    los   = [ci[s]['mean'] - ci[s]['lo'] for s in steps]
    his   = [ci[s]['hi'] - ci[s]['mean'] for s in steps]

    fig, ax = plt.subplots(figsize=(5.0, 3.0))
    x = np.arange(len(steps))
    bars = ax.bar(x, means, yerr=[los, his], capsize=4,
                  color='#3a6ea5', edgecolor='black', linewidth=0.6)
    ax.axhline(0.5, color='gray', linestyle='--', linewidth=0.8, label='Chance (AUROC = 0.5)')
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel('AUROC (PRM score vs step correctness)')
    ax.set_ylim(0.4, 1.0)
    ax.set_title(f'PRM step-score calibration\n(macro AUROC = {ci["macro"]["mean"]:.3f}, all p < 0.001)')
    for i, (m, lo, hi) in enumerate(zip(means, los, his)):
        ax.text(i, m + hi + 0.01, f'{m:.2f}', ha='center', fontsize=8)
    ax.legend(loc='lower right')
    fig.tight_layout()
    _save(fig, out_dir / 'fig1_per_step_auroc')
    plt.close(fig)


# ---------------------------------------------------------------------------
# Fig 2: Coverage-ICBHI curve (PRM vs random)
# ---------------------------------------------------------------------------

def fig_coverage_icbhi(abst: Dict, out_dir: Path):
    plt = _setup_mpl()
    covs_keys = sorted(abst['coverages'].keys(),
                       key=lambda k: abst['coverages'][k]['coverage'])
    covs = [abst['coverages'][k]['coverage'] for k in covs_keys]
    prm = [abst['coverages'][k]['prm_icbhi'] for k in covs_keys]
    rmean = [abst['coverages'][k]['random_icbhi_mean'] for k in covs_keys]
    rstd = [abst['coverages'][k]['random_icbhi_std'] for k in covs_keys]
    pvals = [abst['coverages'][k]['p_value'] for k in covs_keys]
    baseline = abst['baseline_icbhi']['icbhi_score']

    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    # Random distribution as a shaded band (mean +/- 1.96 std)
    rmean_arr = np.array(rmean)
    rstd_arr = np.array(rstd)
    band_lo = rmean_arr - 1.96 * rstd_arr
    band_hi = rmean_arr + 1.96 * rstd_arr
    ax.fill_between(covs, band_lo, band_hi, color='gray', alpha=0.2,
                    label='Random retention (95% interval)')
    ax.plot(covs, rmean, color='gray', linewidth=1.2, linestyle='--', label='Random retention (mean)')
    ax.plot(covs, prm, 'o-', color='#3a6ea5', linewidth=2, markersize=6,
            label='PRM-guided retention')
    ax.axhline(baseline, color='black', linestyle=':', linewidth=0.8,
               label=f'No abstention (ICBHI={baseline:.3f})')
    # Annotate p-values above PRM points
    for c, p_v, p_p in zip(covs, prm, pvals):
        sig = '***' if p_v < 0.001 else ('**' if p_v < 0.01 else ('*' if p_v < 0.05 else 'n.s.'))
        ax.annotate(f'p={p_p:.3f}\n{sig}', xy=(c, p_v), xytext=(0, 10),
                    textcoords='offset points', ha='center', fontsize=7)
    ax.set_xlabel('Coverage (fraction of cycles retained)')
    ax.set_ylabel('ICBHI score')
    ax.set_xlim(0.4, 1.0)
    ax.invert_xaxis()       # higher abstention (lower coverage) on the right
    ax.set_title('Cycle-level abstention: PRM-guided vs random retention')
    ax.legend(loc='lower left', framealpha=0.9)
    fig.tight_layout()
    _save(fig, out_dir / 'fig2_coverage_icbhi')
    plt.close(fig)


# ---------------------------------------------------------------------------
# Fig 3: Per-step error attribution (correct vs wrong)
# ---------------------------------------------------------------------------

def fig_attribution(prm_cal: Dict, run_eval: Dict, out_dir: Path):
    """Two-panel figure: (a) correct/wrong attribution counts; (b) blame
    distribution from attribution_breakdown if available."""
    plt = _setup_mpl()
    attr = prm_cal['attribution']
    n_failed = attr['n_failed_chains']
    n_correct = attr['n_correct_attributions']
    n_wrong = n_failed - n_correct
    chance = attr['chance']

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 3.0))

    # Panel A: stacked correct vs wrong
    ax1.bar(['PRM attribution\n(failed chains)'], [n_correct], color='#3a6ea5',
            edgecolor='black', linewidth=0.6, label=f'Correct ({n_correct})')
    ax1.bar(['PRM attribution\n(failed chains)'], [n_wrong], bottom=[n_correct],
            color='#e0e0e0', edgecolor='black', linewidth=0.6, label=f'Wrong ({n_wrong})')
    ax1.axhline(n_failed * chance, color='red', linestyle='--', linewidth=1,
                label=f'Chance = {chance*n_failed:.0f} ({chance*100:.0f}%)')
    ax1.set_ylabel('Failed chains')
    ax1.set_title(f'Attribution accuracy = {attr["attribution_accuracy"]:.1%}\n'
                  f'(p < 10⁻⁵ vs chance, n={n_failed})')
    ax1.legend(loc='center right', framealpha=0.9)

    # Panel B: per-step blame distribution from run_eval breakdown
    breakdown = run_eval.get('abstention_breakdown', {}).get('abstain_at_step')
    if breakdown is not None:
        steps = ['Step 1', 'Step 2', 'Step 3', 'Step 4']
        ax2.bar(steps, breakdown, color='#7d9fc4', edgecolor='black', linewidth=0.6)
        ax2.set_ylabel('Abstentions at this step')
        ax2.set_title(f'Where PRM abstains (τ=0.6, total={sum(breakdown)})')
        for i, v in enumerate(breakdown):
            ax2.text(i, v + 2, str(v), ha='center', fontsize=8)
    else:
        ax2.set_visible(False)

    fig.tight_layout()
    _save(fig, out_dir / 'fig3_attribution')
    plt.close(fig)


# ---------------------------------------------------------------------------
# Fig 4: Backbone contamination (val/test gap by architecture)
# ---------------------------------------------------------------------------

def fig_contamination(out_dir: Path,
                      v7_val: float = 0.765, v7_test: float = 0.608,
                      v10_val: float = 0.880, v10_test: float = 0.585):
    plt = _setup_mpl()
    fig, ax = plt.subplots(figsize=(5.0, 3.0))
    x = np.arange(2)
    width = 0.35
    val_scores = [v7_val, v10_val]
    test_scores = [v7_test, v10_test]
    bars1 = ax.bar(x - width/2, val_scores, width, label='Val (patient-disjoint, in backbone training pool)',
                   color='#7d9fc4', edgecolor='black', linewidth=0.6)
    bars2 = ax.bar(x + width/2, test_scores, width, label='Test (official ICBHI, unseen by backbone)',
                   color='#3a6ea5', edgecolor='black', linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(['v7\n(frozen encoder + aggregator)', 'v10\n(full fine-tune)'])
    ax.set_ylabel('Score (val: finding_acc; test: ICBHI score)')
    ax.set_ylim(0.0, 1.0)
    ax.set_title('Backbone contamination: val/test gap by architecture')
    # Annotate gap
    for i, (vv, tv) in enumerate(zip(val_scores, test_scores)):
        gap = vv - tv
        ax.annotate(f'gap = {gap:+.3f}', xy=(i, max(vv, tv) + 0.04),
                    ha='center', fontsize=8, fontweight='bold')
    for b in list(bars1) + list(bars2):
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 0.01, f'{h:.3f}',
                ha='center', fontsize=7)
    ax.legend(loc='lower right', framealpha=0.9)
    fig.tight_layout()
    _save(fig, out_dir / 'fig4_contamination')
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--prm-cal', default='results/icbhi_prm_calibration.json')
    p.add_argument('--abstention', default='results/icbhi_cycle_abstention.json')
    p.add_argument('--run-eval', default='results/icbhi_eval.json')
    p.add_argument('--out', default='figures')
    args = p.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print('Loading JSONs...')
    with open(args.prm_cal) as f:
        prm_cal = json.load(f)
    with open(args.abstention) as f:
        abst = json.load(f)
    with open(args.run_eval) as f:
        run_eval = json.load(f)

    print('\nFigure 1: per-step AUROC')
    fig_per_step_auroc(prm_cal, out_dir)

    print('\nFigure 2: coverage-ICBHI curve')
    fig_coverage_icbhi(abst, out_dir)

    print('\nFigure 3: attribution')
    fig_attribution(prm_cal, run_eval, out_dir)

    print('\nFigure 4: contamination')
    fig_contamination(out_dir)

    print(f'\nAll figures written to {out_dir}/')


if __name__ == '__main__':
    main()
