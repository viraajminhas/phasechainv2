"""Cosmetic copy for paper_v11 (labels only: re-check, annotation level, event F1). Part 10 figure, cosmetic copy of the frozen make_fig_part10.py made after the read (labels, title, spacing only;
same data and computation).

  python make_fig_part10.py <cf_dir> <triage_cf_dir> <out_pdf>

(a, b) SPRSound and HF_Lung, out-of-patient (cluster) outcomes, mean over seeds and outer groups: record-label accuracy as
one step's annotated fraction grows (averaged over the other step's levels), and the segmenter's own event F1 (dashed,
right axis). (c) Listen-again triage: record accuracy after one 2-s re-listen chosen by each policy (SPRSound).
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import glob
import json
import os
import re
import sys

import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42
import matplotlib.pyplot as plt     # noqa: E402
import numpy as np                  # noqa: E402

IGN = -100


def floor(cf_dir, ds):
    """majority-class floor on the outcome records (training-pool majority of each fold; one seed)."""
    fs = sorted(glob.glob(os.path.join(cf_dir, 'alloc_cf_%s_s*_g*_out.npz' % ds)))
    s0 = re.search(r'_s(\d+)_g', os.path.basename(fs[0])).group(1)
    c = t = 0
    for f in fs:
        if '_s%s_' % s0 not in f:
            continue
        z = np.load(f); ok = z['y'] != IGN
        c += int((z['y'][ok] == int(z['const'])).sum()); t += int(ok.sum())
    return c / t


def surfaces(cf_dir, ds):
    A, F = [], []
    for f in sorted(glob.glob(os.path.join(cf_dir, 'alloc_cf_%s_s*_g*_out.npz' % ds))):
        z = np.load(f); y = z['y']; ok = y != IGN
        A.append((z['v00'][..., ok] == y[ok]).mean(-1))
        F.append(2 * z['seg_hits'].sum(1) / np.maximum(1, z['seg_npred'].sum(1) + z['seg_nann'].sum(1)))
    return (np.mean(A, 0), np.mean(F, 0), np.array(z['fracs'])) if A else (None, None, None)


def main():
    cf, tri, out = sys.argv[1], sys.argv[2], sys.argv[3]
    ph = json.load(open(sys.argv[4])) if len(sys.argv) > 4 else None     # post-hoc intervals (make_part10_posthoc.py)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 1.9), gridspec_kw=dict(width_ratios=[1, 1, 1.0]))
    cols = dict(seg='#b2182b', lab='#2166ac')
    for ax, ds, title in ((axes[0], 'sprsound', '(a) SPRSound'), (axes[1], 'hflung', '(b) HF\\_Lung')):
        A, F, fr = surfaces(cf, ds)
        if A is None:
            ax.set_visible(False); continue
        x = np.log2(fr)
        ax.plot(x, A.mean(1), '-o', color=cols['seg'], ms=3, lw=1.4, label='more segmentation labels')
        ax.plot(x, A.mean(0), '-s', color=cols['lab'], ms=3, lw=1.4, label='more finding labels')
        ax.set_xticks(x); ax.set_xticklabels(['1/16', '1/8', '1/4', '1/2', '1'], fontsize=6.5)
        ax.set_xlabel('annotation level (share of patients)', fontsize=7)
        ax.set_ylabel('record accuracy', fontsize=7)
        ax.tick_params(labelsize=6.5)
        ax2 = ax.twinx()
        ax2.plot(x, F, '--', color=cols['seg'], lw=1, alpha=0.7, label='segmentation event F1')
        ax2.set_ylabel('segmenter event F1 (dashed)', fontsize=6.5, color=cols['seg'])
        ax2.tick_params(labelsize=6, colors=cols['seg'])
        ax.set_title(title.replace('\\_', '_'), fontsize=7.5)
        fl = floor(cf, ds)
        lo_y, hi_y = ax.get_ylim()
        if fl >= lo_y - 0.03:
            ax.axhline(fl, color='#777777', lw=0.8, ls=':')
            ax.set_ylim(min(lo_y, fl - 0.005), hi_y)
            ax.text(x[-1], fl + 0.002, 'majority label', fontsize=5.5, color='#555555', ha='right', va='bottom')
        else:
            ax.text(x[-1], lo_y + 0.004, 'majority label\n%.2f (off axis)' % fl, fontsize=5.5, color='#555555', ha='right', va='bottom')
        if ds == 'sprsound':
            h1, _ = ax.get_legend_handles_labels(); h2, _ = ax2.get_legend_handles_labels()
            fig.legend(h1 + h2, ['more segmentation annotation', 'more finding annotation',
                                 "segmenter's own event F1 (right axis)"],
                       fontsize=6.3, loc='lower left', bbox_to_anchor=(0.03, 0.0), ncol=3, frameon=False)
    fs = sorted(glob.glob(os.path.join(tri, 'triage_cf_sprsound_s*_g*.npz')))
    ax = axes[2]
    if fs:
        pol = [('none', 'no re-check'), ('rand', 'random'), ('sal', 'clip attention'), ('conf', 'least confident'),
               ('abn', 'abnormal probability'), ('evsi', 'expected consequence'), ('oracle', 'oracle')]
        by = {}
        for f in fs:
            seed = int(re.search(r'_s(\d+)_g\d+', os.path.basename(f)).group(1))
            by.setdefault(seed, []).append(np.load(f))
        acc = [np.mean([np.mean(np.concatenate([(z['pred_' + p] == z['y'])[z['y'] != IGN] for z in zs])) for zs in by.values()])
               for p, _ in pol]
        colors = ['#bbbbbb'] * 5 + ['#2166ac', '#dddddd']
        xerr = None
        if ph:
            T = ph['triage']
            xerr = np.array([[acc[i] - T[p]['lo'] for i, (p, _) in enumerate(pol)], [T[p]['hi'] - acc[i] for i, (p, _) in enumerate(pol)]])
        ax.barh(range(len(pol)), acc, color=colors, edgecolor='k', lw=0.4, xerr=xerr, error_kw=dict(lw=0.6, capsize=1.5))
        ax.set_yticks(range(len(pol))); ax.set_yticklabels([n for _, n in pol], fontsize=6.3)
        lo = min(acc) - 0.07
        ax.set_xlim(lo, 1.0)
        ax.set_xlabel('record accuracy', fontsize=7)
        ax.tick_params(labelsize=6.3)
        ax.set_title('(c) 2-s re-check', fontsize=7.5)
    fig.tight_layout(pad=0.3, w_pad=1.4, rect=(0, 0.075, 1, 1))
    fig.savefig(out)
    print('wrote', out)


if __name__ == '__main__':
    main()
