"""Combined figure for paper_v12 (post hoc, drawn after scoring from the frozen scorers' saved output; no new computation).
Panels (a)-(c) are make_fig_part10_v11.py unchanged (itself a cosmetic copy of the frozen make_fig_part10.py); panel (d) is
make_fig_part11.py's drawing of Part 11's saved summary, placed in the same strip to save a column figure.

  python make_fig_p10p11.py <part10 cf_dir> <triage_cf_dir> <part10 posthoc.json> <part11_summary.json> <out_pdf>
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

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from make_fig_part10_v11 import floor, surfaces, IGN     # noqa: E402


def panel_part11(ax, S):
    R = S['readings']
    xs = [0, 1, 2, 3, 4]
    xa = 5.4
    ax.axhline(R['const'], color='#888888', lw=0.8, ls=':', zorder=1)
    ax.text(1.05, R['const'] + 0.003, 'majority label', color='#666666', fontsize=5.5, va='bottom')
    sq = R['sq_curve']
    ax.plot(xs, sq, '-o', color='#c0392b', ms=2.5, lw=1.1, label='status-quo heads')
    ax.plot([4, xa], [sq[-1], R['sq_orc']], ':', color='#c0392b', lw=0.9)
    ax.plot([xa], [R['sq_orc']], 'o', color='#c0392b', ms=2.5)
    ax.plot([0, 4], [R['lrn_lo'], R['lrn_hi']], ':s', color='#1f6fb2', ms=2.5, lw=0.9, label='retrained heads')
    ax.plot([4, xa], [R['lrn_hi'], R['lrn_orc']], ':', color='#1f6fb2', lw=0.9)
    ax.plot([xa], [R['lrn_orc']], 's', color='#1f6fb2', ms=2.5)
    ax.annotate('', xy=(0, R['sq_orc']), xytext=(0, sq[0]),
                arrowprops=dict(arrowstyle='<->', color='#c0392b', lw=0.7, shrinkA=0, shrinkB=0))
    ax.plot([0, xa], [R['sq_orc'], R['sq_orc']], color='#c0392b', lw=0.4, alpha=0.4)
    ax.text(0.12, (R['sq_orc'] + sq[0]) / 2, 'credit %+.3f' % (R['sq_orc'] - sq[0]), color='#c0392b', fontsize=5.5, va='center')
    ax.annotate('', xy=(0.75, R['lrn_orc']), xytext=(0.75, R['lrn_lo']),
                arrowprops=dict(arrowstyle='<->', color='#1f6fb2', lw=0.7, shrinkA=0, shrinkB=0))
    ax.text(0.87, (R['lrn_orc'] + R['lrn_lo']) / 2 + 0.004, 'credit %+.3f' % (R['lrn_orc'] - R['lrn_lo']), color='#1f6fb2',
            fontsize=5.5, va='center')
    ax.set_xticks(xs + [xa])
    ax.set_xticklabels(['1/16', '', '1/4', '', '1', 'annot.'], fontsize=6)
    ax.set_xlabel("segmenter's level", fontsize=6.5)
    ax.set_ylabel('record accuracy', fontsize=6.8)
    ax.tick_params(labelsize=6.3)
    ax.set_xlim(-0.3, xa + 0.3)
    lo = min(sq[0], R['const']) - 0.03
    ax.set_ylim(lo, max(R['sq_orc'], R['lrn_orc']) + 0.04)
    ax.legend(loc='lower right', bbox_to_anchor=(1.02, -0.02), fontsize=5.4, frameon=False, handlelength=1.2,
              labelspacing=0.2, borderaxespad=0.1)
    ax.set_title('(d) Two sets of heads', fontsize=7.5)


def main():
    cf, tri, phf, p11f, out = sys.argv[1:6]
    ph = json.load(open(phf))
    S11 = json.load(open(p11f))
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 1.66))
    cols = dict(seg='#b2182b', lab='#2166ac')
    for ax, ds, title in ((axes[0], 'sprsound', '(a) SPRSound'), (axes[1], 'hflung', '(b) HF\\_Lung')):
        A, F, fr = surfaces(cf, ds)
        x = np.log2(fr)
        ax.plot(x, A.mean(1), '-o', color=cols['seg'], ms=3, lw=1.4, label='more segmentation labels')
        ax.plot(x, A.mean(0), '-s', color=cols['lab'], ms=3, lw=1.4, label='more finding labels')
        ax.set_xticks(x); ax.set_xticklabels(['1/16', '', '1/4', '', '1'], fontsize=6.5)
        ax.set_xlabel('annotation level (share of patients)', fontsize=6.5)
        ax.set_ylabel('record accuracy', fontsize=6.8)
        ax.tick_params(labelsize=6.3)
        ax2 = ax.twinx()
        ax2.plot(x, F, '--', color=cols['seg'], lw=1, alpha=0.7, label='segmentation event F1')
        if ds == 'sprsound':
            ax2.set_ylabel('event F1 (dashed)', fontsize=6.3, color=cols['seg'], labelpad=1)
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
                       fontsize=6.3, loc='lower left', bbox_to_anchor=(0.02, 0.0), ncol=3, frameon=False)
    fs = sorted(glob.glob(os.path.join(tri, 'triage_cf_sprsound_s*_g*.npz')))
    ax = axes[2]
    pol = [('none', 'no re-check'), ('rand', 'random'), ('sal', 'clip attention'), ('conf', 'least confident'),
           ('abn', 'abn. probability'), ('evsi', 'exp. consequence'), ('oracle', 'oracle')]
    by = {}
    for f in fs:
        seed = int(re.search(r'_s(\d+)_g\d+', os.path.basename(f)).group(1))
        by.setdefault(seed, []).append(np.load(f))
    acc = [np.mean([np.mean(np.concatenate([(z['pred_' + p] == z['y'])[z['y'] != IGN] for z in zs])) for zs in by.values()])
           for p, _ in pol]
    colors = ['#bbbbbb'] * 5 + ['#2166ac', '#dddddd']
    T = ph['triage']
    xerr = np.array([[acc[i] - T[p]['lo'] for i, (p, _) in enumerate(pol)], [T[p]['hi'] - acc[i] for i, (p, _) in enumerate(pol)]])
    ax.barh(range(len(pol)), acc, color=colors, edgecolor='k', lw=0.4, xerr=xerr, error_kw=dict(lw=0.6, capsize=1.5))
    ax.set_yticks(range(len(pol))); ax.set_yticklabels([n for _, n in pol], fontsize=6.0)
    ax.set_xlim(min(acc) - 0.07, 1.0)
    ax.set_xlabel('record accuracy', fontsize=7)
    ax.tick_params(labelsize=6.3)
    ax.set_title('(c) 2-s re-check', fontsize=7.5)
    panel_part11(axes[3], S11)
    fig.subplots_adjust(left=0.07, right=0.975, bottom=0.31, top=0.88, wspace=1.05)
    fig.savefig(out)
    print('wrote', out)


if __name__ == '__main__':
    main()
