"""PhaseChain gap figure (post hoc, drawn from saved dev/out files of Parts 12, 13 and 15; no new computation): for each
(direction, seed, group), the over-credit gap of the findings step measured on the development patients,
acc(v00) - acc(v01r_own) at the transferred state, against the same quantity on the held-out outcome patients, which is
the deployed-accuracy gain of matched training (the lemma's part (a)).

  python make_fig_gap.py <part12_cf> <part13_cf> [<part15_cf> or -] <out.pdf>"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import glob
import os
import re
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt     # noqa: E402
import numpy as np                  # noqa: E402

plt.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42, 'font.size': 7, 'font.family': 'DejaVu Sans'})
STYLE = {'hf2spr': ('adults to children', '#c0392b', 'o'), 'spr2hf': ('children to adults', '#1f6fb2', 'o'),
         'hf2icbhi': ('adults to ICBHI', '#7f8c8d', 's'), 'spr2icbhi': ('children to ICBHI', '#27ae60', 's'),
         'mit2sv': ('ECG: MIT-BIH to SVDB', '#8e44ad', '^'), 'sv2mit': ('ECG: SVDB to MIT-BIH', '#d35400', '^')}


def gap(z):
    y = z['y']; ok = y != -100
    return float((z['v00'][0, 0][ok] == y[ok]).mean() - (z['v01r_own'][0, 0][ok] == y[ok]).mean())


def collect(base, pat, rx):
    pts = []
    if base == '-' or not os.path.isdir(base):
        return pts
    for fo in sorted(glob.glob(os.path.join(base, pat))):
        d = re.search(rx, os.path.basename(fo)).group(1)
        if d not in STYLE:
            continue
        pts.append((d, gap(np.load(fo.replace('_out.npz', '_dev.npz'))), gap(np.load(fo))))
    return pts


def main():
    p12, p13, p15, out = sys.argv[1:5]
    pts = (collect(p12, 'crosspop_*_s*_g*_out.npz', r'crosspop_(\w+?)_s\d') + collect(p13, 'mca_*_s*_g*_out.npz', r'mca_(\w+?)_s\d')
           + collect(p15, 'ecg15_*_s*_g*_out.npz', r'ecg15_(\w+?)_s\d'))
    fig, ax = plt.subplots(figsize=(3.45, 1.9))
    allv = [v for _, a, b in pts for v in (a, b)]
    lo, hi = min(allv + [-0.1]) - 0.02, max(allv + [0.1]) + 0.02
    ax.plot([lo, hi], [lo, hi], color='#999999', lw=0.6, ls=':', zorder=1)
    ax.axhline(0, color='#cccccc', lw=0.5); ax.axvline(0.02, color='#cccccc', lw=0.5, ls='--')
    for d, (lab, col, mk) in STYLE.items():
        a = [p for p in pts if p[0] == d]
        if a:
            ax.scatter([p[1] for p in a], [p[2] for p in a], s=9, color=col, marker=mk, alpha=0.75, lw=0, label=lab, zorder=3)
    r = np.corrcoef([p[1] for p in pts], [p[2] for p in pts])[0, 1]
    ax.text(0.03, 0.95, 'r = %.2f over %d runs' % (r, len(pts)), transform=ax.transAxes, fontsize=6.3, va='top')
    ax.set_xlabel('over-credit gap on development patients', fontsize=6.6)
    ax.set_ylabel('matched-training gain, held out', fontsize=6.6)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.tick_params(labelsize=6)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.legend(loc='lower right', fontsize=5.3, frameon=False, handletextpad=0.2, borderaxespad=0.1)
    fig.tight_layout(pad=0.2)
    fig.savefig(out)
    print('wrote', out, 'r %.3f n %d' % (r, len(pts)))


if __name__ == '__main__':
    main()
