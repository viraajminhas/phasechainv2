"""Forest plot of the pre-registered tests behind the paper's claims that passed (drawn from the scored summaries; no new
computation). Two stacked panels because the units differ: the theory's bounds are tested in log-loss (nats), the
practical claims in record accuracy. Each row: estimate (dot) with its 95% interval; the vertical line marks where the
test passes (0, or -margin for non-inferiority). Every test, including those that did not pass, is in the supplement.

  python make_fig_tests.py <out.pdf>"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt     # noqa: E402

plt.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42, 'font.size': 7, 'font.family': 'DejaVu Sans'})
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INK, MUTED, DOT, GRID = '#0b0b0b', '#52514e', '#2a78d6', '#c8c7c2'


def T(part, key, flip=False):
    v = json.load(open(os.path.join(R, 'artifacts', 'part%d' % part, 'out', 'part%d_summary.json' % part)))['tests'][key]
    t, lo, hi = v['T'], v['lo'], v['hi']
    if flip:                                    # a "less than 0" test shown as its positive counterpart
        t, lo, hi = -t, -hi, -lo
    return t, lo, hi, float(v.get('margin') or 0.0)


PANELS = [
    ('Theory: the two bounds (log-loss, nats)', [
        ('textbook credit is at most the matched credit', None),
        ('ICBHI, logistic consumer (T1)', T(13, 'QL')),
        ('ICBHI, tree consumer (T3)', T(13, 'GQL')),
        ('ECG, beat labels (Y1)', T(15, 'QL')),
        ('ECG, beat detection (KL)', T(17, 'KL')),
        ('annotation-trained credit is at least the matched credit', None),
        ('ICBHI, logistic consumer (T2)', T(13, 'QH')),
        ('ICBHI, tree consumer (T4)', T(13, 'GQH')),
        ('ECG, beat labels (Y2)', T(15, 'QH')),
        ('ECG, beat detection (KH)', T(17, 'KH')),
    ]),
    ('Practice (record accuracy)', [
        ('training: better than the status-quo consumer', None),
        ('ECG, matched consumer (Y3)', T(15, 'E1')),
        ('ECG weak detector, safe choice (KS)', T(17, 'S1')),
        ('attribution, adults to children', None),
        ('re-annotation beat textbook credit (R2)', T(12, 'R2')),
        ('matched above textbook credit (R4)', T(12, 'R4')),
        ('findings beat the textbook choice (R3)', T(12, 'R3', flip=True)),
        ('choosing the step to annotate', None),
        ('findings beat boundaries, realized (R1)', T(12, 'R1')),
        ('matched credit favors findings (R5)', T(12, 'R5')),
        ('ECG weak detector, vs always-findings (KA)', T(17, 'K1')),
        ('pipeline against an end-to-end model', None),
        ('lungs, findings annotated (Z2)', T(16, 'W2')),
    ]),
]


def draw(ax, rows, title, xlim):
    n = len(rows)
    ys, labels = [], []
    for k, (lab, v) in enumerate(rows):
        y = n - 1 - k
        if v is None:
            ax.text(-1.02, y, lab, ha='left', va='center', fontsize=5.7, style='italic', color=MUTED, transform=ax.get_yaxis_transform(), clip_on=False)
            continue
        t, lo, hi, margin = v
        ax.plot([lo, hi], [y, y], color=DOT, lw=1.4, solid_capstyle='round', zorder=2)
        ax.plot(t, y, 'o', color=DOT, ms=4.2, mec='white', mew=0.7, zorder=3)
        ax.plot([-margin, -margin], [y - 0.38, y + 0.38], color=INK, lw=0.9, zorder=1)
        ax.text(1.02, y, '%+.3f' % t, ha='left', va='center', fontsize=5.4, color=MUTED, transform=ax.get_yaxis_transform(), clip_on=False)
        ys.append(y); labels.append(lab)
    ax.axvline(0, color=GRID, lw=0.6, zorder=0)
    ax.set_yticks(ys); ax.set_yticklabels(labels, fontsize=5.5, color=INK)
    ax.tick_params(axis='y', length=0, pad=3); ax.tick_params(axis='x', labelsize=5.8, colors=MUTED, length=2)
    ax.set_xlim(*xlim); ax.set_ylim(-0.7, n - 0.3)
    for s in ('top', 'right', 'left'):
        ax.spines[s].set_visible(False)
    ax.spines['bottom'].set_color(GRID)
    ax.text(-1.02, 1.0, title, ha='left', va='bottom', fontsize=6.6, weight='bold', color=INK, transform=ax.transAxes)


def main():
    out = sys.argv[1]
    hs = [len(p[1]) for p in PANELS]
    fig, axes = plt.subplots(2, 1, figsize=(3.45, 0.142 * sum(hs) + 0.75), gridspec_kw=dict(height_ratios=hs, hspace=0.30))
    draw(axes[0], PANELS[0][1], PANELS[0][0], (-0.08, 1.45))
    draw(axes[1], PANELS[1][1], PANELS[1][0], (-0.04, 0.24))
    fig.subplots_adjust(left=0.505, right=0.885, top=0.955, bottom=0.04)
    fig.savefig(out)
    print('wrote', out, sum(1 for p in PANELS for r in p[1] if r[1] is not None), 'tests')


if __name__ == '__main__':
    main()
