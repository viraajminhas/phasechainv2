"""Part 11 figure (post hoc, drawn from the frozen scorer's saved summary; no new computation): record accuracy of the
status-quo heads and the retrained heads on segmenter events (S_1/16 ... S_1) and on annotated events, with the majority
label.   python make_fig_part11.py <part11_summary.json> <out.pdf>"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import json
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt     # noqa: E402

plt.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42, 'font.size': 7.5, 'font.family': 'DejaVu Sans'})


def main():
    S = json.load(open(sys.argv[1]))
    R = S['readings']
    xs = [0, 1, 2, 3, 4]
    xa = 5.4
    fig, ax = plt.subplots(figsize=(3.45, 1.62))
    ax.axhline(R['const'], color='#888888', lw=0.8, ls=':', zorder=1)
    ax.text(1.05, R['const'] + 0.003, 'majority label', color='#666666', fontsize=6.5, va='bottom')
    sq = R['sq_curve']
    ax.plot(xs, sq, '-o', color='#c0392b', ms=3, lw=1.2, label='status-quo heads (trained on annotated events)')
    ax.plot([4, xa], [sq[-1], R['sq_orc']], ':', color='#c0392b', lw=1)
    ax.plot([xa], [R['sq_orc']], 'o', color='#c0392b', ms=3)
    ax.plot([0, 4], [R['lrn_lo'], R['lrn_hi']], ':s', color='#1f6fb2', ms=3, lw=1.0,
            label='heads retrained on weakest segmenter output')
    ax.plot([4, xa], [R['lrn_hi'], R['lrn_orc']], ':', color='#1f6fb2', lw=1)
    ax.plot([xa], [R['lrn_orc']], 's', color='#1f6fb2', ms=3)
    ax.annotate('', xy=(0, R['sq_orc']), xytext=(0, sq[0]),
                arrowprops=dict(arrowstyle='<->', color='#c0392b', lw=0.8, shrinkA=0, shrinkB=0))
    ax.plot([0, xa], [R['sq_orc'], R['sq_orc']], color='#c0392b', lw=0.4, alpha=0.4)
    ax.text(0.12, (R['sq_orc'] + sq[0]) / 2, 'status-quo credit %+.3f' % (R['sq_orc'] - sq[0]), color='#c0392b', fontsize=6.5, va='center')
    ax.annotate('', xy=(0.75, R['lrn_orc']), xytext=(0.75, R['lrn_lo']),
                arrowprops=dict(arrowstyle='<->', color='#1f6fb2', lw=0.8, shrinkA=0, shrinkB=0))
    ax.text(0.87, (R['lrn_orc'] + R['lrn_lo']) / 2 + 0.004, 'retrained credit %+.3f' % (R['lrn_orc'] - R['lrn_lo']), color='#1f6fb2',
            fontsize=6.5, va='center')
    ax.set_xticks(xs + [xa])
    ax.set_xticklabels(['1/16', '1/8', '1/4', '1/2', '1', 'annotated'])
    ax.set_xlabel('events from a segmenter trained on this fraction of patients', fontsize=6.8)
    ax.set_ylabel('record accuracy')
    ax.set_xlim(-0.3, xa + 0.3)
    lo = min(sq[0], R['const']) - 0.03
    ax.set_ylim(lo, max(R['sq_orc'], R['lrn_orc']) + 0.02)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.legend(loc='lower right', bbox_to_anchor=(1.0, 0.02), fontsize=6, frameon=False, handlelength=1.6)
    fig.tight_layout(pad=0.2)
    fig.savefig(sys.argv[2])
    print('wrote', sys.argv[2])


if __name__ == '__main__':
    main()
