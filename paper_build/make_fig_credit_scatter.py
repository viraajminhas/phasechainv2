"""Credits against the true value (drawn from the scored summaries; no new computation). For each of the fifteen transfer
settings of Parts 11-15 and 20, the textbook credit and the annotation-trained credit of the step under study plotted against
its matched credit (the value of perfect annotation), in record accuracy on held-out patients. Publication style
(fig_style.py).

  python make_fig_credit_scatter.py <out.pdf>"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import json
import os
import sys

import fig_style as FS

FS.apply()
import matplotlib.pyplot as plt     # noqa: E402

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def J(part):
    return json.load(open(os.path.join(R, 'artifacts', 'part%d' % part, 'out', 'part%d_summary.json' % part)))['readings']


def settings():
    """(name, textbook credit, matched credit, annotation-trained credit), as make_fig_bracket.py builds them"""
    rows = []
    r = J(11)
    rows.append(('SPRSound neural heads', r['lrn_orc'] - r['lrn_lo'], r['sq_orc'] - r['lrn_lo'], r['sq_orc'] - r['sq_curve'][0]))
    r = J(14)
    for d in ('hflung', 'icbhi_rec'):
        rows.append(('neural heads ' + d, r['c_own']['per_dir'][d], r['d_star']['per_dir'][d], r['c_perf']['per_dir'][d]))
    r = J(12)
    for d in ('hf2spr', 'spr2hf'):
        rows.append((d, r['credit_lab']['per_dir'][d], r['credit_lab_refit']['per_dir'][d], r['cperf_lab']['per_dir'][d]))
    r = J(13)
    for d in ('hf2icbhi', 'spr2icbhi'):
        for suf in ('', '_g'):
            rows.append((d + suf, r['credit_lab' + suf]['per_dir'][d], r['credit_lab_refit' + suf]['per_dir'][d], r['cperf_lab' + suf]['per_dir'][d]))
    r = J(15)
    for d in ('mit2sv', 'sv2mit'):
        rows.append((d, r['credit_lab']['per_dir'][d], r['credit_lab_refit']['per_dir'][d], r['cperf_lab']['per_dir'][d]))
    r = J(20)
    for d in ('mit2inc', 'sv2inc', 'inc2mit', 'inc2sv'):
        rows.append((d, r['credit_lab']['per_dir'][d], r['credit_lab_refit']['per_dir'][d], r['cperf_lab']['per_dir'][d]))
    return rows


def main():
    rows = settings()
    fig, ax = plt.subplots(figsize=(3.3, 2.6) if os.environ.get('FIG_SCALE', '1') == '1' else (6.0, 4.9))
    lo, hi = -0.04, 0.60
    ax.plot([lo, hi], [lo, hi], color=FS.TRUE, lw=0.6, ls=(0, (4, 3)), zorder=1, label='equal to the true value')
    for _, own, dst, perf in rows:
        ax.plot([dst, dst], [own, perf], color=FS.LIGHT, lw=0.6, zorder=2)
    ax.scatter([r[2] for r in rows], [r[3] for r in rows], s=16, marker='^', color=FS.ORANGE, edgecolor='none', zorder=4,
               label='annotation-trained credit')
    ax.scatter([r[2] for r in rows], [r[1] for r in rows], s=16, facecolor='white', edgecolor=FS.BLUE, lw=1.0, zorder=5,
               label='textbook credit')
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect('equal')
    ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]); ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    ax.set_xlabel('Matched credit (true value of perfect annotation)')
    ax.set_ylabel('Credit reported by ceiling analysis')
    ax.legend(loc='lower right', handletextpad=0.4)
    fig.savefig(sys.argv[1])
    print('wrote', sys.argv[1], len(rows), 'settings')


if __name__ == '__main__':
    main()
