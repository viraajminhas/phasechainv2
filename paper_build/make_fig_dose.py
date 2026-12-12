"""Part 17 dose-response figure (drawn from the scored summary's per-keep readings; no new computation): as the source
detector keeps fewer of its beats, what re-annotating detection or findings realized and the matched credit of each step,
on held-out patients; the share of runs in which the matched credit chose detection is printed under each rate.
Publication style (fig_style.py).

  python make_fig_dose.py <part17_summary.json> <out.pdf>"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import json
import os
import sys

import fig_style as FS

FS.apply()
import matplotlib.pyplot as plt     # noqa: E402


def main():
    S = json.load(open(sys.argv[1]))
    keeps = sorted((int(k) for k in S['per_keep']), reverse=True)        # 50, 30, 20, 10: weaker to the right
    pk = lambda k, r: S['per_keep'][str(k)][r]['T']
    det = lambda k: 100 * sum(v['detection'] for key, v in S['decisions'][str(k)].items() if key.endswith('|matched')) / 2
    x = list(range(len(keeps)))
    fig, ax = plt.subplots(figsize=(3.3, 2.1) if os.environ.get('FIG_SCALE', '1') == '1' else (6.6, 4.0))
    ax.axhline(0, color=FS.LIGHT, lw=0.6, zorder=0)
    ax.plot(x, [pk(k, 'gain_seg') for k in keeps], '-o', color=FS.VIOLET, ms=3.5, label='Detection, realized gain')
    ax.plot(x, [pk(k, 'dstar_seg') for k in keeps], '--', color=FS.VIOLET, label='Detection, matched credit')
    ax.plot(x, [pk(k, 'gain_lab') for k in keeps], '-s', color=FS.GREEN, ms=3.2, label='Findings, realized gain')
    ax.plot(x, [pk(k, 'dstar_lab') for k in keeps], '--', color=FS.GREEN, label='Findings, matched credit')
    ax.set_xticks(x); ax.set_xticklabels(['%d%%' % k for k in keeps])
    ax.set_xlabel('Beats kept by the weakened detector')
    ax.set_ylabel('Accuracy gain')
    vals = [pk(k, r) for k in keeps for r in ('gain_seg', 'gain_lab', 'dstar_seg', 'dstar_lab')]
    ax.set_ylim(min(vals + [0]) - 0.03, max(vals) + 0.03); ax.set_xlim(-0.3, len(keeps) - 0.7)
    ax.legend(loc='lower left', bbox_to_anchor=(0.0, 1.0), ncol=2, handlelength=2.2, columnspacing=1.2)
    fig.savefig(sys.argv[2])
    print('wrote', sys.argv[2], {k: round(det(k)) for k in keeps})


if __name__ == '__main__':
    main()
