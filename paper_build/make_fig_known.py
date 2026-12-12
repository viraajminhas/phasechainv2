"""Part 19 figure (drawn from the scored summary; no new computation): the two credit ratios and their geometric mean
against the known reliability of a constructed step output, pooled over the five populations, for the least-squares
consumer (the case the proposition covers exactly) and the paper's logistic consumer in log-loss. The dashed diagonal is
the proposition's prediction for both ratios; the dotted line at 1 its prediction for the geometric mean.
Publication style (fig_style.py).

  python make_fig_known.py <part19_summary.json> <out.pdf>"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import json
import os
import sys

import fig_style as FS

FS.apply()
import matplotlib.pyplot as plt     # noqa: E402


def panel(ax, R, lv, title):
    ax.plot([0, 1], [0, 1], '--', color=FS.GREY, lw=0.8, zorder=0)
    ax.axhline(1.0, color=FS.LIGHT, lw=0.8, ls=':', zorder=0)
    for key, mk, col, lab in (('r_own', 'o', FS.BLUE, r'$C_{\mathrm{own}}/D^{*}$'), ('r_perf', 's', FS.ORANGE, r'$D^{*}/C_{\mathrm{perf}}$'),
                              ('gm', 'D', FS.TRUE, r'$\sqrt{C_{\mathrm{own}}C_{\mathrm{perf}}}/D^{*}$')):
        y = [v['T'] for v in R[key]]
        lo = [v['T'] - v['lo'] for v in R[key]]; hi = [v['hi'] - v['T'] for v in R[key]]
        ax.errorbar(lv, y, yerr=[lo, hi], fmt='-' + mk, color=col, ms=3.2, lw=0.9, capsize=1.5, elinewidth=0.6, label=lab)
    ax.set_xlim(0.05, 0.95); ax.set_ylim(0, 1.55)
    ax.set_xticks([0.15, 0.3, 0.5, 0.7, 0.85]); ax.set_xticklabels(['.15', '.30', '.50', '.70', '.85'])
    ax.set_title(title, pad=3)


def main():
    S = json.load(open(sys.argv[1]))
    lv = S['levels']
    big = os.environ.get('FIG_SCALE', '1') != '1'
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 1.5) if not big else (6.8, 3.0), sharey=True)
    panel(axes[0], S['readings']['ls'], lv, 'Least squares (exact case)')
    panel(axes[1], S['readings']['ll'], lv, 'Logistic consumer, log-loss')
    axes[0].set_ylabel('Credit ratio')
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=3, handlelength=1.8, columnspacing=1.4,
               borderaxespad=0.0, frameon=False)
    fig.supxlabel(r'Reliability $\lambda$ of the step output', y=-0.13, fontsize=plt.rcParams['axes.labelsize'])
    fig.subplots_adjust(wspace=0.08, top=0.86)
    fig.savefig(sys.argv[2])
    print('wrote', sys.argv[2])


if __name__ == '__main__':
    main()
