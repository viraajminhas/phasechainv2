"""Figure 1: the evidence ladder on the three test sets. One panel per step; within a panel, one
column per dataset; markers for floor, confidence, ensemble, Z, geometry, ZW, placebo (seed means
with seed-sd bars). Reads test/report_{ds}_audioset.json written by report_test.py.

usage: python make_fig.py <out.pdf>
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42
matplotlib.rcParams['font.size'] = 7.5

ROOT = os.environ.get('PV3_ROOT', r'C:\Projects\PhaseChainV3')
DS = [('icbhi', 'ICBHI'), ('sprsound', 'SPRS'), ('circor', 'CirCor')]
STEPS = [('quality', '1 quality'), ('segment', '2 segmentation'), ('finding', '3 finding (recording)'),
         ('per-cycle', '3 finding (per cycle)'), ('diagnosis', '4 diagnosis')]
ARMS = [('blind', 'audio-blind floor', 'o', '#7f7f7f'), ('conf', 'confidence', 's', '#1f77b4'),
        ('ens', '5-model ensemble', 'P', '#9467bd'), ('Z', 'verifier, same evidence ($Z$)', '^', '#ff7f0e'),
        ('geom', 'boundary geometry only', 'v', '#8c564b'), ('ZW', 'verifier + unused evidence ($ZW$)', 'D', '#d62728'),
        ('placebo', 'placebo $W$ (other patient)', 'x', '#2ca02c')]


def main():
    out = sys.argv[1]
    R = {ds: json.load(open(os.path.join(ROOT, 'test', f'report_{ds}_audioset.json'))) for ds, _ in DS}
    fig, axes = plt.subplots(1, len(STEPS), figsize=(7.1, 1.9), sharey=True)
    for ax, (st, title) in zip(axes, STEPS):
        for j, (ds, dname) in enumerate(DS):
            a = R[ds]['auroc']
            for k, (arm, lab, mk, col) in enumerate(ARMS):
                key = f'{st}/{arm}'
                if key not in a or a[key]['mean'] is None:
                    continue
                m, sd = a[key]['mean'], a[key]['sd']
                x = j + (k - 3.0) * 0.10
                ax.errorbar(x, m, yerr=sd, fmt=mk, color=col, ms=3.8, mew=1.0, capsize=0, elinewidth=0.7,
                            label=lab if (j == 0 and st == 'segment') else None)
        ax.set_xticks(range(len(DS)))
        ax.set_xticklabels([d for _, d in DS], fontsize=6.5)
        ax.set_title(title, fontsize=7.5)
        ax.axhline(0.5, color='k', lw=0.4, ls=':')
        ax.set_xlim(-0.6, len(DS) - 0.4)
        ax.grid(axis='y', lw=0.3, alpha=0.5)
        ax.tick_params(axis='y', labelsize=6.5)
    axes[0].set_ylabel('error-detection AUROC', fontsize=7)
    axes[0].set_ylim(0.4, 1.0)
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=4, fontsize=6.5, frameon=False, bbox_to_anchor=(0.5, -0.12),
               handletextpad=0.3, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out, bbox_inches='tight')
    print('wrote', out)


if __name__ == '__main__':
    main()
