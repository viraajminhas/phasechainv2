"""Part 12 figure (post hoc, drawn from the frozen scorer's saved summary; no new computation): for each transfer
direction, record accuracy and abnormal-record recall at the four corner states (transferred; boundaries re-annotated;
findings re-annotated; both), and the transferred state's fixed-consumer labelling credit as an annotation.
   python make_fig_part12.py <part12_summary.json> <out.pdf>"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import json
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt     # noqa: E402

plt.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42, 'font.size': 7.5, 'font.family': 'DejaVu Sans'})
CORNERS = [('src', 'none'), ('seg', 'bound.'), ('lab', 'find.'), ('both', 'both')]
TITLES = {'hf2spr': '(a) adults to children', 'spr2hf': '(b) children to adults'}


def main():
    S = json.load(open(sys.argv[1]))
    R = S['readings']
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.7), sharey=True)
    for ax, d in zip(axes, ('hf2spr', 'spr2hf')):
        xs = range(len(CORNERS))
        acc = [R['acc_' + k]['per_dir'][d] for k, _ in CORNERS]
        rec = [R['abn_' + k]['per_dir'][d] for k, _ in CORNERS]
        ax.bar([x - 0.2 for x in xs], acc, 0.38, color='#c0392b', label='record accuracy')
        ax.bar([x + 0.2 for x in xs], rec, 0.38, color='#1f6fb2', label='abnormal-record recall')
        base = R['acc_src']['per_dir'][d]
        ax.axhline(base, color='#c0392b', lw=0.6, ls=':')
        ytext = 0.86 if d == 'hf2spr' else 0.64
        ax.text(1.5, ytext, 'ceiling credit of findings\nat the transferred state %+.3f' % R['credit_lab']['per_dir'][d],
                fontsize=5.4, color='#c0392b', ha='center', va='bottom', linespacing=1.1)
        ax.set_xticks(list(xs)); ax.set_xticklabels([n for _, n in CORNERS], fontsize=6.2)
        ax.set_title(TITLES[d], fontsize=7.2)
        ax.set_ylim(0, 0.98)
        ax.set_xlim(-0.55, 3.55)
        ax.tick_params(labelsize=6.2)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel('on held-out target patients', fontsize=6.6)
    axes[1].legend(loc='upper left', fontsize=5.6, frameon=False, handlelength=1.2, bbox_to_anchor=(-0.04, 1.04))
    fig.supxlabel('step re-annotated on every target patient (none, boundaries, findings, both)', fontsize=6.2, y=0.01)
    fig.tight_layout(pad=0.2, w_pad=0.5, rect=(0, 0.06, 1, 1))
    fig.savefig(sys.argv[2])
    print('wrote', sys.argv[2])


if __name__ == '__main__':
    main()
