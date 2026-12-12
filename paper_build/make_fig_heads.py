"""Central figure: SPRSound diagnosis accuracy of each head variant on every kind of cycle set the cascade
or the repair can execute, with the per-seed values. Generated from <root>/<sub>/method_sprsound_audioset-
{variant}_seed*.npz and edt_side_sprsound_audioset_seed*.json (no number is typed by hand).

usage: python make_fig_heads.py <out.pdf> [test|dev]
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import glob
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42
matplotlib.rcParams['font.size'] = 7.5

ROOT = os.environ.get('PV3_ROOT', r'C:\Projects\PhaseChainV3')
DS, BB = 'sprsound', 'audioset'
# validated categorical slots 1-4 (dataviz reference palette, light); marker shape is the secondary encoding
HEADS = [('sq', 'status quo', '#2a78d6', 'o'),
         ('det', 'detector-trained', '#eb6834', 's'),
         ('jit', 'jitter-trained', '#1baf7a', 'D'),
         ('edt', 'search-trained', '#eda100', '^')]
FAMILIES = [('annotated', 'annotated (oracle)'), ('detector', 'detector'), ('perturb', 'perturbed'),
            ('merge', 'merged'), ('split', 'split'), ('grid', 'periodicity grids'), ('pick', 'repair pick (SC)'),
            ('heldout', 'untrained periods')]
KIND = {'detector': 0, 'perturb': 1, 'merge': 2, 'split': 3, 'grid': 4}
INK, MUTED = '#1f1f1e', '#6b6a63'


def files(sub, variant):
    fs = sorted(glob.glob(os.path.join(ROOT, sub, f'method_{DS}_{BB}-{variant}_seed*.npz')),
                key=lambda f: int(f.rsplit('seed', 1)[1][:-4]))
    return fs, [int(f.rsplit('seed', 1)[1][:-4]) for f in fs]


def per_seed(sub, variant):
    fs, seeds = files(sub, variant)
    out = {k: [] for k, _ in FAMILIES}
    for f, s in zip(fs, seeds):
        with np.load(f) as z:
            hd = z['has_diag'].astype(bool)
            out['annotated'].append(z['oracle_diag_none'][hd].mean())
            out['pick'].append(z['SC_diag_none'][hd].mean())
            for fam, k in KIND.items():
                sel = z['cand_kind'] == k
                out[fam].append(z['cand_diag'][hd][:, sel].mean())
            const = z['const_diag'][hd].mean() if 'const_diag' in z.files else np.nan
        side = os.path.join(ROOT, sub, f'edt_side_{DS}_{BB}_seed{s}.json')
        out['heldout'].append(json.load(open(side))['heldout'][variant] if os.path.exists(side) else np.nan)
    return {k: np.array(v, float) for k, v in out.items()}, seeds, const


def main():
    out = sys.argv[1]
    sub = sys.argv[2] if len(sys.argv) > 2 else 'test'
    data, consts = {}, []
    for v, *_ in HEADS + [('grid',)]:
        data[v], seeds, c = per_seed(sub, v)
        consts.append(c)
    fig, ax = plt.subplots(figsize=(3.45, 2.25))
    x = np.arange(len(FAMILIES))
    off = np.linspace(-0.27, 0.27, len(HEADS))
    grid_acc = np.nanmean(data['grid']['detector'])
    ax.axhline(grid_acc, color=MUTED, lw=1.0, ls=(0, (4, 2)), zorder=1, label='fixed-grid head')
    cst = np.nanmean(consts)
    ax.axhline(cst, color=MUTED, lw=0.8, ls=(0, (1, 2)), zorder=1, label='majority-class floor')
    for (v, lab, col, mk), dx in zip(HEADS, off):
        means = [np.nanmean(data[v][k]) for k, _ in FAMILIES]
        for i, (k, _) in enumerate(FAMILIES):
            vals = data[v][k]
            ax.scatter(np.full(len(vals), x[i] + dx), vals, s=7, color=col, alpha=0.45, linewidths=0, zorder=2)
        ax.scatter(x + dx, means, s=30, color=col, marker=mk, edgecolors='white', linewidths=0.6, zorder=3, label=lab)
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in FAMILIES], fontsize=6.2, color=INK, rotation=32, ha='right', rotation_mode='anchor')
    ax.set_ylabel('diagnosis accuracy', color=INK, fontsize=7)
    lo = np.nanmin([np.nanmin(data[v][k]) for v, *_ in HEADS for k, _ in FAMILIES])
    hi = np.nanmax([np.nanmax(data[v][k]) for v, *_ in HEADS for k, _ in FAMILIES])
    ax.set_ylim(max(0.0, np.floor(min(lo, cst) * 20) / 20 - 0.02), min(1.0, np.ceil(hi * 20) / 20 + 0.02))
    ax.grid(axis='y', color='#e4e3dc', lw=0.5)
    ax.set_axisbelow(True)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    for sp in ('left', 'bottom'):
        ax.spines[sp].set_color('#b8b7ae'); ax.spines[sp].set_linewidth(0.6)
    ax.tick_params(colors=MUTED, width=0.5, length=2)
    h, l = ax.get_legend_handles_labels()
    order = [l.index(hh[1]) for hh in HEADS] + [l.index('fixed-grid head'), l.index('majority-class floor')]
    ax.legend([h[i] for i in order], [l[i] for i in order], loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=3,
              fontsize=6.0, frameon=False, handletextpad=0.3, columnspacing=0.7, handlelength=1.4,
              title=None)
    fig.tight_layout(pad=0.3)
    fig.savefig(out, bbox_inches='tight')
    fig.savefig(out.replace('.pdf', '.png'), dpi=220, bbox_inches='tight')
    print('wrote', out, '| seeds', seeds, '| sub', sub)


if __name__ == '__main__':
    main()
