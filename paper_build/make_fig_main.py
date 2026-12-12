"""Central figure: "same error, different cost". Values are read from generated files only (macros and summaries).
(a) per dataset: share of annotated cycles the rule-based detector reaches with no cycle (local error) against the share of
    record labels that change when annotated cycles are substituted (executed consequence); no diagonal: with three datasets the point is the spread. HF_Lung (Part 8, read once) is drawn when hf_summary.json exists.
(b) record-label accuracy on SPRSound and HF_Lung: majority constant, status quo, PhaseChain (composed), status-quo heads
    on annotated cycles.
usage: python make_fig_main.py <paper_dir> [hf_summary.json]   -> fig_main.pdf / .png"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import json
import os
import re
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt   # noqa: E402

C = dict(icbhi='#2a78d6', circor='#1baf7a', sprsound='#eb6834', hf='#7a4fb5', ink='#1f2328', grid='#d0d7de')


def macros(d):
    out = {}
    for f in os.listdir(d):
        if f.startswith('numbers') and f.endswith('.tex'):
            for k, v in re.findall(r'\\newcommand\{\\(\w+)\}\{((?:[^{}]|\{\})*)\}', open(os.path.join(d, f)).read()):
                out[k] = v.replace('\\textminus{}', '-')   # true minus signs in the macros
    return out


def main():
    d = sys.argv[1]
    M = macros(d)
    hf = json.load(open(sys.argv[2])) if len(sys.argv) > 2 and os.path.exists(sys.argv[2]) else None
    tp = os.path.join(os.path.dirname(sys.argv[2]), 'transfer_summary.json') if len(sys.argv) > 2 else ''
    tr = json.load(open(tp)) if tp and os.path.exists(tp) else None          # Part 9: untuned clip classifier (own dataset)
    pts = [('ICBHI', float(M['IcbhiSubstUnreachedPct']), float(M['IcbhiSubstChangedPct']), C['icbhi']),
           ('CirCor', float(M['CircorSubstUnreachedPct']), float(M['CircorSubstChangedPct']), C['circor']),
           ('SPRSound', float(M['SprsoundSubstUnreachedPct']), float(M['SprsoundSubstChangedPct']), C['sprsound'])]
    if hf:
        r = hf['reading']['local_vs_consequence']
        pts.append(('HF_Lung (fresh)', 100 * r['unreached'], 100 * r['changed'], C['hf']))
    plt.rcParams.update({'font.size': 7.5, 'font.family': 'serif', 'axes.edgecolor': C['ink'], 'pdf.fonttype': 42})
    fig, ax = plt.subplots(1, 2, figsize=(3.45, 1.75), gridspec_kw=dict(width_ratios=[1, 1.15]))
    a = ax[0]
    for name, x, y, col in pts:
        a.scatter([x], [y], s=26, color=col, edgecolor='white', lw=0.5, zorder=3, marker='D' if 'HF' in name else 'o')
        dx, ha = (-4, 'right') if name == 'ICBHI' else (4, 'left')   # ICBHI and CirCor sit close: labels on opposite sides
        a.annotate(name, (x, y), xytext=(dx, 3 if y < 60 else -9), textcoords='offset points', fontsize=6.5, color=col, ha=ha)
    a.set_xlim(0, 100); a.set_ylim(0, 100)
    a.set_xlabel('cycles missed by detector (%)'); a.set_ylabel('record labels changed (%)')
    a.set_title('(a) large miss rates, unequal cost', fontsize=7.5)
    b = ax[1]
    groups = [('SPRSound', [float(M['CcSprsoundConstAcc']), float(M['CcSprsoundSqDetDiagAcc']), float(M['CcSprsoundCcDiagAcc']),
                            float(M['CcSprsoundSqOrcDiagAcc'])])]
    if hf:
        m = hf['mean']
        groups.append(('HF_Lung', [m['const_acc'], m['det_acc'], m['cc_acc'], m['orc_acc']]))
    names = ['constant', 'status quo', 'PhaseChain', 'annotated']
    cols = [C['grid'], '#8c959f', C['sprsound'], C['ink']]
    if tr:                                   # insert the untuned clip classifier before PhaseChain
        clip = {'SPRSound': tr['spr2022']['mean']['clip_own_acc'], 'HF_Lung': tr['hf']['mean']['clip_own_acc']}
        groups = [(g, v[:2] + [clip[g]] + v[2:]) for g, v in groups]
        names = names[:2] + ['untuned clip'] + names[2:]
        cols = cols[:2] + ['#c9a227'] + cols[2:]
    nb = len(names)
    w = 0.8 / nb
    for gi, (g, vals) in enumerate(groups):
        for k, v in enumerate(vals):
            b.bar(gi + (k - (nb - 1) / 2) * w, v, w * 0.92, color=cols[k], label=names[k] if gi == 0 else None)
    # PhaseChain minus the constant, from the generated intervals only: SPRSound (C4) and HF_Lung (P3)
    cues = [(0, float(M['CcSprsoundCFourLo']), float(M['CcSprsoundCFourHi']))]
    if hf:
        cues.append((1, hf['diff']['P3']['lo'], hf['diff']['P3']['hi']))
    ipc = names.index('PhaseChain')
    for gi, lo, hi in cues:
        tag = 'n.s.' if lo <= 0 <= hi else 'CI > 0'
        yb = max(groups[gi][1]) + 0.07
        x0, x2 = gi + (0 - (nb - 1) / 2) * w, gi + (ipc - (nb - 1) / 2) * w
        b.plot([x0, x0, x2, x2], [yb - 0.025, yb, yb, yb - 0.025], lw=0.5, color=C['ink'])
        b.text((x0 + x2) / 2, yb + 0.008, tag, ha='center', va='bottom', fontsize=5)
    b.set_xticks(range(len(groups))); b.set_xticklabels([g for g, _ in groups])
    b.set_ylim(0, 1.32); b.set_yticks([0, 0.2, 0.4, 0.6, 0.8]); b.set_ylabel('accuracy')
    b.set_title('(b) record-label accuracy', fontsize=7.5)
    b.legend(fontsize=5.0, frameon=False, loc='upper center', ncol=2, bbox_to_anchor=(0.5, 1.03), columnspacing=0.6, handlelength=1.0)
    for s in ('top', 'right'):
        a.spines[s].set_visible(False); b.spines[s].set_visible(False)
    fig.tight_layout(pad=0.3, w_pad=0.6)
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(d, 'fig_main.' + ext), dpi=300)
    print('fig_main written', [p[0] for p in pts], [g for g, _ in groups])


if __name__ == '__main__':
    main()
