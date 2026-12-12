"""PhaseChain bracket figure (post hoc, drawn from the frozen scorers' saved summaries; no new computation).
For each setting, the credit of the step that ceiling analysis is asked about, in record accuracy at the starting state:
C_own (textbook credit, consumer fitted on the step's own output), D* (matched value), C_perf (consumer fitted on annotated
input) and the realized gain of re-annotating that step on all target patients (real retraining).
  Part 11: segmentation step, SPRSound, status-quo heads (C_perf) and heads retrained on segmenter output (C_own-like;
           they saw annotated events in half of their batches); realized = heads retrained per segmenter (lrn1_hi - lrn_lo).
  Part 12, Part 13: findings step at the transferred state, per transfer direction; Part 13 for both consumer families.

  python make_fig_bracket.py <part11_summary.json> <part12_summary.json> <part13_summary.json> <out.pdf> [<part15_summary.json>]"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import json
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt     # noqa: E402

plt.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42, 'font.size': 7, 'font.family': 'DejaVu Sans'})


def main():
    p11, p12, p13 = (json.load(open(a)) for a in sys.argv[1:4])
    p15 = json.load(open(sys.argv[5])) if len(sys.argv) > 5 and sys.argv[5] != '-' else None
    rows = []
    R = p11['readings']
    rows.append(('neural heads, boundaries\n(SPRSound, Part 11)', R['lrn_orc'] - R['lrn_lo'], R['sq_orc'] - R['lrn_lo'],
                 R['sq_orc'] - R['sq_curve'][0], R['lrn1_hi'] - R['lrn_lo']))
    p14 = json.load(open(sys.argv[6])) if len(sys.argv) > 6 and sys.argv[6] != '-' else None
    if p14 is not None:                    # Part 14: neural heads, segmentation step, weak segmenter (same roles as Part 11)
        R = p14['readings']
        for d, nm in (('hflung', 'HF\\_Lung'), ('icbhi_rec', 'adults to ICBHI')):
            pd = lambda k: R[k]['per_dir'][d]
            rows.append(('neural heads, boundaries\n(%s, Part 14)' % nm.replace('\\_', '_'), pd('c_own'), pd('d_star'), pd('c_perf'),
                         pd('real_matched')))
    R = p12['readings']
    for d, nm in (('hf2spr', 'adults to children'), ('spr2hf', 'children to adults')):
        pd = lambda k: R[k]['per_dir'][d]
        rows.append(('LR, findings, %s\n(Part 12)' % nm, pd('credit_lab'), pd('credit_lab_refit'), pd('cperf_lab'), pd('gain_lab_full')))
    R = p13['readings']
    for d, nm in (('hf2icbhi', 'adults to ICBHI'), ('spr2icbhi', 'children to ICBHI')):
        for suf, fam in (('', 'LR'), ('_g', 'trees')):
            pd = lambda k: R[k + suf]['per_dir'][d]
            rows.append(('%s, findings, %s\n(Part 13)' % (fam, nm), pd('credit_lab'), pd('credit_lab_refit'), pd('cperf_lab'), pd('gain_lab_full')))
    if p15 is not None:
        R = p15['readings']
        for d, nm in (('mit2sv', 'MIT-BIH to SVDB'), ('sv2mit', 'SVDB to MIT-BIH')):
            pd = lambda k: R[k]['per_dir'][d]
            rows.append(('ECG, beat labels, %s\n(Part 15)' % nm, pd('credit_lab'), pd('credit_lab_refit'), pd('cperf_lab'), pd('gain_lab_full')))
    n = len(rows)
    fig, ax = plt.subplots(figsize=(3.45, 0.215 * n + 0.55))
    for k, (lab, cown, dstar, cperf, real) in enumerate(rows):
        y = n - 1 - k
        ax.plot([cown, cperf], [y, y], color='#bbbbbb', lw=2.2, solid_capstyle='round', zorder=1)
        ax.plot(cown, y, 'o', mfc='white', mec='#1f6fb2', ms=4.5, zorder=3, label='textbook credit' if k == 0 else None)
        ax.plot(cperf, y, '^', color='#c0392b', ms=4.5, zorder=3, label='annotation-trained credit' if k == 0 else None)
        ax.plot(dstar, y, 'o', color='#1f6fb2', ms=4.5, zorder=4, label='matched credit' if k == 0 else None)
        ax.plot(real, y, 'x', color='black', ms=5, mew=1.2, zorder=5, label='what re-annotation bought' if k == 0 else None)
    ax.axvline(0, color='#888888', lw=0.6, ls=':')
    ax.set_yticks(range(n)); ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=5.6)
    ax.set_xlabel('credit or gain (record accuracy)', fontsize=6.5)
    ax.tick_params(axis='x', labelsize=6)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.legend(loc='lower center', bbox_to_anchor=(0.36, 1.0), ncol=2, fontsize=5.6, frameon=False, handletextpad=0.3,
              columnspacing=0.8)
    fig.tight_layout(pad=0.2)
    fig.savefig(sys.argv[4])
    print('wrote', sys.argv[4])


if __name__ == '__main__':
    main()
