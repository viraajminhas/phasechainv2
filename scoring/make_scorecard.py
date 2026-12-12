"""Scorecard of every pre-registered hypothesis (Parts 1-5), generated from the scored outputs.

usage: python make_scorecard.py <final_dir> <out_dir>
  <final_dir> holds prereg_outcomes.json (Part 1), p2corr/repair_summary.json (Part 2, corrected metric),
  method_summary.json (Part 3), edt_summary.json + e8_summary.json (Part 4), crossfit_summary.json (Part 5)
writes: tab_scorecard.tex, numbers_scorecard.tex
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import json
import os
import sys


def main():
    src, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    J = lambda *p: json.load(open(os.path.join(src, *p)))
    rows, macros = [], []

    p1 = J('prereg_outcomes.json')
    h1 = [r for r in p1 if r['h'].startswith('H')]
    rows.append(('1', 'what verifiers and substitution reveal', [r['h'] for r in h1], [r['h'] for r in h1 if not r['ok']]))

    rs = J('p2corr', 'repair_summary.json')
    # Part 2 re-scored with the corrected metric: R1-R4 rules as frozen (make_repair_tables.py)
    d = lambda ds, k: rs[ds]['diff'][k]
    present = [ds for ds in ('icbhi', 'sprsound', 'circor') if ds in rs]
    r1 = all(d(ds, 'ZW-detector/deliv')['lo'] > 0 and d(ds, 'ZW-detector/deliv')['d'] >= 0.05 for ds in present)
    r2 = all(d(ds, 'ZW-geom/deliv')['lo'] > 0 for ds in present)
    r3 = all(d(ds, 'ZW-detector/iou')['lo'] > 0 for ds in present)
    r4 = all(abs(d(ds, 'ZW-detector/diag')['d']) <= 0.03 for ds in present if ds in ('icbhi', 'circor'))
    rows.append(('2', 'repairing detector events (re-scored)', ['R1', 'R2', 'R3', 'R4'],
                 [h for h, ok in zip(('R1', 'R2', 'R3', 'R4'), (r1, r2, r3, r4)) if not ok]))

    ms = J('method_summary.json')['hypotheses']
    rows.append(('3', 'guarded repair of detector events', [h['h'] for h in ms], [h['h'] for h in ms if not h['ok']]))

    es = [h for h in J('edt_summary.json')['hypotheses'] if h.get('counted', True)]
    e8 = J('e8_summary.json')
    hyps4 = [h['h'] for h in es] + ['E8']
    miss4 = [h['h'] for h in es if not h['ok']] + ([] if e8['ok'] else ['E8'])
    rows.append(('4', 'heads retrained on imperfect events', hyps4, miss4))

    cf = J('crossfit_summary.json')['sprsound']['hypotheses']
    rows.append(('5', 'the retrained heads repeated on the training pool', [h['h'] for h in cf], [h['h'] for h in cf if not h['ok']]))

    if os.path.exists(os.path.join(src, 'compose_summary.json')):
        cc = J('compose_summary.json')['hypotheses']
        rows.append(('6', 'PhaseChain vs status quo, baselines', [h['h'] for h in cc], [h['h'] for h in cc if not h['ok']]))
    if os.path.exists(os.path.join(src, 'external_summary.json')):
        xx = J('external_summary.json')['hypotheses']
        rows.append(('7', 'later SPRSound releases (2023--25)', [h['h'] for h in xx], [h['h'] for h in xx if not h['ok']]))
    if os.path.exists(os.path.join(src, 'hf_summary.json')):
        hh = J('hf_summary.json')['hypotheses']
        rows.append(('8', r'a fresh dataset (HF\_Lung)', [h['h'] for h in hh], [h['h'] for h in hh if not h['ok']]))
    if os.path.exists(os.path.join(src, 'transfer_summary.json')):
        tt = J('transfer_summary.json')['hypotheses']
        names = {'BHF': 'B-HF', 'BSPRTwentyTwo': 'B-SPR22', 'BSPRTwentyThree': 'B-SPR23'}
        rows.append(('9', 'vs an untuned clip classifier', [names.get(h['h'], h['h']) for h in tt],
                     [names.get(h['h'], h['h']) for h in tt if not h['ok']]))
    if os.path.exists(os.path.join(src, 'part10_scorecard.json')):
        pp = J('part10_scorecard.json')['hypotheses']
        rows.append(('10', 'ceiling analysis vs real upgrades; re-check', [h['h'] for h in pp], [h['h'] for h in pp if not h['ok']]))
    if os.path.exists(os.path.join(src, 'part11_scorecard.json')):
        qq = J('part11_scorecard.json')['hypotheses']        # fixed sequence: an untested hypothesis counts as not passed
        code = lambda h: 'Q' + h[1:]        # paper codes Q1-Q4 = pre-registration M1-M4 (avoids Part 3's M codes)
        rows.append(('11', 'credit vs downstream training', [code(h['h']) for h in qq],
                     [code(h['h']) + ('' if h['tested'] else ' (n.t.)') for h in qq if not h['ok']]))
    if os.path.exists(os.path.join(src, 'part12_scorecard.json')):
        rr = J('part12_scorecard.json')['hypotheses']        # fixed sequence: an untested hypothesis counts as not passed
        rows.append(('12', 'porting across populations', [h['h'] for h in rr],
                     [h['h'] + ('' if h['tested'] else ' (n.t.)') for h in rr if not h['ok']]))
    if os.path.exists(os.path.join(src, 'part13_scorecard.json')):
        mm = J('part13_scorecard.json')['hypotheses']        # paper codes T1-T8 = pre-registration M1-M6, BL, BH in test order
        code = {h['h']: 'T%d' % (i + 1) for i, h in enumerate(mm)}
        rows.append(('13', 'matched rule on a fresh population', [code[h['h']] for h in mm],
                     [code[h['h']] + ('' if h['tested'] else ' (n.t.)') for h in mm if not h['ok']]))
    if os.path.exists(os.path.join(src, 'part14_scorecard.json')):
        vv = J('part14_scorecard.json')['hypotheses']        # paper codes V1-V3 = pre-registration H1-H3 (avoids Part 1's H codes)
        code = {h['h']: 'V' + h['h'][1:] for h in vv}
        rows.append(('14', 'matched training, neural consumers', [code[h['h']] for h in vv],
                     [code[h['h']] + ('' if h['tested'] else ' (n.t.)') for h in vv if not h['ok']]))
    if os.path.exists(os.path.join(src, 'part15_scorecard.json')):
        yy = J('part15_scorecard.json')['hypotheses']        # paper codes Y1-Y6 = pre-registration QL, QH, E1-E4 in test order
        code = {h['h']: 'Y%d' % (i + 1) for i, h in enumerate(yy)}
        rows.append(('15', 'consumer matching in ECG', [code[h['h']] for h in yy],
                     [code[h['h']] + ('' if h['tested'] else ' (n.t.)') for h in yy if not h['ok']]))
    if os.path.exists(os.path.join(src, 'part16_scorecard.json')):
        zz = J('part16_scorecard.json')['hypotheses']        # paper codes Z1-Z2 = pre-registration W3, W2
        code = {h['h']: 'Z%d' % (i + 1) for i, h in enumerate(zz)}
        rows.append(('16', 'pipeline against end-to-end', [code[h['h']] for h in zz],
                     [code[h['h']] + ('' if h['tested'] else ' (n.t.)') for h in zz if not h['ok']]))
    if os.path.exists(os.path.join(src, 'part17_scorecard.json')):
        kk = J('part17_scorecard.json')['hypotheses']        # paper codes: KL, KH, KA (= K1), KS (= S1), KU (= U1)
        code = {'KL': 'KL', 'KH': 'KH', 'K1': 'KA', 'S1': 'KS', 'U1': 'KU'}
        rows.append(('17', 'positive control, weakened detector (ECG)', [code[h['h']] for h in kk],
                     [code[h['h']] + ('' if h['tested'] else ' (n.t.)') for h in kk if not h['ok']]))
    if os.path.exists(os.path.join(src, 'part18_scorecard.json')):
        nn = J('part18_scorecard.json')['hypotheses']        # paper codes N1-N4 = pre-registration M1-M4 (Part 3 already uses M codes)
        code = {h['h']: 'N' + h['h'][1:] for h in nn}
        rows.append(('18', 'matching one link up (ECG)', [code[h['h']] for h in nn],
                     [code[h['h']] + ('' if h['tested'] else ' (n.t.)') for h in nn if not h['ok']]))
    if os.path.exists(os.path.join(src, 'part19_scorecard.json')):
        vv = J('part19_scorecard.json')['hypotheses']        # paper codes L0-L4 = pre-registration V0-V4 (Part 14 already uses V codes)
        code = {h['h']: 'L' + h['h'][1:] for h in vv}
        rows.append(('19', 'the proposition at known reliability', [code[h['h']] for h in vv],
                     [code[h['h']] + ('' if h['tested'] else ' (n.t.)') for h in vv if not h['ok']]))
    if os.path.exists(os.path.join(src, 'part20_scorecard.json')):
        gg = J('part20_scorecard.json')['hypotheses']        # paper codes G: QH as GH, QL as GL, S1 as GS, E1 as G1, E2 as G2, E4 as G4
        code = {'QH': 'GH', 'QL': 'GL', 'S1': 'GS', 'E1': 'G1', 'E2': 'G2', 'E4': 'G4', 'E3': 'G3'}
        rows.append(('20', 'a third ECG population (INCART)', [code[h['h']] for h in gg],
                     [code[h['h']] + ('' if h['tested'] else ' (n.t.)') for h in gg if not h['ok']]))
    if os.path.exists(os.path.join(src, 'part21_scorecard.json')):
        ff = J('part21_scorecard.json')['hypotheses']        # paper codes F1 (F3: full pipeline), F2 (F2: findings pipeline)
        code = {'F3': 'F1', 'F2': 'F2'}
        rows.append(('21', 'fine-tuned end-to-end baseline', [code[h['h']] for h in ff],
                     [code[h['h']] + ('' if h['tested'] else ' (n.t.)') for h in ff if not h['ok']]))
    if os.path.exists(os.path.join(src, 'part22_scorecard.json')):
        jj = J('part22_scorecard.json')['hypotheses']        # paper codes J1-J3 = pre-registration J1-J3
        rows.append(('22', 'regularization and label noise at known reliability', [h['h'] for h in jj],
                     [h['h'] + ('' if h['tested'] else ' (n.t.)') for h in jj if not h['ok']]))
    if os.path.exists(os.path.join(src, 'part23_scorecard.json')):
        nn = J('part23_scorecard.json')['hypotheses']        # pre-registration N1-N3 (order N3, N1, N2) -> paper codes B1-B3 (Part 18 uses N)
        code = {'N1': 'B1', 'N2': 'B2', 'N3': 'B3'}                # paper codes B (Part 18 already uses N codes)
        rows.append(('23', 'the training half in net benefit (ECG)', [code[h['h']] for h in nn],
                     [code[h['h']] + ('' if h['tested'] else ' (n.t.)') for h in nn if not h['ok']]))

    L = [r'\begin{tabular}{@{}lcl@{}}', r'\toprule', r'pre-registered test & passed & misses \\', r'\midrule']
    tot = passed = 0
    for part, name, hs, miss in rows:
        n, p = len(hs), len(hs) - len(miss)
        tot += n; passed += p
        L.append(r'%s & %d/%d & %s \\' % (name, p, n, ', '.join(miss) if miss else '--'))
        macros.append(('ScorePart%s' % 'ABCDEFGHIJKLMNOPQRSTUVW'[int(part) - 1], '%d/%d' % (p, n)))
    L += [r'\midrule', r'total & %d/%d & \\' % (passed, tot), r'\bottomrule', r'\end{tabular}']
    open(os.path.join(out, 'tab_scorecard.tex'), 'w').write('\n'.join(L) + '\n')
    macros += [('ScorePassed', str(passed)), ('ScoreTotal', str(tot))]
    n9 = [r for r in rows if int(r[0]) <= 9]
    macros += [('ScorePassedNine', str(sum(len(h) - len(m) for _, _, h, m in n9))), ('ScoreTotalNine', str(sum(len(h) for _, _, h, _ in n9)))]
    open(os.path.join(out, 'numbers_scorecard.tex'), 'w').write('\n'.join('\\newcommand{\\%s}{%s}' % m for m in macros) + '\n')
    for part, name, hs, miss in rows:
        print('Part %s %-42s %d/%d misses %s' % (part, name, len(hs) - len(miss), len(hs), miss))
    print('total %d/%d' % (passed, tot))


if __name__ == '__main__':
    main()
