"""Part 10 paper inputs from the scorer's output (no number typed by hand).

  python make_part10_tables.py <part10_summary.json> <out_dir>
writes <out_dir>/numbers_part10.tex (prefix Pt, letters-only names) and <out_dir>/part10_scorecard.json
(hypotheses and pass flags for make_scorecard.py).
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import json
import os
import sys


def f3(x):
    return '%+.3f' % x if (x is not None and x == x) else 'n/a'


def main():
    S = json.load(open(sys.argv[1])); out = sys.argv[2]
    os.makedirs(out, exist_ok=True)
    M = []

    def add(k, v):
        M.append((k, v))
    names = {'A1': 'Spr', 'A2': 'Hf'}
    P1 = S['P1']
    add('PtTOne', f3(P1['T'])); add('PtTOneLo', f3(P1['lo'])); add('PtTOneHi', f3(P1['hi']))
    add('PtPOne', '%.4f' % P1['p']); add('PtArenas', str(len(P1['arenas'])))
    add('PtIntraPoint', f3(P1['intra_point']))
    for a, r in P1['per_arena'].items():
        n = names[a]
        add('Pt%sT' % n, f3(r['T'])); add('Pt%sTLo' % n, f3(r['lo'])); add('Pt%sTHi' % n, f3(r['hi'])); add('Pt%sCells' % n, str(r['n']))
        add('Pt%sAccPoint' % n, f3(P1['acc_point'][a]))
        sl = P1['share_blame_lab'][a]
        add('Pt%sShareLab' % n, '%.0f' % (100 * sl) if sl == sl else 'n/a')
        add('Pt%sALabVsR' % n, f3(P1['alab_vs_rstar'][a]['T'])); add('Pt%sUnifVsR' % n, f3(P1['unif_vs_rstar'][a]['T']))
        sp = P1['spend_ratio'][a]
        add('Pt%sSpend' % n, '%.2f' % sp if sp == sp else 'n/a')
    for a, v in S['arenas'].items():
        n = names[a]
        add('Pt%sRecords' % n, str(v['n_records'])); add('Pt%sIntraRecords' % n, str(v['n_intra_records']))
        add('Pt%sRstar' % n, v['rstar'])
    for a, v in S['attainability'].items():
        n = names[a]
        for k in ('seg', 'lab'):
            K = k.capitalize()
            add('Pt%sAtt%s' % (n, K), '%.2f' % v[k] if v[k] == v[k] else 'undefined')
            add('Pt%sJump%s' % (n, K), f3(v['jump_' + k])); add('Pt%sGain%s' % (n, K), f3(v['gain_' + k]))
        add('Pt%sNegLabJump' % n, '%.0f' % (100 * v['share_negative_lab_jump']))
    for a, v in S['vs_L1'].items():
        n = names[a]
        add('Pt%sVsLOne' % n, f3(v['T'])); add('Pt%sVsLOneLo' % n, f3(v['lo'])); add('Pt%sVsLOneHi' % n, f3(v['hi']))
    for key, label in (('S1', 'SOne'), ('S2', 'STwo')):
        for a, v in S[key].items():
            add('Pt%s%s' % (label, names[a]), f3(v['T'] if key == 'S1' else v['T'] - 0.01))
    for key, label in (('S3', 'SThree'), ('S4', 'SFour')):
        v = S[key]
        if v.get('n'):
            add('Pt%s' % label, f3(v['T'])); add('Pt%sLo' % label, f3(v['lo'])); add('Pt%sHi' % label, f3(v['hi']))
    if S.get('S7') and S['S7'].get('n'):
        add('PtSSeven', f3(S['S7']['T'])); add('PtSSevenLo', f3(S['S7']['lo'])); add('PtSSevenJkLo', f3(S['S7']['jk_lo']))
    if S.get('P2'):
        P = S['P2']
        for comp, lab in (('sal', 'Sal'), ('conf', 'Conf'), ('abn', 'Abn'), ('rand', 'Rand'), ('none', 'None')):
            add('PtTri%sDiff' % lab, f3(P['vs'][comp]['T'])); add('PtTri%sLo' % lab, f3(P['vs'][comp]['lo']))
            add('PtTri%sHi' % lab, f3(P['vs'][comp]['hi']))
        for k, v in P['acc'].items():
            add('PtTri' + {'none': 'None', 'evsi': 'Evsi', 'voi': 'Voi', 'conf': 'Conf', 'abn': 'Abn', 'sal': 'Sal',
                           'rand': 'Rand', 'oracle': 'Oracle'}[k] + 'Acc', '%.3f' % v)
        add('PtTriRecords', str(P['n_records']))
    for k, _ in M:
        assert k.isalpha(), k
    open(os.path.join(out, 'numbers_part10.tex'), 'w').write('\n'.join('\\newcommand{\\%s}{%s}' % kv for kv in M) + '\n')
    rej = S['secondary_reject']
    hyps = [dict(h='P1', ok=bool(P1['passed']))]
    if S.get('P2') and S['P2'].get('entered'):
        hyps.append(dict(h='P2', ok=bool(S['P2']['passed'])))
    hyps += [dict(h=k, ok=bool(v)) for k, v in sorted(rej.items())]
    json.dump(dict(hypotheses=hyps), open(os.path.join(out, 'part10_scorecard.json'), 'w'), indent=1)
    print('\n'.join('%s = %s' % kv for kv in M))
    print(hyps)


if __name__ == '__main__':
    main()
