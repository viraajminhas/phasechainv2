"""Part 22 paper inputs from the scored summary: LaTeX macros (prefix Pj), a supplement table and the scorecard record.
  python make_part22_tables.py <part22_summary.json> <numbers_part22.tex> <tab_part22.tex> <part22_scorecard.json>"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import json
import re
import sys

import numpy as np


def num(x, d=3, sign=True):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return '--'
    s = ('%+.' + str(d) + 'f') % x if sign else ('%.' + str(d) + 'f') % x
    return s.replace('-', r'\textminus{}')


def pval(p):
    return '$<$0.001' if p < 0.001 else '%.3f' % p


def macro(name, value):
    assert re.match(r'^[A-Za-z]+$', name), name
    return '\\newcommand{\\Pj%s}{%s}' % (name, value)


WORDS = ['Zero', 'One', 'Two', 'Three', 'Four', 'Five', 'Six']


def main():
    sp, out_num, out_tab, out_sc = sys.argv[1:5]
    S = json.load(open(sp))
    T, R, G = S['tests'], S['readings'], S['grids']
    lv, cs, qs = G['levels'], G['cs'], G['qs']
    M = []
    for code, t in T.items():
        n = code[1:]
        M += [macro(code[0] + WORDS[int(n)], num(t['T'])), macro(code[0] + WORDS[int(n)] + 'Lo', num(t['lo'])), macro(code[0] + WORDS[int(n)] + 'Hi', num(t['hi'])),
              macro(code[0] + WORDS[int(n)] + 'P', pval(t['p'])), macro(code[0] + WORDS[int(n)] + 'Status', 'pass' if t['passed'] else ('fail' if t['tested'] else 'n.t.'))]
    A, Bll, Bls = R['A_ll'], R['B_ll'], R['B_ls']
    for key, nm in (('r_own', 'ROwn'), ('r_perf', 'RPerf'), ('dstar', 'Dstar')):
        Tm = np.array(A[key]['T'])
        for k in range(len(lv)):
            for ci in range(len(cs)):
                M.append(macro('A%s%s%s' % (nm, WORDS[k], WORDS[ci]), num(Tm[k, ci], 2)))
    for key, nm in (('err_own', 'ErrOwn'), ('err_perf', 'ErrPerf'), ('err_gm', 'ErrGm'), ('slope_own', 'SlopeOwn'), ('slope_perf', 'SlopePerf'), ('wslope_own', 'WSlopeOwn'), ('wslope_perf', 'WSlopePerf')):
        for qi in range(len(qs)):
            M.append(macro('B%s%s' % (nm, WORDS[qi]), num(Bll[key]['T'][qi], 3, sign=False)))
            M.append(macro('BLs%s%s' % (nm, WORDS[qi]), num(Bls[key]['T'][qi], 3, sign=False)))
    for key, nm in (('r_own', 'ROwn'), ('r_perf', 'RPerf'), ('gm', 'Gm')):
        Tm = np.array(Bll[key]['T'])
        for k in range(len(lv)):
            for qi in range(len(qs)):
                M.append(macro('B%s%s%s' % (nm, WORDS[k], WORDS[qi]), num(Tm[k, qi], 2)))
    M.append(macro('ViolCPaper', '%.0f' % (100 * A['viol']['T'][2]))); M.append(macro('ViolCMax', '%.0f' % (100 * A['viol']['T'][-1])))
    open(out_num, 'w', encoding='utf-8').write('\n'.join(M) + '\n')
    # supplement table: Arm A ratios by (lambda, C) and Arm B errors by q
    L = [r'\begin{tabular}{@{}l' + 'r' * len(cs) + '@{}}', r'\toprule',
         r'Arm A (log-loss): $\lambda$ & ' + ' & '.join('$C=%g$' % c for c in cs) + r'\\', r'\midrule']
    for key, nm in (('r_own', r'$C_{\mathrm{own}}/D^{*}$'), ('r_perf', r'$D^{*}/C_{\mathrm{perf}}$')):
        Tm = np.array(A[key]['T'])
        for k in range(len(lv)):
            L.append('%s, %.2f & ' % (nm, lv[k]) + ' & '.join(num(x, 2) for x in Tm[k]) + r'\\')
    L.append(r'violation share & ' + ' & '.join('%.2f' % x for x in A['viol']['T']) + r'\\')
    L += [r'\midrule', r'Arm B (C = 1): error by $q$ & ' + ' & '.join('$q=%.1f$' % q for q in qs) + ' & ' * (len(cs) - len(qs)) + r'\\', r'\midrule']
    for key, nm in (('err_own', 'logistic, lower bound'), ('err_perf', 'logistic, upper bound'), ('err_gm', 'logistic, geometric mean (log)')):
        L.append('%s & ' % nm + ' & '.join(num(x, 3, sign=False) for x in Bll[key]['T']) + ' & ' * (len(cs) - len(qs)) + r'\\')
    for key, nm in (('err_own', 'least squares, lower bound'), ('err_perf', 'least squares, upper bound')):
        L.append('%s & ' % nm + ' & '.join(num(x, 3, sign=False) for x in Bls[key]['T']) + ' & ' * (len(cs) - len(qs)) + r'\\')
    L += [r'\bottomrule', r'\end{tabular}']
    open(out_tab, 'w', encoding='utf-8').write('\n'.join(L) + '\n')
    json.dump(dict(part=22, hypotheses=[dict(h=k, ok=bool(t['passed']), tested=bool(t['tested']), T=t['T'], lo=t['lo'], hi=t['hi'], p=t['p']) for k, t in T.items()]),
              open(out_sc, 'w'), indent=1)
    print('wrote', out_num, out_tab, out_sc)
    for k, t in T.items():
        print(k, 'T %+.4f [%+.4f, %+.4f] p %.4f tested %s rejected %s guard %s passed %s' % (t['T'], t['lo'], t['hi'], t['p'], t['tested'], t['rejected'], t['guard'], t['passed']))


if __name__ == '__main__':
    main()
