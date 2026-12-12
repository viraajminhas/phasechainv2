"""Part 23 paper inputs from the scored summary: LaTeX macros (prefix Pn), a supplement table and the scorecard record.
  python make_part23_tables.py <part23_summary.json> <numbers_part23.tex> <tab_part23.tex> <part23_scorecard.json>"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import json
import re
import sys


def num(x, d=3, sign=True):
    s = ('%+.' + str(d) + 'f') % x if sign else ('%.' + str(d) + 'f') % x
    return s.replace('-', r'\textminus{}')


def pval(p):
    return '$<$0.001' if p < 0.001 else '%.3f' % p


def macro(name, value):
    assert re.match(r'^[A-Za-z]+$', name), name
    return '\\newcommand{\\Pn%s}{%s}' % (name, value)


WORDS = ['Zero', 'One', 'Two', 'Three']
TW = {0.25: 'Low', 0.5: 'Mid', 0.75: 'High'}
DW = {'mit2sv': 'MS', 'sv2mit': 'SM', 'mit2inc': 'MI', 'sv2inc': 'SI', 'inc2mit': 'IM', 'inc2sv': 'IS'}
MW = {'matched': 'Matched', 'sq': 'Sq', 'sqr': 'SqR', 'matr': 'MatR', 'safe': 'Safe', 'all': 'All', 'e2e': 'Ete', 'own': 'Own', 'perf': 'Perf'}
MLAB = {'matched': 'matched consumer', 'sq': 'status quo (annotation-trained)', 'sqr': 'status quo, recalibrated', 'matr': 'matched, recalibrated',
        'safe': 'safe choice', 'all': 'treat all', 'e2e': 'end-to-end CNN (fixed decision)', 'own': 'real-output consumer on annotation', 'perf': 'annotation-trained consumer on annotation'}


def main():
    sp, out_num, out_tab, out_sc = sys.argv[1:5]
    S = json.load(open(sp))
    T, R, C = S['tests'], S['readings'], S['counts']
    th = S['thresholds']
    M = []
    for code, t in T.items():
        w = WORDS[int(code[1:])]
        M += [macro('N' + w, num(t['T'])), macro('N' + w + 'Lo', num(t['lo'])), macro('N' + w + 'Hi', num(t['hi'])), macro('N' + w + 'P', pval(t['p'])),
              macro('N' + w + 'Status', 'pass' if t['passed'] else ('fail' if t['tested'] else 'n.t.'))]
        for d, v in t['per_dir'].items():
            M.append(macro('N' + w + DW[d], num(v)))
    for t in th:
        for m in S['methods']:
            r = R['nb_%s_%g' % (m, t)]
            M.append(macro('Nb%s%s' % (MW[m], TW[t]), num(r['T'])))
            for d, v in r['per_dir'].items():
                M.append(macro('Nb%s%s%s' % (MW[m], TW[t], DW[d]), num(v)))
        for key, nm in (('recal_gain', 'RecalGain'), ('matched_minus_sq', 'MatchedMinusSq'), ('matr_minus_sqr', 'MatRMinusSqR'), ('e2e_minus_matched', 'EteMinusMatched'),
                        ('credit_textbook', 'CreditTextbook'), ('credit_matched', 'CreditMatched'), ('credit_annotrained', 'CreditAnno')):
            r = R['%s_%g' % (key, t)]
            M += [macro(nm + TW[t], num(r['T'])), macro(nm + TW[t] + 'Lo', num(r['lo'])), macro(nm + TW[t] + 'Hi', num(r['hi']))]
    for d, c in C.items():
        M += [macro('Prev' + DW[d], num(c['prevalence'], 2, sign=False)), macro('SafeFires' + DW[d], '%.0f' % (100 * c['safe_fires'])), macro('NPat' + DW[d], '%d' % c['n_patients'])]
    open(out_num, 'w', encoding='utf-8').write('\n'.join(M) + '\n')
    dirs = list(C)
    L = [r'\begin{tabular}{@{}l' + 'r' * (len(dirs) + 1) + '@{}}', r'\toprule', 'method & ' + ' & '.join(dirs) + r' & pooled\\']
    for t in th:
        L += [r'\midrule', r'\multicolumn{%d}{@{}l}{\textit{threshold %g (prevalence %s)}}\\' % (len(dirs) + 2, t, ', '.join('%.2f' % C[d]['prevalence'] for d in dirs))]
        for m in S['methods']:
            r = R['nb_%s_%g' % (m, t)]
            L.append('%s & ' % MLAB[m] + ' & '.join(num(r['per_dir'][d]) for d in dirs) + ' & %s' % num(r['T']) + r'\\')
    L += [r'\bottomrule', r'\end{tabular}']
    open(out_tab, 'w', encoding='utf-8').write('\n'.join(L) + '\n')
    json.dump(dict(part=23, hypotheses=[dict(h=k, ok=bool(t['passed']), tested=bool(t['tested']), T=t['T'], lo=t['lo'], hi=t['hi'], p=t['p']) for k, t in T.items()]),
              open(out_sc, 'w'), indent=1)
    print('wrote', out_num, out_tab, out_sc)
    for k, t in T.items():
        print(k, 'T %+.4f [%+.4f, %+.4f] p %.4f tested %s rejected %s guard %s passed %s' % (t['T'], t['lo'], t['hi'], t['p'], t['tested'], t['rejected'], t['guard'], t['passed']))


if __name__ == '__main__':
    main()
