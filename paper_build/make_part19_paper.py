"""Part 19 paper inputs (not frozen). The frozen make_part19_tables.py predates the scorer's dstar_rel reading (added before
the freeze, after the tables script was written) and stops on it; this wrapper feeds it the summary without that reading,
then writes the dstar_rel macros itself (PqDstarRel<Q><Level>: D* at each level relative to lambda = 0.15).
  python make_part19_paper.py <part19_summary.json> <numbers_out.tex> <table_out.tex> <scorecard_out.json>"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import json
import os
import sys
import tempfile

import make_part19_tables as T


def main():
    S = json.load(open(sys.argv[1]))
    S2 = json.loads(json.dumps(S))
    for q in S2['readings']:
        S2['readings'][q].pop('dstar_rel', None)
    fd, tmp = tempfile.mkstemp(suffix='.json'); os.close(fd)
    json.dump(S2, open(tmp, 'w'))
    sys.argv = [sys.argv[0], tmp] + sys.argv[2:]
    T.main()
    os.remove(tmp)
    L = []
    for q, R in S['readings'].items():
        for k, v in enumerate(R['dstar_rel']):
            n = 'DstarRel' + T.QN[q] + T.LEVN[k]
            L.append('\\newcommand{\\Pq%s}{%.2f}' % (n, v['T'])); L.append('\\newcommand{\\Pq%sLo}{%.2f}' % (n, v['lo'])); L.append('\\newcommand{\\Pq%sHi}{%.2f}' % (n, v['hi']))
    open(sys.argv[2], 'a', encoding='utf-8', newline='\n').write('\n'.join(L) + '\n')
    # slopes and intercepts as plain two-decimal numbers (the frozen script writes them signed to three decimals)
    txt = open(sys.argv[2], encoding='utf-8').read()
    import re
    for q, R in S['readings'].items():
        for key, fmt in (('slope_own', '%.2f'), ('slope_perf', '%.2f'), ('icpt_own', '%.2f'), ('icpt_perf', '%.2f'), ('err_own', '%.3f'),
                         ('err_perf', '%.3f'), ('err_gm', '%.3f'), ('viol', '%.2f')):
            n = T.RN[key] + T.QN[q]; v = R[key]
            val = r'\{(?:\\textminus\{\})?[^{}]*\}'          # the frozen script writes negatives as {\textminus{}0.002}
            for suf, x in (('', v['T']), ('Lo', v['lo']), ('Hi', v['hi'])):
                txt = re.sub(r'\\newcommand\{\\Pq%s%s\}' % (n, suf) + val, lambda m, x=x: '\\newcommand{\\Pq%s%s}{%s}' % (n, suf, (fmt % x) if x >= 0 else ('\\textminus{}' + fmt % -x)), txt)
            for p, x in v['per_pop'].items():
                txt = re.sub(r'\\newcommand\{\\Pq%s%s\}' % (n, T.POPN[p]) + val, lambda m, x=x: '\\newcommand{\\Pq%s%s}{%s}' % (n, T.POPN[p], (fmt % x) if x >= 0 else ('\\textminus{}' + fmt % -x)), txt)
    # TeX macro names cannot contain digits (\PqV0 would parse as \PqV followed by 0): spell the test names out
    for d, w in {'0': 'Zero', '1': 'One', '2': 'Two', '3': 'Three', '4': 'Four'}.items():
        txt = txt.replace('\\PqV' + d, '\\PqV' + w)
    open(sys.argv[2], 'w', encoding='utf-8', newline='\n').write(txt)
    print('appended', len(L), 'dstar_rel macros; slopes reformatted; test macros spelled out')


if __name__ == '__main__':
    main()
