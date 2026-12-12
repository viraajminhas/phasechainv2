"""Supplement table of Part 13's rule decisions (from the scored summary; no new computation), as committed by the
pre-registration's M5 and M4 'not rejected' statements: for each rule, the share of files in which it named findings
and the share in which its choice was the better corner, per direction, state and consumer family.

  python make_part13_decisions_tab.py <part13_summary.json> <out.tex>"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import json
import sys

RULES = (('fixed', 'textbook'), ('matched', 'matched'), ('perf', 'annotation-trained'), ('pilot-matched', 'matched, $\\tfrac1{16}$ pilot'),
         ('retrain-pilot', 'retraining pilot'))


def main():
    dec = json.load(open(sys.argv[1]))['decisions']
    rows = []
    for state, sname in (('transferred', 'transferred'), ('weak', 'weak segmenter')):
        for fam, fname in (('', 'LR'), ('-g', 'trees')):
            for r, rname in RULES:
                cells = []
                for d in ('hf2icbhi', 'spr2icbhi'):
                    v = dec['%s|%s|%s%s' % (d, state, r, fam)]
                    cells.append('%.0f; %.0f' % (100 * v['findings'], 100 * v['right']))
                rows.append('%s & %s & %s & %s & %s\\\\' % (sname, fname, rname, cells[0], cells[1]))
            rows.append('\\addlinespace[2pt]')
    with open(sys.argv[2], 'w', encoding='utf-8', newline='\n') as fh:
        fh.write('\\begin{tabular}{@{}lllcc@{}}\n\\toprule\nstate & consumer & rule & adults to ICBHI & children to ICBHI\\\\\n\\midrule\n')
        fh.write('\n'.join(rows[:-1]) + '\n\\bottomrule\n\\end{tabular}\n')
    print('wrote', sys.argv[2], len(rows), 'rows')


if __name__ == '__main__':
    main()
