"""Part 16 paper macros (prefix Pg).
  python make_part16_tables.py <part16_summary.json> <numbers_part16_raw.tex> <part16_scorecard.json>"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import json
import sys

NAMES = {'W3': 'WThree', 'W2': 'WTwo'}
DN = {'hf2spr': 'HS', 'spr2hf': 'SH', 'hf2icbhi': 'HI', 'spr2icbhi': 'SI'}
RN = {'acc_e2e': 'AccEtoE', 'acc_pipe_src': 'AccPipeSrc', 'acc_pipe_lab': 'AccPipeLab', 'acc_pipe_full': 'AccPipeFull', 'W1': 'WOne'}


def f3(x):
    return '%+.3f' % x


def main():
    S = json.load(open(sys.argv[1]))
    lines = []
    add = lambda k, v: lines.append('\\newcommand{\\%s}{%s}' % (k, v))
    for k, lab in NAMES.items():
        v = S['tests'][k]
        add('Pg%s' % lab, f3(v['T'])); add('Pg%sLo' % lab, f3(v['lo'])); add('Pg%sHi' % lab, f3(v['hi']))
        add('Pg%sP' % lab, '%.4f' % v['p'] if v['p'] >= 1e-4 else '<0.0001')
        add('Pg%sStatus' % lab, 'pass' if v['passed'] else ('n.t.' if not v['tested'] else ('rejected, guard failed' if v['rejected'] else 'fail')))
        for d, dn in DN.items():
            add('Pg%s%s' % (lab, dn), f3(v['per_dir'][d]))
    for k, lab in RN.items():
        v = S['readings'][k]
        fmt = (lambda x: '%.3f' % x) if k.startswith('acc') else f3
        add('Pg%s' % lab, fmt(v['T'])); add('Pg%sLo' % lab, fmt(v['lo'])); add('Pg%sHi' % lab, fmt(v['hi']))
        for d, dn in DN.items():
            add('Pg%s%s' % (lab, dn), fmt(v['per_dir'][d]))
    open(sys.argv[2], 'w').write('\n'.join(lines) + '\n')
    rows = [dict(h=k, tested=bool(v['tested']), ok=bool(v['passed'])) for k, v in S['tests'].items()]
    json.dump(dict(part='16', title='end-to-end baseline', hypotheses=rows), open(sys.argv[3], 'w'), indent=1)
    for k, v in S['tests'].items():
        print('Pg%sStatus = %s' % (NAMES[k], 'pass' if v['passed'] else ('n.t.' if not v['tested'] else 'fail')))


if __name__ == '__main__':
    main()
