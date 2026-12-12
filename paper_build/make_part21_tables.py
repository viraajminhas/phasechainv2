"""Part 21 paper macros (prefix Pu).
  python make_part21_tables.py <part21_summary.json> <numbers_part21.tex> <part21_scorecard.json>"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import json
import sys

NAMES = {'F3': 'FThree', 'F2': 'FTwo'}
DN = {'hf2spr': 'HS', 'spr2hf': 'SH', 'hf2icbhi': 'HI', 'spr2icbhi': 'SI'}
RN = {'acc_ft': 'AccFt', 'acc_frozen': 'AccFrozen', 'acc_pipe_src': 'AccPipeSrc', 'acc_pipe_lab': 'AccPipeLab', 'acc_pipe_full': 'AccPipeFull',
      'F1': 'FOne', 'ft_minus_frozen': 'FtMinusFrozen', 'full_minus_frozen': 'FullMinusFrozen', 'lab_minus_frozen': 'LabMinusFrozen',
      'f2_untested': 'FTwoUntested', 'f3_untested': 'FThreeUntested'}


def f3(x):
    return '%+.3f' % x


def main():
    S = json.load(open(sys.argv[1]))
    lines = []
    add = lambda k, v: lines.append('\\newcommand{\\%s}{%s}' % (k, v))
    for k, lab in NAMES.items():
        v = S['tests'][k]
        add('Pu%s' % lab, f3(v['T'])); add('Pu%sLo' % lab, f3(v['lo'])); add('Pu%sHi' % lab, f3(v['hi']))
        add('Pu%sP' % lab, '%.4f' % v['p'] if v['p'] >= 1e-4 else '<0.0001')
        add('Pu%sStatus' % lab, 'pass' if v['passed'] else ('n.t.' if not v['tested'] else ('fail (guard)' if v['rejected'] else 'fail')))
        for d, dn in DN.items():
            add('Pu%s%s' % (lab, dn), f3(v['per_dir'][d]))
    for k, lab in RN.items():
        if k not in S['readings']:
            continue
        v = S['readings'][k]
        fmt = (lambda x: '%.3f' % x) if k.startswith('acc') else f3
        add('Pu%s' % lab, fmt(v['T'])); add('Pu%sLo' % lab, fmt(v['lo'])); add('Pu%sHi' % lab, fmt(v['hi']))
        for d, dn in DN.items():
            add('Pu%s%s' % (lab, dn), fmt(v['per_dir'][d]))
    for t, e in S['epochs'].items():
        add('PuEpochs%s' % {'sprsound': 'Spr', 'hflung': 'Hf', 'icbhi_rec': 'Icbhi'}[t], '%.1f' % e['mean'])
    txt = '\n'.join(lines).replace('{-', '{\\textminus{}').replace('{+0.000}', '{0.000}') + '\n'
    open(sys.argv[2], 'w', encoding='utf-8', newline='\n').write(txt)
    rows = [dict(h=k, tested=bool(v['tested']), ok=bool(v['passed'])) for k, v in S['tests'].items()]
    json.dump(dict(part='21', title='fine-tuned end-to-end baseline', hypotheses=rows), open(sys.argv[3], 'w'), indent=1)
    for k, v in S['tests'].items():
        print('Pu%sStatus = %s' % (NAMES[k], 'pass' if v['passed'] else ('n.t.' if not v['tested'] else 'fail')))


if __name__ == '__main__':
    main()
