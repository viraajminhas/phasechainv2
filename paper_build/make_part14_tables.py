"""Part 14 paper macros (prefix Pf).
  python make_part14_tables.py <part14_summary.json> <numbers_part14_raw.tex> <part14_scorecard.json>"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import json
import sys

NAMES = {'H1': 'HOne', 'H2': 'HTwo', 'H3': 'HThree'}
DN = {'hflung': 'HF', 'icbhi_rec': 'IC'}
RN = {'acc_sq_lo': 'AccSqLo', 'acc_sq_hi': 'AccSqHi', 'acc_sq_orc': 'AccSqOrc', 'acc_lrn_lo': 'AccLrnLo', 'acc_lrn_hi': 'AccLrnHi',
      'acc_lrn_orc': 'AccLrnOrc', 'acc_lrn1_hi': 'AccLrnOneHi', 'acc_lrn1_orc': 'AccLrnOneOrc', 'c_own': 'COwn', 'c_perf': 'CPerf',
      'd_star': 'DStar', 'real_matched': 'RealMatched', 'real_sq': 'RealSq', 'lrn_hi_minus_lrn1_hi': 'LrnHiMinusLrnOne',
      'abn_sq_lo': 'AbnSqLo', 'abn_lrn_lo': 'AbnLrnLo'}


def f3(x):
    return '%+.3f' % x


def main():
    S = json.load(open(sys.argv[1]))
    lines = []
    add = lambda k, v: lines.append('\\newcommand{\\%s}{%s}' % (k, v))
    for k, lab in NAMES.items():
        v = S['tests'][k]
        add('Pf%s' % lab, f3(v['T'])); add('Pf%sLo' % lab, f3(v['lo'])); add('Pf%sHi' % lab, f3(v['hi']))
        add('Pf%sP' % lab, '%.4f' % v['p'] if v['p'] >= 1e-4 else '<0.0001')
        add('Pf%sStatus' % lab, 'pass' if v['passed'] else ('n.t.' if not v['tested'] else ('rejected, guard failed' if v['rejected'] else 'fail')))
        for d, dn in DN.items():
            add('Pf%s%s' % (lab, dn), f3(v['per_dir'][d]))
    for k, lab in RN.items():
        v = S['readings'][k]
        fmt = f3 if not k.startswith(('acc', 'abn')) else (lambda x: '%.3f' % x)
        add('Pf%s' % lab, fmt(v['T'])); add('Pf%sLo' % lab, fmt(v['lo'])); add('Pf%sHi' % lab, fmt(v['hi']))
        for d, dn in DN.items():
            add('Pf%s%s' % (lab, dn), fmt(v['per_dir'][d]))
    for d, dn in DN.items():
        c = S['counts'][d]
        add('PfRecords%s' % dn, str(c['n_records'])); add('PfPatients%s' % dn, str(c['n_patients']))
        add('PfSegFLo%s' % dn, '%.2f' % c['seg_f1'][0]); add('PfSegFHi%s' % dn, '%.2f' % c['seg_f1'][1])
    open(sys.argv[2], 'w').write('\n'.join(lines) + '\n')
    rows = [dict(h=k, tested=bool(v['tested']), ok=bool(v['passed'])) for k, v in S['tests'].items()]
    json.dump(dict(part='14', title='matched training of neural consumers', hypotheses=rows), open(sys.argv[3], 'w'), indent=1)
    for k, v in S['tests'].items():
        print('Pf%sStatus = %s' % (NAMES[k], 'pass' if v['passed'] else ('n.t.' if not v['tested'] else 'fail')))


if __name__ == '__main__':
    main()
