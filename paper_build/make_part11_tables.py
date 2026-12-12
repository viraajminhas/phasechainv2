"""Part 11 paper macros (prefix Pm) and scorecard rows from part11_summary.json (no number typed by hand).
  python make_part11_tables.py <part11_summary.json> <out_tex> <scorecard_json>"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import json
import sys

NAMES = {'M1': 'MOne', 'M2': 'MTwo', 'M3': 'MThree', 'M4': 'MFour'}
CNAMES = {'sq_jump_lo': 'SqJumpLo', 'sq_jump_hi': 'SqJumpHi', 'sq_curve': 'SqCurve', 'lrn_jump_lo': 'LrnJumpLo',
          'lrn_curve': 'LrnCurve', 'lrn1_vs_lrn': 'LrnOneVsLrn', 'lrn1_jump_hi': 'LrnOneJumpHi', 'geo_vs_det': 'GeoVsDet',
          'geo_vs_const': 'GeoVsConst'}


def f3(x):
    return '%+.3f' % x if (x is not None and x == x) else 'n/a'


def pfmt(p):
    return '%.4f' % p if p >= 1e-4 else '<0.0001'


def main():
    S = json.load(open(sys.argv[1]))
    M = []
    add = lambda k, v: M.append((k, v))
    for k, lab in NAMES.items():
        v = S['tests'][k]
        add('Pm%s' % lab, f3(v['T'])); add('Pm%sLo' % lab, f3(v['lo'])); add('Pm%sHi' % lab, f3(v['hi']))
        add('Pm%sIntra' % lab, f3(v['intra_point'])); add('Pm%sP' % lab, pfmt(v['p']))
        add('Pm%sStatus' % lab, 'pass' if v['passed'] else ('not tested' if not v['tested'] else
                                                              ('rejected, guard failed' if v['rejected'] else 'fail')))
    for k, lab in CNAMES.items():
        v = S['contrasts'][k]
        add('Pm%s' % lab, f3(v['T'])); add('Pm%sLo' % lab, f3(v['lo'])); add('Pm%sHi' % lab, f3(v['hi']))
    R = S['readings']
    for i, name in enumerate(('A', 'B', 'C', 'D', 'E')):
        add('PmSqSeg%s' % name, '%.3f' % R['sq_curve'][i])
    for k, lab in (('sq_orc', 'SqOrc'), ('sq_det', 'SqDet'), ('lrn_lo', 'LrnLo'), ('lrn_hi', 'LrnHi'), ('lrn_orc', 'LrnOrc'),
                   ('lrn1_hi', 'LrnOneHi'), ('lrn1_orc', 'LrnOneOrc'), ('geo_orc', 'GeoOrc'), ('geo_det', 'GeoDet'), ('const', 'Const')):
        add('Pm%s' % lab, '%.3f' % R[k])
    jump, curve = S['contrasts']['sq_jump_hi']['T'], S['contrasts']['sq_curve']['T']
    add('PmShare', '%d' % round(100 * curve / jump) if jump > 0 else 'n/a')
    add('PmSegFLow', '%.2f' % R['seg_f1'][0]); add('PmSegFHigh', '%.2f' % R['seg_f1'][-1])
    add('PmRecords', str(R['n_records'])); add('PmIntra', str(R['n_intra'])); add('PmPatients', str(R['n_patients']))
    for k, _ in M:
        assert k.isalpha(), k
    open(sys.argv[2], 'w').write('\n'.join('\\newcommand{\\%s}{%s}' % kv for kv in M) + '\n')
    hyps = [dict(h=k, tested=bool(S['tests'][k]['tested']), ok=bool(S['tests'][k]['passed'])) for k in NAMES]
    json.dump(dict(hypotheses=hyps), open(sys.argv[3], 'w'), indent=1)
    print('\n'.join('%s = %s' % kv for kv in M)); print(hyps)


if __name__ == '__main__':
    main()
