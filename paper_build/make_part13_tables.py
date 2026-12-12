"""Part 13 paper macros (prefix Pd... is taken by Part 11 derived values; Part 13 uses Pe...).
  python make_part13_tables.py <part13_summary.json> <numbers_part13_raw.tex> <part13_scorecard.json>"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import json
import sys

NAMES = {'M1': 'MOne', 'M2': 'MTwo', 'M3': 'MThree', 'M4': 'MFour', 'M5': 'MFive', 'M6': 'MSix', 'BL': 'BLo', 'BH': 'BHi',
         'G2': 'GTwo', 'GL': 'GLo', 'GH': 'GHi', 'QL': 'QLo', 'QH': 'QHi', 'GQL': 'GQLo', 'GQH': 'GQHi'}
QN = {'q_credit_lab': 'QCreditLab', 'q_dstar_lab': 'QDstarLab', 'q_cperf_lab': 'QCperfLab', 'q_credit_seg': 'QCreditSeg',
      'q_dstar_seg': 'QDstarSeg', 'q_cperf_seg': 'QCperfSeg', 'q_bl_seg': 'QBLoSeg', 'q_bh_seg': 'QBHiSeg',
      'q_dstar_lab_pilot': 'QDstarLabPilot', 'q_dstar_seg_pilot': 'QDstarSegPilot'}
DN = {'hf2icbhi': 'HI', 'spr2icbhi': 'SI'}
RN = {'acc_src': 'AccSrc', 'acc_weak': 'AccWeak', 'acc_lab': 'AccLab', 'acc_seg': 'AccSeg', 'acc_both': 'AccBoth', 'acc_weak_lab': 'AccWeakLab',
      'gain_lab_full': 'GainLabFull', 'gain_seg_full': 'GainSegFull', 'gain_lab_full_weak': 'GainLabFullWeak', 'gain_seg_full_weak': 'GainSegFullWeak',
      'credit_seg': 'CreditSeg', 'credit_lab': 'CreditLab', 'credit_seg_refit': 'CreditSegRefit', 'credit_lab_refit': 'CreditLabRefit',
      'credit_seg_pilot': 'CreditSegPilot', 'credit_lab_pilot': 'CreditLabPilot', 'credit_seg_weak': 'CreditSegWeak',
      'credit_lab_weak': 'CreditLabWeak', 'credit_seg_refit_weak': 'CreditSegRefitWeak', 'credit_lab_refit_weak': 'CreditLabRefitWeak',
      'cperf_lab': 'CperfLab', 'cperf_seg': 'CperfSeg', 'bracket_lo_seg': 'BracketLoSeg', 'bracket_hi_seg': 'BracketHiSeg',
      'refit_minus_realized': 'RefitMinusRealized', 'interaction': 'Interaction', 'src_vs_seg1_given_lab1': 'SrcVsSegOne',
      'abn_src': 'AbnSrc', 'abn_lab': 'AbnLab', 'abn_seg': 'AbnSeg', 'abn_both': 'AbnBoth'}
RULE = {'fixed': 'Fixed', 'matched': 'Matched', 'pilot-matched': 'PilotMatched', 'perf': 'Perf', 'retrain-pilot': 'RetrainPilot'}
RULE.update({k + '-g': v + 'G' for k, v in list(RULE.items())})
RN.update({k + '_g': v + 'G' for k, v in list(RN.items()) if not k.startswith('abn') and k + '_g' in (
    'acc_src_g', 'acc_lab_g', 'acc_seg_g', 'gain_lab_full_g', 'gain_seg_full_g', 'credit_seg_g', 'credit_lab_g', 'credit_seg_refit_g',
    'credit_lab_refit_g', 'credit_seg_pilot_g', 'credit_lab_pilot_g', 'cperf_lab_g', 'cperf_seg_g', 'refit_minus_realized_g',
    'credit_seg_refit_weak_g', 'credit_lab_refit_weak_g', 'gain_seg_full_weak_g', 'gain_lab_full_weak_g')})


def f3(x):
    return '%+.3f' % x


def main():
    S = json.load(open(sys.argv[1]))
    lines = []
    add = lambda k, v: lines.append('\\newcommand{\\%s}{%s}' % (k, v))
    for k, lab in NAMES.items():
        if k not in S['tests']:                      # a reading (not in the test sequence): same macros, status 'reading'
            v = S['readings'][k]
            add('Pe%s' % lab, f3(v['T'])); add('Pe%sLo' % lab, f3(v['lo'])); add('Pe%sHi' % lab, f3(v['hi']))
            for d, dn in DN.items():
                add('Pe%s%s' % (lab, dn), f3(v['per_dir'][d]))
            continue
        v = S['tests'][k]
        add('Pe%s' % lab, f3(v['T'])); add('Pe%sLo' % lab, f3(v['lo'])); add('Pe%sHi' % lab, f3(v['hi']))
        add('Pe%sP' % lab, '%.4f' % v['p'] if v['p'] >= 1e-4 else '<0.0001')
        add('Pe%sStatus' % lab, 'pass' if v['passed'] else ('n.t.' if not v['tested'] else ('rejected, guard failed' if v['rejected'] else 'fail')))
        for d, dn in DN.items():
            add('Pe%s%s' % (lab, dn), f3(v['per_dir'][d]))
    for k, lab in RN.items():
        v = S['readings'][k]
        fmt = f3 if not k.startswith(('acc', 'abn')) else (lambda x: '%.3f' % x)
        add('Pe%s' % lab, fmt(v['T'])); add('Pe%sLo' % lab, fmt(v['lo'])); add('Pe%sHi' % lab, fmt(v['hi']))
        for d, dn in DN.items():
            add('Pe%s%s' % (lab, dn), fmt(v['per_dir'][d]))
    for k, lab in list(QN.items()) + [(k + '_g', v + 'G') for k, v in QN.items()]:
        v = S['readings'][k]
        add('Pe%s' % lab, f3(v['T'])); add('Pe%sLo' % lab, f3(v['lo'])); add('Pe%sHi' % lab, f3(v['hi']))
        for d, dn in DN.items():
            add('Pe%s%s' % (lab, dn), f3(v['per_dir'][d]))
    for key, v in S['decisions'].items():
        d, state, rule = key.split('|')
        tag = '%s%s%s' % (RULE[rule], 'Tr' if state == 'transferred' else 'Weak', DN[d])
        add('PeFind%s' % tag, '%d' % round(100 * v['findings'])); add('PeRight%s' % tag, '%d' % round(100 * v['right']))
    for d, dn in DN.items():
        c = S['counts'][d]
        add('PeRecords%s' % dn, str(c['n_records'])); add('PePatients%s' % dn, str(c['n_patients']))
        add('PePilotSeg%s' % dn, str(c['n_pilot'][0])); add('PePilotLab%s' % dn, str(c['n_pilot'][1]))
        add('PeConstPilot%s' % dn, str(c['n_const_pilot_refits']))
        for k in ('src', 'weak', 'full'):
            add('PeSegF%s%s' % (k.capitalize(), dn), '%.2f' % S['seg_f1'][d][k])
    open(sys.argv[2], 'w').write('\n'.join(lines) + '\n')
    rows = [dict(h=k, tested=bool(v['tested']), ok=bool(v['passed'])) for k, v in S['tests'].items()]
    json.dump(dict(part='13', title='matched ceiling analysis, fresh population', hypotheses=rows), open(sys.argv[3], 'w'), indent=1)
    for k, v in S['tests'].items():
        print('Pe%sStatus = %s' % (NAMES[k], 'pass' if v['passed'] else ('n.t.' if not v['tested'] else 'fail')))


if __name__ == '__main__':
    main()
