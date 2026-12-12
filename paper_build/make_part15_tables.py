"""Part 15 paper macros (prefix Ph).
  python make_part15_tables.py <part15_summary.json> <numbers_part15_raw.tex> <part15_scorecard.json>"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import json
import sys

NAMES = {'QL': 'QLo', 'QH': 'QHi', 'E1': 'EOne', 'E2': 'ETwo', 'E3': 'EThree', 'E4': 'EFour'}
DN = {'mit2sv': 'MS', 'sv2mit': 'SM'}
RN = {'acc_src': 'AccSrc', 'acc_lab': 'AccLab', 'acc_seg': 'AccSeg', 'acc_both': 'AccBoth', 'acc_e2e': 'AccEtoE', 'gain_lab_full': 'GainLab',
      'gain_seg_full': 'GainSeg', 'credit_lab': 'CreditLab', 'credit_seg': 'CreditSeg', 'credit_lab_refit': 'CreditLabRefit',
      'credit_seg_refit': 'CreditSegRefit', 'cperf_lab': 'CperfLab', 'BL': 'BLo', 'BH': 'BHi', 'realized_minus_fixed_lab': 'RealMinusFixed',
      'both_minus_e2e': 'BothMinusEtoE', 'src_minus_e2e': 'SrcMinusEtoE', 'abn_src': 'AbnSrc', 'abn_lab': 'AbnLab', 'abn_e2e': 'AbnEtoE',
      'e3_both': 'EThreeBoth'}


def f3(x):
    return '%+.3f' % x


def main():
    S = json.load(open(sys.argv[1]))
    lines = []
    add = lambda k, v: lines.append('\\newcommand{\\%s}{%s}' % (k, v))
    for k, lab in NAMES.items():
        v = S['tests'][k]
        add('Ph%s' % lab, f3(v['T'])); add('Ph%sLo' % lab, f3(v['lo'])); add('Ph%sHi' % lab, f3(v['hi']))
        add('Ph%sP' % lab, '%.4f' % v['p'] if v['p'] >= 1e-4 else '<0.0001')
        add('Ph%sStatus' % lab, 'pass' if v['passed'] else ('n.t.' if not v['tested'] else ('rejected, guard failed' if v['rejected'] else 'fail')))
        for d, dn in DN.items():
            if d in v['per_dir']:
                add('Ph%s%s' % (lab, dn), f3(v['per_dir'][d]))
    for k, lab in RN.items():
        v = S['readings'][k]
        fmt = f3 if not k.startswith(('acc', 'abn')) else (lambda x: '%.3f' % x)
        add('Ph%s' % lab, fmt(v['T'])); add('Ph%sLo' % lab, fmt(v['lo'])); add('Ph%sHi' % lab, fmt(v['hi']))
        for d, dn in DN.items():
            add('Ph%s%s' % (lab, dn), fmt(v['per_dir'][d]))
    for key, v in S['decisions'].items():
        d, rule = key.split('|')
        add('PhRight%s%s' % ('Matched' if rule == 'matched' else 'Textbook', DN[d]), '%d' % round(100 * v['right']))
        add('PhFind%s%s' % ('Matched' if rule == 'matched' else 'Textbook', DN[d]), '%d' % round(100 * v['findings']))
    for d, dn in DN.items():
        c = S['counts'][d]
        add('PhWindows%s' % dn, str(c['n_windows'])); add('PhPatients%s' % dn, str(c['n_patients']))
        add('PhDetFSrc%s' % dn, '%.2f' % c['det_f1'][0]); add('PhDetFFull%s' % dn, '%.2f' % c['det_f1'][2])
        add('PhBeatAccSrc%s' % dn, '%.2f' % c['beat_acc'][0]); add('PhBeatAccFull%s' % dn, '%.2f' % c['beat_acc'][2])
    gp = S['gap']
    add('PhGapSpearman', '%.2f' % gp['spearman']); add('PhGapP', '%.4f' % gp['p']); add('PhGapFires', str(gp['rule_fires']))
    add('PhGapFiles', str(gp['n_files'])); add('PhGapRuleMinusMatched', f3(gp['rule_minus_matched']))
    open(sys.argv[2], 'w').write('\n'.join(lines) + '\n')
    rows = [dict(h=k, tested=bool(v['tested']), ok=bool(v['passed'])) for k, v in S['tests'].items()]
    json.dump(dict(part='15', title='consumer matching in ECG', hypotheses=rows), open(sys.argv[3], 'w'), indent=1)
    for k, v in S['tests'].items():
        print('Ph%sStatus = %s' % (NAMES[k], 'pass' if v['passed'] else ('n.t.' if not v['tested'] else 'fail')))


if __name__ == '__main__':
    main()
