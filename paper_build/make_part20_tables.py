"""Part 20 paper macros (prefix Pw).
  python make_part20_tables.py <part20_summary.json> <numbers_part20.tex> <part20_scorecard.json>"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import json
import sys

NAMES = {'QH': 'QHi', 'QL': 'QLo', 'S1': 'SOne', 'E1': 'EOne', 'E2': 'ETwo', 'E4': 'EFour'}
DN = {'mit2inc': 'MI', 'sv2inc': 'SI', 'inc2mit': 'IM', 'inc2sv': 'IS'}
RN = {'acc_src': 'AccSrc', 'acc_lab': 'AccLab', 'acc_seg': 'AccSeg', 'acc_both': 'AccBoth', 'acc_e2e': 'AccEtoE', 'gain_lab_full': 'GainLab',
      'gain_seg_full': 'GainSeg', 'credit_lab': 'CreditLab', 'credit_seg': 'CreditSeg', 'credit_lab_refit': 'CreditLabRefit',
      'credit_seg_refit': 'CreditSegRefit', 'cperf_lab': 'CperfLab', 'BL': 'BLo', 'BH': 'BHi', 'realized_minus_fixed_lab': 'RealMinusFixed',
      'both_minus_e2e': 'BothMinusEtoE', 'src_minus_e2e': 'SrcMinusEtoE', 'abn_src': 'AbnSrc', 'abn_lab': 'AbnLab', 'abn_e2e': 'AbnEtoE',
      'safe_minus_sq': 'SafeMinusSq', 'safe_minus_matched': 'SafeMinusMatched', 'safe_fires': 'SafeFires', 'e3_all': 'EThreeAll'}


def f3(x):
    return '%+.3f' % x


def main():
    S = json.load(open(sys.argv[1]))
    lines = []
    add = lambda k, v: lines.append('\\newcommand{\\%s}{%s}' % (k, v))
    for k, lab in NAMES.items():
        v = S['tests'][k]
        add('Pw%s' % lab, f3(v['T'])); add('Pw%sLo' % lab, f3(v['lo'])); add('Pw%sHi' % lab, f3(v['hi']))
        add('Pw%sP' % lab, '%.4f' % v['p'] if v['p'] >= 1e-4 else '<0.0001')
        add('Pw%sStatus' % lab, 'pass' if v['passed'] else ('n.t.' if not v['tested'] else ('fail (guard)' if v['rejected'] else 'fail')))
        for d, dn in DN.items():
            if d in v['per_dir']:
                add('Pw%s%s' % (lab, dn), f3(v['per_dir'][d]))
    for k, lab in RN.items():
        if k not in S['readings']:
            continue
        v = S['readings'][k]
        fmt = f3 if not k.startswith(('acc', 'abn', 'safe_fires')) else (lambda x: '%.3f' % x)
        add('Pw%s' % lab, fmt(v['T'])); add('Pw%sLo' % lab, fmt(v['lo'])); add('Pw%sHi' % lab, fmt(v['hi']))
        for d, dn in DN.items():
            if d in v['per_dir']:
                add('Pw%s%s' % (lab, dn), fmt(v['per_dir'][d]))
    for key, v in S['decisions'].items():
        d, rule = key.split('|')
        add('PwRight%s%s' % ('Matched' if rule == 'matched' else 'Textbook', DN[d]), '%d' % round(100 * v['right']))
        add('PwFind%s%s' % ('Matched' if rule == 'matched' else 'Textbook', DN[d]), '%d' % round(100 * v['findings']))
        add('PwAgree%s' % DN[d], '%d' % round(100 * v['agree']))
    for d, dn in DN.items():
        c = S['counts'][d]
        add('PwWindows%s' % dn, str(c['n_windows'])); add('PwPatients%s' % dn, str(c['n_patients']))
        add('PwDetFSrc%s' % dn, '%.2f' % c['det_f1'][0]); add('PwDetFFull%s' % dn, '%.2f' % c['det_f1'][2])
        add('PwBeatAccSrc%s' % dn, '%.2f' % c['beat_acc'][0]); add('PwBeatAccFull%s' % dn, '%.2f' % c['beat_acc'][2])
    gp = S['gap']
    add('PwGapSpearman', '%.2f' % gp['spearman']); add('PwGapP', '%.4f' % gp['p']); add('PwGapFires', str(gp['rule_fires']))
    add('PwGapFiles', str(gp['n_files'])); add('PwGapRuleMinusMatched', f3(gp['rule_minus_matched']))
    txt = '\n'.join(lines).replace('{-', '{\\textminus{}').replace('{+0.000}', '{0.000}') + '\n'
    open(sys.argv[2], 'w', encoding='utf-8', newline='\n').write(txt)
    rows = [dict(h=k, tested=bool(v['tested']), ok=bool(v['passed'])) for k, v in S['tests'].items()]
    json.dump(dict(part='20', title='a third ECG population (INCART)', hypotheses=rows), open(sys.argv[3], 'w'), indent=1)
    for k, v in S['tests'].items():
        print('Pw%sStatus = %s' % (NAMES[k], 'pass' if v['passed'] else ('n.t.' if not v['tested'] else 'fail')))


if __name__ == '__main__':
    main()
