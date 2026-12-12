"""Part 12 paper macros (prefix Pc) and scorecard rows from part12_summary.json (no number typed by hand).
  python make_part12_tables.py <part12_summary.json> <out_tex> <scorecard_json>"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import json
import sys

NAMES = {'R1': 'ROne', 'R2': 'RTwo', 'R3': 'RThree', 'R4': 'RFour', 'R5': 'RFive'}
DN = {'hf2spr': 'HS', 'spr2hf': 'SH'}
DX = {'spr2ext': 'SE'}
RN = {'acc_src': 'AccSrc', 'acc_lab': 'AccLab', 'acc_seg': 'AccSeg', 'acc_both': 'AccBoth', 'credit_seg': 'CreditSeg',
      'credit_lab': 'CreditLab', 'credit_lab_refit': 'CreditLabRefit', 'gain_lab16': 'GainLabSixteen', 'gain_seg16': 'GainSegSixteen',
      'seg16_vs_seg1_given_lab1': 'SegSixteenVsOne', 'src_vs_seg1_given_lab1': 'SrcVsSegOne', 'abn_src': 'AbnSrc', 'abn_lab': 'AbnLab',
      'abn_seg': 'AbnSeg', 'abn_both': 'AbnBoth', 'gain_lab_full': 'GainLabFull', 'gain_seg_full': 'GainSegFull', 'interaction': 'Interaction',
      'credit_seg_refit': 'CreditSegRefit', 'cperf_lab': 'CperfLab', 'cperf_seg': 'CperfSeg', 'bracket_lo_lab': 'BracketLoLab',
      'bracket_hi_lab': 'BracketHiLab', 'bracket_lo_seg': 'BracketLoSeg', 'bracket_hi_seg': 'BracketHiSeg', 'refit_minus_realized': 'RefitMinusRealized',
      'r2_both': 'RTwoBoth', 'r3_both': 'RThreeBoth', 'r4_both': 'RFourBoth',
      'auroc_src': 'AurocSrc', 'auroc_lab': 'AurocLab', 'auroc_seg': 'AurocSeg', 'auroc_both': 'AurocBoth',
      'spec95_src': 'SpecSrc', 'spec95_lab': 'SpecLab', 'spec95_seg': 'SpecSeg', 'spec95_both': 'SpecBoth'}


def f3(x):
    return '%+.3f' % x


def main():
    S = json.load(open(sys.argv[1]))
    M = []
    add = lambda k, v: M.append((k, v))
    for k, lab in NAMES.items():
        v = S['tests'][k]
        add('Pc%s' % lab, f3(v['T'])); add('Pc%sLo' % lab, f3(v['lo'])); add('Pc%sHi' % lab, f3(v['hi']))
        add('Pc%sP' % lab, '%.4f' % v['p'] if v['p'] >= 1e-4 else '<0.0001')
        add('Pc%sStatus' % lab, 'pass' if v['passed'] else ('not tested' if not v['tested'] else ('rejected, guard failed' if v['rejected'] else 'fail')))
        for d, dn in DN.items():
            if d in v['per_dir']:
                add('Pc%s%s' % (lab, dn), f3(v['per_dir'][d]))
    for k, lab in RN.items():
        v = S['readings'][k]
        fmt = f3 if not k.startswith(('acc', 'abn', 'auroc', 'spec')) else (lambda x: '%.3f' % x)
        add('Pc%s' % lab, fmt(v['T'])); add('Pc%sLo' % lab, fmt(v['lo'])); add('Pc%sHi' % lab, fmt(v['hi']))
        for d, dn in DN.items():
            add('Pc%s%s' % (lab, dn), fmt(v['per_dir'][d]))
    for k, lab in dict(RN, R1='ROne', R2='RTwo', R3='RThree', R4='RFour', R5='RFive').items():
        if k not in S['readings_ext']:
            continue
        v = S['readings_ext'][k]
        fmt = f3 if not k.startswith(('acc', 'abn', 'auroc', 'spec')) else (lambda x: '%.3f' % x)
        add('Pc%sSE' % lab, fmt(v['T'])); add('Pc%sSELo' % lab, fmt(v['lo'])); add('Pc%sSEHi' % lab, fmt(v['hi']))
    for d, dn in dict(DN, **DX).items():
        add('PcChoiceSeg%s' % dn, '%d' % round(100 * S['choice_seg'][d])); add('PcPilotLab%s' % dn, '%d' % round(100 * S['pilot_lab'][d]))
        add('PcSegFSrc%s' % dn, '%.2f' % S['seg_f1'][d]['src']); add('PcSegFFull%s' % dn, '%.2f' % S['seg_f1'][d]['full'])
        add('PcRecords%s' % dn, str(S['counts'][d]['n_records'])); add('PcPatients%s' % dn, str(S['counts'][d]['n_patients']))
    for k, _ in M:
        assert k.isalpha(), k
    open(sys.argv[2], 'w').write('\n'.join('\\newcommand{\\%s}{%s}' % kv for kv in M) + '\n')
    hyps = [dict(h=k, tested=bool(S['tests'][k]['tested']), ok=bool(S['tests'][k]['passed'])) for k in NAMES]
    json.dump(dict(hypotheses=hyps), open(sys.argv[3], 'w'), indent=1)
    print('\n'.join('%s = %s' % kv for kv in M[:24])); print(hyps)


if __name__ == '__main__':
    main()
