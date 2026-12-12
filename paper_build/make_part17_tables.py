"""Part 17 paper macros (Pk prefix) from the scored summary.
  python make_part17_tables.py <part17_summary.json> <numbers_out.tex> <scorecard_out.json>"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import json
import sys

NAMES = {'KL': 'KL', 'KH': 'KH', 'U1': 'UOne', 'K1': 'KOne', 'S1': 'SOne'}
PK = {'acc_weak': 'AccWeak', 'gain_seg': 'GainSeg', 'gain_lab': 'GainLab', 'credit_seg': 'CreditSeg', 'credit_lab': 'CreditLab',
      'dstar_seg': 'DstarSeg', 'dstar_lab': 'DstarLab', 'cperf_seg': 'CperfSeg', 'U1': 'UOne', 'K1': 'KOne', 'K2': 'KTwo',
      'textbook_minus_findings': 'TbMinusFind', 'matched_train_gain': 'MatchedGain', 'safe_minus_sq': 'SafeMinusSq',
      'safe_minus_matched': 'SafeMinusMatched', 'KL': 'KL', 'KH': 'KH'}
KEEPNAME = {'50': 'Fifty', '30': 'Thirty', '20': 'Twenty', '10': 'Ten'}
DIRN = {'mit2sv': 'MS', 'sv2mit': 'SM'}


def f3(x):
    return '%+.3f' % x


def main():
    S = json.load(open(sys.argv[1]))
    L = []
    mac = lambda n, v: L.append('\\newcommand{\\Pk%s}{%s}' % (n, v))
    for k, v in S['tests'].items():
        n = NAMES[k]
        mac(n, f3(v['T'])); mac(n + 'Lo', f3(v['lo'])); mac(n + 'Hi', f3(v['hi'])); mac(n + 'P', '%.4f' % v['p'] if v['p'] >= 1e-4 else '<0.0001')
        st = 'pass' if v['passed'] else ('n.t.' if not v['tested'] else ('fail (guard)' if v['rejected'] else 'fail'))
        mac(n + 'Status', st)
        for d, x in v['per_dir'].items():
            mac(n + DIRN[d], f3(x))
    for keep, R in S['per_keep'].items():
        for r, v in R.items():
            n = PK[r] + KEEPNAME[keep]
            mac(n, f3(v['T'])); mac(n + 'Lo', f3(v['lo'])); mac(n + 'Hi', f3(v['hi']))
            for d, x in v['per_dir'].items():
                mac(n + DIRN[d], f3(x))
    for keep, D in S['decisions'].items():
        for key, v in D.items():
            d, rule = key.split('|')
            base = ('Matched' if rule == 'matched' else 'Textbook') + KEEPNAME[keep] + DIRN[d]
            mac('Det' + base, '%.0f' % (100 * v['detection'])); mac('RightAnn' + base, '%.0f' % (100 * v['right_annotation']))
            mac('RightCor' + base, '%.0f' % (100 * v['right_correction']))
    for d, c in S['counts'].items():
        mac('Windows' + DIRN[d], str(c['n_windows'])); mac('Patients' + DIRN[d], str(c['n_patients']))
    mac('Keep', str(S['keep']))
    txt = '\n'.join(L).replace('{-', '{\\textminus{}').replace('{+0.000}', '{0.000}') + '\n'
    open(sys.argv[2], 'w', encoding='utf-8', newline='\n').write(txt)
    order = list(S['tests'].keys())
    hyps = [dict(h=k, passed=bool(S['tests'][k]['passed']), tested=bool(S['tests'][k]['tested'])) for k in order]
    json.dump(dict(part=17, hypotheses=hyps), open(sys.argv[3], 'w'), indent=1)
    print('wrote', sys.argv[2], len(L), 'macros;', ' '.join('%s %s' % (h['h'], 'pass' if h['passed'] else ('n.t.' if not h['tested'] else 'fail')) for h in hyps))


if __name__ == '__main__':
    main()
