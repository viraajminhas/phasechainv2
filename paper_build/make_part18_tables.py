"""Part 18 paper macros (Pm prefix) from the scored summary.
  python make_part18_tables.py <part18_summary.json> <numbers_out.tex> <scorecard_out.json>"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import json
import sys

NAMES = {'M1': 'MOne', 'M2': 'MTwo', 'M3': 'MThree', 'M4': 'MFour'}
RD = {'acc_src': 'AccSrc', 'acc_1': 'AccOne', 'acc_m': 'AccM', 'acc_1nr': 'AccNr', 'll_src': 'LlSrc', 'll_1': 'LlOne', 'll_m': 'LlM', 'll_1nr': 'LlNr',
      'dstar': 'Dstar', 'gain_1': 'GainOne', 'gain_m': 'GainM', 'gain_1nr': 'GainNr', 'm_minus_1': 'MMinusOne', 'm_minus_1nr': 'MMinusNr',
      'll_1_minus_m': 'LlOneMinusM', 'nr_minus_1': 'NrMinusOne'}
KEEPNAME = {'20': 'Twenty', '50': 'Fifty'}
DIRN = {'mit2sv': 'MS', 'sv2mit': 'SM'}


def f3(x):
    return '%+.3f' % x


def main():
    S = json.load(open(sys.argv[1]))
    L = []
    mac = lambda n, v: L.append('\\newcommand{\\Pm%s}{%s}' % (n, v))
    for k, v in S['tests'].items():
        n = NAMES[k]
        mac(n, f3(v['T'])); mac(n + 'Lo', f3(v['lo'])); mac(n + 'Hi', f3(v['hi'])); mac(n + 'P', '%.4f' % v['p'] if v['p'] >= 1e-4 else '<0.0001')
        mac(n + 'Status', 'pass' if v['passed'] else ('n.t.' if not v['tested'] else ('fail (guard)' if v['rejected'] else 'fail')))
        for d, x in v['per_dir'].items():
            mac(n + DIRN[d], f3(x))
    for keep, R in S['per_keep'].items():
        for r, v in R.items():
            if r not in RD:
                continue
            n = RD[r] + KEEPNAME[keep]
            mac(n, f3(v['T']) if not r.startswith(('acc', 'll')) else '%.3f' % v['T']); mac(n + 'Lo', f3(v['lo'])); mac(n + 'Hi', f3(v['hi']))
            for d, x in v['per_dir'].items():
                mac(n + DIRN[d], f3(x) if not r.startswith(('acc', 'll')) else '%.3f' % x)
        ds, gm, g1 = R['dstar']['T'], R['gain_m']['T'], R['gain_1']['T']
        mac('ShareM' + KEEPNAME[keep], '%.0f' % (100 * gm / ds) if ds else 'n/a'); mac('ShareOne' + KEEPNAME[keep], '%.0f' % (100 * g1 / ds) if ds else 'n/a')
    for d, c in S['counts'].items():
        mac('Windows' + DIRN[d], str(c['n_windows'])); mac('Patients' + DIRN[d], str(c['n_patients']))
        for keep, ba in c['beat_acc'].items():
            for arm, name in zip(('src', '1', 'm', '1nr'), ('Src', 'One', 'M', 'Nr')):
                mac('BeatAcc' + name + KEEPNAME[keep] + DIRN[d], '%.2f' % ba[('src', '1', 'm', '1nr').index(arm)])
    mac('MarginAcc', '%.2f' % S['margins']['acc']); mac('MarginLl', '%.2f' % S['margins']['ll'])
    txt = '\n'.join(L).replace('{-', '{\\textminus{}').replace('{+0.000}', '{0.000}') + '\n'
    open(sys.argv[2], 'w', encoding='utf-8', newline='\n').write(txt)
    hyps = [dict(h=k, tested=bool(S['tests'][k]['tested']), ok=bool(S['tests'][k]['passed'])) for k in S['tests']]
    json.dump(dict(part='18', title='matching one link up (ECG)', hypotheses=hyps), open(sys.argv[3], 'w'), indent=1)
    print('wrote', sys.argv[2], len(L), 'macros;', ' '.join('%s %s' % (h['h'], 'pass' if h['ok'] else ('n.t.' if not h['tested'] else 'fail')) for h in hyps))


if __name__ == '__main__':
    main()
