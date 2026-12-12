"""Part 19 paper macros (Pq prefix), the supplement table and the scorecard entry from the scored summary.
  python make_part19_tables.py <part19_summary.json> <numbers_out.tex> <table_out.tex> <scorecard_out.json>"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import json
import sys

POPN = {'icbhi': 'Icbhi', 'hflung': 'Hflung', 'sprsound': 'Sprsound', 'mitdb': 'Mitdb', 'svdb': 'Svdb'}
LEVN = ('One', 'Two', 'Three', 'Four', 'Five')
QN = {'ll': 'Ll', 'ls': 'Ls', 'ac': 'Ac'}
RN = {'own': 'Own', 'perf': 'Perf', 'dstar': 'Dstar', 'r_own': 'ROwn', 'r_perf': 'RPerf', 'gm': 'Gm', 'slope_own': 'SlopeOwn', 'slope_perf': 'SlopePerf',
      'icpt_own': 'IcptOwn', 'icpt_perf': 'IcptPerf', 'err_own': 'ErrOwn', 'err_perf': 'ErrPerf', 'err_gm': 'ErrGm', 'viol': 'Viol'}


def f3(x):
    return '%+.3f' % x


def f2(x):
    return '%.2f' % x


def main():
    S = json.load(open(sys.argv[1]))
    L = []
    mac = lambda n, v: L.append('\\newcommand{\\Pq%s}{%s}' % (n, v))
    for k, v in S['tests'].items():
        mac(k, f3(v['T'])); mac(k + 'Lo', f3(v['lo'])); mac(k + 'Hi', f3(v['hi'])); mac(k + 'P', '%.4f' % v['p'] if v['p'] >= 1e-4 else '<0.0001')
        mac(k + 'Status', 'pass' if v['passed'] else ('n.t.' if not v['tested'] else ('fail (guard)' if v['rejected'] else 'fail')))
        mac(k + 'Margin', f2(v['margin']))
        for p, x in v['per_pop'].items():
            mac(k + POPN[p], f3(x))
    for q, R in S['readings'].items():
        for key, v in R.items():
            if isinstance(v, list):
                for k, vv in enumerate(v):
                    n = RN[key] + QN[q] + LEVN[k]
                    mac(n, f2(vv['T']) if key.startswith(('r_', 'gm')) else f3(vv['T'])); mac(n + 'Lo', f2(vv['lo']) if key.startswith(('r_', 'gm')) else f3(vv['lo']))
                    mac(n + 'Hi', f2(vv['hi']) if key.startswith(('r_', 'gm')) else f3(vv['hi']))
                    for p, x in vv['per_pop'].items():
                        mac(n + POPN[p], f2(x) if key.startswith(('r_', 'gm')) else f3(x))
            else:
                n = RN[key] + QN[q]
                mac(n, f3(v['T'])); mac(n + 'Lo', f3(v['lo'])); mac(n + 'Hi', f3(v['hi']))
                for p, x in v['per_pop'].items():
                    mac(n + POPN[p], f3(x))
    for k, lam in enumerate(S['levels']):
        mac('Lam' + LEVN[k], f2(lam))
    for p, c in S['counts'].items():
        mac('Rows' + POPN[p], str(c['n_rows'])); mac('Patients' + POPN[p], str(c['n_patients']))
    for p, e in S['extra'].items():
        for k in range(len(S['levels'])):
            mac('LamHat' + POPN[p] + LEVN[k], '%.3f' % e['lam_hat'][k]); mac('CoefRatio' + POPN[p] + LEVN[k], f2(e['coef_ratio'][k]))
            mac('CoefRatioLs' + POPN[p] + LEVN[k], f2(e['coef_ratio_ls'][k]))
    t = S['tolerances']
    mac('DeltaLs', f2(t['ls'])); mac('DeltaOwn', f2(t['own'])); mac('DeltaPerf', f2(t['perf'])); mac('Gamma', f2(t['gamma']))
    npass = sum(1 for v in S['tests'].values() if v['passed']); mac('Passed', str(npass)); mac('Total', str(len(S['tests'])))
    txt = '\n'.join(L).replace('{-', '{\\textminus{}').replace('{+0.000}', '{0.000}') + '\n'
    open(sys.argv[2], 'w', encoding='utf-8', newline='\n').write(txt)
    # supplement table: pooled ratios by level, the paper consumer in log-loss and the least-squares control
    T = [r'\begin{tabular}{@{}lcccccc@{}}', r'\toprule',
         r' & \multicolumn{3}{c}{logistic consumer, log-loss} & \multicolumn{3}{c}{least squares (exact case)}\\',
         r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}',
         r'$\lambda$ & $C_{\mathrm{own}}/D^{*}$ & $D^{*}/C_{\mathrm{perf}}$ & $\sqrt{C_{\mathrm{own}}C_{\mathrm{perf}}}/D^{*}$ & $C_{\mathrm{own}}/D^{*}$ & $D^{*}/C_{\mathrm{perf}}$ & $\sqrt{C_{\mathrm{own}}C_{\mathrm{perf}}}/D^{*}$\\',
         r'\midrule']
    cell = lambda v: '%.2f [%.2f, %.2f]' % (v['T'], v['lo'], v['hi'])
    for k, lam in enumerate(S['levels']):
        ll, ls = S['readings']['ll'], S['readings']['ls']
        T.append('%.2f & %s & %s & %s & %s & %s & %s\\\\' % (lam, cell(ll['r_own'][k]), cell(ll['r_perf'][k]), cell(ll['gm'][k]), cell(ls['r_own'][k]), cell(ls['r_perf'][k]), cell(ls['gm'][k])))
    T += [r'\bottomrule', r'\end{tabular}']
    open(sys.argv[3], 'w', encoding='utf-8', newline='\n').write('\n'.join(T) + '\n')
    hyps = [dict(h=k, tested=bool(S['tests'][k]['tested']), ok=bool(S['tests'][k]['passed'])) for k in S['order']]
    json.dump(dict(part='19', title='the proposition at known reliability', hypotheses=hyps), open(sys.argv[4], 'w'), indent=1)
    print('wrote', sys.argv[2], len(L), 'macros;', ' '.join('%s %s' % (h['h'], 'pass' if h['ok'] else ('n.t.' if not h['tested'] else 'fail')) for h in hyps))


if __name__ == '__main__':
    main()
