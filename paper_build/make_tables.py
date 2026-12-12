"""Generate LaTeX tables and number macros from test/report_{ds}_audioset.json so that no number
in the paper is typed by hand.

usage: python make_tables.py <out_dir>
writes: tab_ladder.tex, tab_decomp.tex, tab_subst.tex, numbers.tex
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import json
import os
import sys

ROOT = os.environ.get('PV3_ROOT', r'C:\Projects\PhaseChainV3')
DS = [('icbhi', 'ICBHI'), ('sprsound', 'SPRSound'), ('circor', 'CirCor')]
STEPS = [('quality', 'quality'), ('segment', 'segmentation'), ('finding', 'finding (rec.)'),
         ('per-cycle', 'finding (cycle)'), ('diagnosis', 'diagnosis')]
COLS = [('blind', 'floor'), ('conf', 'conf'), ('ens', 'ens'), ('Z', '$Z$'), ('geom', 'geom'), ('ZW', '$ZW$'),
        ('placebo', 'placebo'), ('free', 'free')]          # free = period (step 2) or sites (step 4), training-free checks
DIFFS = [('Z-conf', 'repair $Z-$conf'), ('ZW-Z', 'new evidence $ZW-Z$'), ('placebo-Z', 'placebo$-Z$'),
         ('ZW-placebo', '$ZW-$placebo'), ('conf-blind', 'conf$-$floor')]
ALL_ARMS = ('blind', 'conf', 'mcd', 'ens', 'rarity', 'Z', 'geom', 'ZW', 'placebo', 'period', 'sites')


def f3(x):
    return '--' if x is None else '%.3f' % x


def macro_name(*parts):
    s = ''.join(p.title() for p in parts)
    for a, b in (('-', ''), ('_', ''), ('.', ''), ('0', 'Zero'), ('1', 'One'), ('2', 'Two'), ('3', 'Three'),
                 ('4', 'Four'), ('5', 'Five'), ('6', 'Six'), ('7', 'Seven'), ('8', 'Eight'), ('9', 'Nine')):
        s = s.replace(a, b)
    return s


def actual_cols(st):
    return [('period' if st == 'segment' else 'sites') if c == 'free' else c for c, _ in COLS]


def ladder_row(a, st):
    cells = []
    cols = actual_cols(st)
    best = max((a[f'{st}/{c}']['mean'] for c in cols if a.get(f'{st}/{c}', {}).get('mean') is not None), default=None)
    for c in cols:
        v = a.get(f'{st}/{c}', {}).get('mean')
        s = f3(v)
        if v is not None and best is not None and abs(v - best) < 0.0005:
            s = r'\textbf{' + s + '}'
        cells.append(s)
    return ' & '.join(cells)


def arm_macros(tag, a, macros):
    for st, _ in STEPS:
        for c in ALL_ARMS:
            v = a.get(f'{st}/{c}', {}).get('mean')
            if v is not None:
                macros.append((macro_name(tag, st, c), '%.3f' % v))
                macros.append((macro_name(tag, st, c, 'sd'), '%.3f' % a[f'{st}/{c}']['sd']))


def diff_macros(tag, diffs, macros):
    for key, e in diffs.items():
        st, pair = key.split('/')
        macros.append((macro_name(tag, st, pair), '%+.3f' % e['d']))
        macros.append((macro_name(tag, st, pair, 'lo'), '%+.3f' % e['lo']))
        macros.append((macro_name(tag, st, pair, 'hi'), '%+.3f' % e['hi']))


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    R = {ds: json.load(open(os.path.join(ROOT, 'test', f'report_{ds}_audioset.json'))) for ds, _ in DS}
    unw_path = os.path.join(ROOT, 'test', 'report_sprsound_audioset-unw.json')
    U = json.load(open(unw_path)) if os.path.exists(unw_path) else None
    macros = []

    # ---------------- Table: ladder AUROCs
    L = [r'\begin{tabular}{@{}ll' + 'c' * len(COLS) + '@{}}', r'\toprule',
         'data & step & ' + ' & '.join(c[1] for c in COLS) + r' \\', r'\midrule']
    tab_steps = [s for s in STEPS if s[0] != 'quality']           # the quality step stays in the macros and tab_decomp
    for ds, dname in DS:
        a = R[ds]['auroc']
        for i, (st, sname) in enumerate(tab_steps):
            lead = (r'\multirow{%d}{*}{%s}' % (len(tab_steps), dname)) if i == 0 else ''
            L.append('%s & %s & %s \\\\' % (lead, sname, ladder_row(a, st)))
        arm_macros(ds, a, macros)
        L.append(r'\midrule')
    if U is not None:                                   # ablation block: SPRSound finding head without class weights
        a = U['auroc']
        rows_u = [('finding', 'finding (rec.)'), ('per-cycle', 'finding (cycle)')]
        for i, (st, sname) in enumerate(rows_u):
            lead = r'\multirow{2}{*}{\shortstack[l]{SPRSound,\\no class wts}}' if i == 0 else ''
            L.append('%s & %s & %s \\\\' % (lead, sname, ladder_row(a, st)))
        arm_macros('unw', a, macros)
        diff_macros('unw', U['diff'], macros)
        L.append(r'\midrule')
    L[-1] = r'\bottomrule'
    L.append(r'\end{tabular}')
    open(os.path.join(out, 'tab_ladder.tex'), 'w').write('\n'.join(L) + '\n')

    # ---------------- Table: decomposition with CIs (supplement / poster)
    L = [r'\begin{tabular}{@{}ll' + 'c' * len(DIFFS) + '@{}}', r'\toprule',
         'data & step & ' + ' & '.join(d[1] for d in DIFFS) + r' \\', r'\midrule']
    for ds, dname in DS:
        d = R[ds]['diff']
        for i, (st, sname) in enumerate(STEPS):
            cells = []
            for key, _ in DIFFS:
                e = d.get(f'{st}/{key}')
                if e is None:
                    cells.append('--')
                    continue
                star = (e['lo'] > 0 or e['hi'] < 0)
                s = '%+.3f' % e['d']
                s = (r'\textbf{' + s + '}') if star else s
                cells.append(s + r' \ci{%+.2f}{%+.2f}' % (e['lo'], e['hi']))
            lead = (r'\multirow{%d}{*}{%s}' % (len(STEPS), dname)) if i == 0 else ''
            L.append('%s & %s & %s \\\\' % (lead, sname, ' & '.join(cells)))
        L.append(r'\midrule' if ds != DS[-1][0] else r'\bottomrule')
    L.append(r'\end{tabular}')
    open(os.path.join(out, 'tab_decomp.tex'), 'w').write('\n'.join(L) + '\n')

    # ---------------- Table: executed substitution
    keys = [('acc_oracle', 'diag. acc., oracle cycles'), ('acc_cascade', 'diag. acc., detector cycles'),
            ('changed', 'diagnosis changed'), ('covered', 'annotated cycles reached'),
            ('deliv_oracle', 'findings delivered, oracle'), ('deliv_cascade', 'findings delivered, detector')]
    L = [r'\begin{tabular}{@{}l' + 'c' * len(DS) + '@{}}', r'\toprule',
         ' & ' + ' & '.join(d for _, d in DS) + r' \\', r'\midrule']
    for k, lab in keys:
        cells = []
        for ds, _ in DS:
            e = R[ds]['subst'][k]
            cells.append('%.3f' % e['mean'])
        L.append('%s & %s \\\\' % (lab, ' & '.join(cells)))
    L += [r'\bottomrule', r'\end{tabular}']
    open(os.path.join(out, 'tab_subst.tex'), 'w').write('\n'.join(L) + '\n')

    # ---------------- macros
    for ds, _ in DS:
        diff_macros(ds, R[ds]['diff'], macros)
        sb = R[ds]['subst']
        for k, e in sb.items():
            macros.append((macro_name(ds, 'subst', k), '%.3f' % e['mean']))
            macros.append((macro_name(ds, 'subst', k, 'pct'), '%.1f' % (100 * e['mean'])))
        macros.append((macro_name(ds, 'subst', 'cost'), '%+.3f' % (sb['acc_oracle']['mean'] - sb['acc_cascade']['mean'])))
        macros.append((macro_name(ds, 'subst', 'unreached', 'pct'), '%.0f' % (100 * (1 - sb['covered']['mean']))))
        if 'zero_cycles' in sb:
            macros.append((macro_name(ds, 'zerocycles'), '%.0f' % sb['zero_cycles']['mean']))
            macros.append((macro_name(ds, 'zerocycles', 'pct'), '%.1f' % (100 * sb['zero_cycles_frac']['mean'])))
        macros.append((macro_name(ds, 'ntest'), str(R[ds]['n_test'])))
        macros.append((macro_name(ds, 'npat'), str(R[ds]['n_patients'])))
    seg = [R[ds]['diff']['segment/ZW-geom']['d'] for ds, _ in DS if 'segment/ZW-geom' in R[ds]['diff']] or \
          [R[ds]['diff']['segment/ZW-Z']['d'] for ds, _ in DS]
    macros.append(('SegGainRange', '$%+.2f$ to $%+.2f$' % (min(seg), max(seg))))
    rep = [abs(R[ds]['diff'][f'{st}/Z-conf']['d']) for ds in ('icbhi', 'circor') for st, _ in STEPS
           if f'{st}/Z-conf' in R[ds]['diff']]
    macros.append(('RepairOtherMax', '%.2f' % max(rep)))
    sds = [v['sd'] for ds, _ in DS for v in R[ds]['auroc'].values() if v.get('sd') is not None]
    macros.append(('MaxSeedSd', '%.3f' % max(sds)))
    seen = set()
    lines = []
    for k, v in macros:
        if k in seen:
            continue
        seen.add(k)
        lines.append('\\newcommand{\\%s}{%s}' % (k, v))
    open(os.path.join(out, 'numbers.tex'), 'w').write('\n'.join(lines) + '\n')
    print('wrote tables and %d macros to %s' % (len(lines), out))


if __name__ == '__main__':
    main()
