"""Score the pre-registered hypotheses (PREREGISTRATION.md) mechanically from the test reports and
write the LaTeX outcome table.

usage: python check_prereg.py <out_dir>
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import json
import os
import sys

ROOT = os.environ.get('PV3_ROOT', r'C:\Projects\PhaseChainV3')
DS = ['icbhi', 'sprsound', 'circor']
NAME = {'icbhi': 'ICBHI', 'sprsound': 'SPRSound', 'circor': 'CirCor'}


def main():
    out = sys.argv[1]
    R = {ds: json.load(open(os.path.join(ROOT, 'test', f'report_{ds}_audioset.json'))) for ds in DS}
    unw_path = os.path.join(ROOT, 'test', 'report_sprsound_audioset-unw.json')
    U = json.load(open(unw_path)) if os.path.exists(unw_path) else None

    def d(ds, key):
        return R[ds]['diff'][key]

    def excl_pos(e):
        return e['lo'] > 0

    def excl_neg(e):
        return e['hi'] < 0

    rows = []

    # H1
    ok = all(excl_pos(d(ds, 'segment/ZW-geom')) and d(ds, 'segment/ZW-geom')['d'] >= 0.10 for ds in DS)
    rows.append(('H1', 'segmentation: audio beyond geometry $ZW-$geom$>0$, CI excludes 0, $\\ge+0.10$, every dataset',
                 ', '.join('%+.2f' % d(ds, 'segment/ZW-geom')['d'] for ds in DS), ok))
    # H2
    viol = [(ds, st) for ds in DS for st in ('quality', 'segment', 'finding', 'per-cycle', 'diagnosis')
            if excl_pos(d(ds, f'{st}/placebo-Z'))]
    rows.append(('H2', 'placebo$-Z$ never significantly above 0 (all steps, all datasets)',
                 'no violation' if not viol else 'violated: ' + ', '.join(f'{NAME[a]} {b}' for a, b in viol), not viol))
    # H3
    ok = all(excl_pos(d(ds, 'segment/ZW-placebo')) and not excl_pos(d(ds, 'segment/placebo-geom')) for ds in DS)
    rows.append(('H3', 'segmentation: $ZW-$placebo$>0$ (CI excludes 0) and placebo$-$geom not $>0$, every dataset',
                 ', '.join('%+.2f / %+.2f' % (d(ds, 'segment/ZW-placebo')['d'], d(ds, 'segment/placebo-geom')['d']) for ds in DS), ok))
    # H4
    ok = all(d(ds, 'finding/ZW-Z')['d'] < 0.05 for ds in DS)
    rows.append(('H4', 'finding (rec.): $ZW-Z<+0.05$, every dataset',
                 ', '.join('%+.3f' % d(ds, 'finding/ZW-Z')['d'] for ds in DS), ok))
    # H5
    ok = all(excl_pos(d(ds, 'diagnosis/ZW-Z')) and excl_pos(d(ds, 'diagnosis/ZW-placebo')) for ds in ('sprsound', 'circor'))
    rows.append(('H5', 'diagnosis: sites are new evidence on SPRSound and CirCor ($ZW-Z$ and $ZW-$placebo $>0$, CIs exclude 0)',
                 ', '.join('%+.3f/%+.3f' % (d(ds, 'diagnosis/ZW-Z')['d'], d(ds, 'diagnosis/ZW-placebo')['d']) for ds in ('sprsound', 'circor')), ok))
    # H6
    e = d('circor', 'diagnosis/sites-conf')
    rows.append(('H6', 'CirCor diagnosis: sites$-$conf$>0$, CI excludes 0', '%+.3f [%+.2f, %+.2f]' % (e['d'], e['lo'], e['hi']), excl_pos(e)))
    # H7
    c, s_, i = d('circor', 'finding/conf-blind'), d('sprsound', 'finding/conf-blind'), d('icbhi', 'finding/conf-blind')
    ok = excl_pos(c) and excl_neg(s_) and (i['lo'] <= 0 <= i['hi'])
    rows.append(('H7', 'finding: conf$-$floor $>0$ CirCor, $<0$ SPRSound (CIs exclude 0), CI includes 0 ICBHI',
                 'CirCor %+.2f, SPRSound %+.2f, ICBHI %+.2f [%+.2f, %+.2f]' % (c['d'], s_['d'], i['d'], i['lo'], i['hi']), ok))
    # H8
    cost = {ds: R[ds]['subst']['acc_oracle']['mean'] - R[ds]['subst']['acc_cascade']['mean'] for ds in DS}
    chg = {ds: R[ds]['subst']['changed']['mean'] for ds in DS}
    ok = cost['icbhi'] <= 0.03 and cost['circor'] <= 0.03 and cost['sprsound'] >= 0.07 and \
        chg['icbhi'] < 0.08 and chg['circor'] < 0.08 and chg['sprsound'] > 0.12
    rows.append(('H8', 'substitution: diagnosis cost $\\le0.03$ and changed $<8\\%$ on ICBHI, CirCor; cost $\\ge0.07$ and changed $>12\\%$ on SPRSound',
                 ', '.join('%s %+.3f / %.1f\\%%' % (NAME[ds], cost[ds], 100 * chg[ds]) for ds in DS), ok))
    # H9
    unr = {ds: 1 - R[ds]['subst']['covered']['mean'] for ds in DS}
    loss = {ds: R[ds]['subst']['deliv_loss']['mean'] for ds in DS}
    ok = all(unr[ds] > 0.30 and loss[ds] > 0.20 for ds in DS)
    rows.append(('H9', 'every dataset: $>30\\%$ of annotated cycles unreached and delivered findings fall by $>0.20$',
                 ', '.join('%.0f\\%% / %.2f' % (100 * unr[ds], loss[ds]) for ds in DS), ok))
    # H10 (addendum)
    if U is not None:
        a, b, c = U['diff']['finding/conf-blind'], U['diff']['finding/Z-conf'], U['diff']['per-cycle/conf-blind']
        ok = excl_pos(a) and b['d'] < 0.05 and excl_pos(c)
        rows.append(('H10', 'SPRSound finding head retrained without class weights: conf$-$floor $>0$ (rec. and cycle, CIs exclude 0) and repair $Z-$conf $<+0.05$',
                     'conf$-$floor %+.2f / %+.2f; $Z-$conf %+.3f' % (a['d'], c['d'], b['d']), ok))

    # compact texts for the paper table (full texts stay in prereg_outcomes.json)
    short = {
        'H1': 'seg.: audio beyond geometry $\\ge+0.10$, CI$>0$, all data',
        'H2': 'placebo$-Z$ never significantly $>0$',
        'H3': 'seg.: $ZW>$placebo (CI$>0$), placebo$\\not>$geom, all data',
        'H4': 'finding: $ZW-Z<+0.05$, all data',
        'H5': 'diag.: sites gain on SPRSound and CirCor (CIs$>0$)',
        'H6': 'CirCor diag.: sites$-$conf$>0$, CI$>0$',
        'H7': 'finding conf$-$floor: $>0$ CirCor, $<0$ SPRSound, $\\approx0$ ICBHI',
        'H8': 'substitution cost / changed: small ICBHI, CirCor; large SPRSound',
        'H9': 'unreached cycles $>30\\%$, delivered findings fall $>0.20$, all data',
        'H10': 'unweighted SPRSound head: conf$-$floor$>0$ (CI$>0$), repair gone',
    }
    extra = os.path.join(out, 'prereg_repair_rows.tex')
    L = [r'\begin{tabular}{@{}p{0.04\columnwidth}p{0.55\columnwidth}p{0.33\columnwidth}c@{}}', r'\toprule',
         r'& hypothesis (frozen before test) & observed & \\', r'\midrule']
    for h, text, obs, ok in rows:
        L.append('%s & %s & %s & %s \\\\' % (h, short.get(h, text), obs, r'\checkmark' if ok else r'$\times$'))
    for extra_rows in (extra, os.path.join(out, 'prereg_method_rows.tex'), os.path.join(out, 'prereg_edt_rows.tex')):     # Parts 2, 3 and 4 rows
        if os.path.exists(extra_rows):
            body = [l for l in open(extra_rows).read().split('\n') if l.strip()]
            mode = body[0][len('% mode='):].strip() if body and body[0].startswith('% mode=') else None
            if mode not in (None, 'test', 'placeholder'):          # a dev-mode rows file holds VALIDATION outcomes
                print('WARNING: %s was written in %s mode; its rows are validation results and are NOT added to the '
                      'frozen-hypothesis table. Run the test mode of its table script first.' % (os.path.basename(extra_rows), mode))
                continue
            L.append(r'\midrule')
            L += [l for l in body if not l.startswith('%')]
    L += [r'\bottomrule', r'\end{tabular}']
    os.makedirs(out, exist_ok=True)
    open(os.path.join(out, 'tab_prereg.tex'), 'w').write('\n'.join(L) + '\n')
    for h, text, obs, ok in rows:
        print('%-4s %s | %s | %s' % (h, 'PASS' if ok else 'FAIL', obs, text))
    json.dump([dict(h=h, text=text, observed=obs, ok=bool(ok)) for h, text, obs, ok in rows],
              open(os.path.join(out, 'prereg_outcomes.json'), 'w'), indent=1)
    open(os.path.join(out, 'numbers_prereg.tex'), 'w').write(
        '\\newcommand{\\PreregHypPass}{%d}\n\\newcommand{\\PreregHypTotal}{%d}\n' % (sum(ok for *_, ok in rows), len(rows)))


if __name__ == '__main__':
    main()
