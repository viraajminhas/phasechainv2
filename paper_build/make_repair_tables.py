"""Tables, macros and the R1-R4 outcome rows for verify-then-repair, from repair_{ds}_{backbone}_seed*.npz.

usage: python make_repair_tables.py <out_dir> [dev|test]
writes: tab_repair.tex, numbers_repair.tex, prereg_repair_rows.tex, repair_summary.json
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pv3.metrics import patient_groups, cluster_boot, ci   # noqa: E402

ROOT = os.environ.get('PV3_ROOT', r'C:\Projects\PhaseChainV3')
DS = [('icbhi', 'ICBHI'), ('sprsound', 'SPRSound'), ('circor', 'CirCor')]
ARMS = [('detector', 'detector'), ('random', 'random'), ('geom', 'geometry search'), ('ZW', '$ZW$ search'), ('oracle', 'oracle')]
METS_ALL = [('iou', 'agreement'), ('deliv', 'delivered'), ('df1', 'findings F1'), ('diag', 'diag. acc.')]


def macro_name(*parts):
    s = ''.join(p.title() for p in parts)
    for a, b in (('-', ''), ('_', ''), ('.', ''), ('0', 'Zero'), ('1', 'One'), ('2', 'Two'), ('3', 'Three'),
                 ('4', 'Four'), ('5', 'Five'), ('6', 'Six'), ('7', 'Seven'), ('8', 'Eight'), ('9', 'Nine')):
        s = s.replace(a, b)                # LaTeX control sequences cannot contain digits
    return s


def load(ds, backbone, sub):
    files = sorted(glob.glob(os.path.join(ROOT, sub, f'repair_{ds}_{backbone}_seed*.npz')))
    files = sorted(files, key=lambda f: int(f.rsplit('seed', 1)[1][:-4]))     # seed order 42, 123, 456, 789, 1234
    return [np.load(f) for f in files]


def mask_for(z, met):
    n = len(z['idx'])
    return z['has_find'] if met in ('deliv', 'df1') else (z['has_diag'] if met == 'diag' else np.ones(n, bool))


def main():
    out = sys.argv[1]
    sub = sys.argv[2] if len(sys.argv) > 2 else 'test'
    os.makedirs(out, exist_ok=True)
    macros, rows, summary = [], [], {}
    L = [r'\begin{tabular}{@{}ll' + 'c' * len(ARMS) + '@{}}', r'\toprule',
         'data & metric & ' + ' & '.join(a[1] for a in ARMS) + r' \\', r'\midrule']
    diffs_all = {}
    for ds, dname in DS:
        Z = load(ds, 'audioset', sub)
        if not Z:
            print('no repair files for', ds, 'in', sub)
            continue
        groups = patient_groups(Z[0]['patient'])
        n = len(Z[0]['idx'])
        summary[ds] = {'n': int(n), 'n_patients': len(groups), 'seeds': len(Z), 'mean': {}, 'diff': {}}
        METS = [mm for mm in METS_ALL if f'detector_{mm[0]}' in Z[0]]      # df1 exists only in the corrected re-run
        for i, (met, mname) in enumerate(METS):
            cells = []
            for arm, _ in ARMS:
                m = mask_for(Z[0], met)
                v = float(np.mean([z[f'{arm}_{met}'][m].astype(float).mean() for z in Z]))
                summary[ds]['mean'][f'{arm}/{met}'] = v
                macros.append((macro_name(ds, 'repair', arm, met), '%.3f' % v))
                cells.append('%.3f' % v)
            lead = (r'\multirow{%d}{*}{%s}' % (len(METS), dname)) if i == 0 else ''
            L.append('%s & %s & %s \\\\' % (lead, mname, ' & '.join(cells)))
        for a, b in (('ZW', 'detector'), ('ZW', 'geom'), ('ZW', 'random'), ('geom', 'detector'), ('oracle', 'detector')):
            for met, _ in METS:
                m = mask_for(Z[0], met)

                def fn(ix, a=a, b=b, met=met, m=m):
                    return float(np.mean([(z[f'{a}_{met}'][ix][m[ix]].astype(float) - z[f'{b}_{met}'][ix][m[ix]].astype(float)).mean() for z in Z]))
                d = fn(np.arange(n))
                lo, hi = ci(cluster_boot(groups, fn, n_boot=2000, seed=1))
                summary[ds]['diff'][f'{a}-{b}/{met}'] = dict(d=d, lo=lo, hi=hi)
                diffs_all[(ds, a, b, met)] = (d, lo, hi)
                macros.append((macro_name(ds, 'repair', a, b, met), '%+.3f' % d))
                macros.append((macro_name(ds, 'repair', a, b, met, 'lo'), '%+.3f' % lo))
                macros.append((macro_name(ds, 'repair', a, b, met, 'hi'), '%+.3f' % hi))
                per_seed = [float((z[f'{a}_{met}'][m].astype(float) - z[f'{b}_{met}'][m].astype(float)).mean()) for z in Z]
                summary[ds]['diff'][f'{a}-{b}/{met}']['per_seed'] = per_seed
                macros.append((macro_name(ds, 'repair', a, b, met, 'seedmin'), '%+.2f' % min(per_seed)))
                macros.append((macro_name(ds, 'repair', a, b, met, 'seedmax'), '%+.2f' % max(per_seed)))
                macros.append((macro_name(ds, 'repair', a, b, met, 'seeds'), ', '.join('%+.3f' % v for v in per_seed)))
        gap = summary[ds]['mean']['oracle/deliv'] - summary[ds]['mean']['detector/deliv']
        closed = (summary[ds]['mean']['ZW/deliv'] - summary[ds]['mean']['detector/deliv']) / gap if gap > 0 else float('nan')
        summary[ds]['gap_closed'] = closed
        macros.append((macro_name(ds, 'repair', 'gap', 'pct'), '%.0f' % (100 * closed)))
        macros.append((macro_name(ds, 'repair', 'n'), str(n)))
        L.append(r'\midrule')
    L[-1] = r'\bottomrule'
    L.append(r'\end{tabular}')
    open(os.path.join(out, 'tab_repair.tex'), 'w').write('\n'.join(L) + '\n')
    macros.append(('RepairNCand', str(int(Z[0]['n_cand']))))

    # ---- pre-registered repair hypotheses R1-R4 (thresholds from PREREGISTRATION.md Part 2)
    def ok_pos(key):
        d, lo, hi = diffs_all[key]
        return lo > 0
    present = [ds for ds, _ in DS if ds in summary]
    r1 = all(ok_pos((ds, 'ZW', 'detector', 'deliv')) and diffs_all[(ds, 'ZW', 'detector', 'deliv')][0] >= 0.05 for ds in present)
    r2 = all(ok_pos((ds, 'ZW', 'geom', 'deliv')) for ds in present)
    r3 = all(ok_pos((ds, 'ZW', 'detector', 'iou')) for ds in present)
    r4 = all(abs(diffs_all[(ds, 'ZW', 'detector', 'diag')][0]) <= 0.03 for ds in present if ds in ('icbhi', 'circor'))
    rows = [('R1', 'repair: delivered findings $ZW-$detector $\\ge+0.05$, CI$>0$, all data',
             ', '.join('%+.3f' % diffs_all[(ds, 'ZW', 'detector', 'deliv')][0] for ds in present), r1),
            ('R2', 'repair: $ZW-$geometry search on delivered $>0$, CI$>0$, all data',
             ', '.join('%+.3f' % diffs_all[(ds, 'ZW', 'geom', 'deliv')][0] for ds in present), r2),
            ('R3', 'repair: boundary agreement $ZW-$detector $>0$, CI$>0$, all data',
             ', '.join('%+.3f' % diffs_all[(ds, 'ZW', 'detector', 'iou')][0] for ds in present), r3),
            ('R4', 'null: diagnosis $ZW-$detector within $\\pm0.03$, ICBHI and CirCor',
             ', '.join('%+.3f' % diffs_all[(ds, 'ZW', 'detector', 'diag')][0] for ds in present if ds in ('icbhi', 'circor')), r4)]
    open(os.path.join(out, 'prereg_repair_rows.tex'), 'w').write(
        '\n'.join('%s & %s & %s & %s \\\\' % (h, t, o, r'\checkmark' if k else r'$\times$') for h, t, o, k in rows) + '\n')
    for h, t, o, k in rows:
        print('%-3s %s | %s' % (h, 'PASS' if k else 'FAIL', o))
    seen = set()
    lines = []
    for k, v in macros:
        if k in seen:
            continue
        seen.add(k)
        lines.append('\\newcommand{\\%s}{%s}' % (k, v))
    open(os.path.join(out, 'numbers_repair.tex'), 'w').write('\n'.join(lines) + '\n')
    json.dump(summary, open(os.path.join(out, 'repair_summary.json'), 'w'), indent=1)
    print('wrote tab_repair.tex, %d macros (%s)' % (len(lines), sub))


if __name__ == '__main__':
    main()
