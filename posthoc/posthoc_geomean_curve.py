"""POST HOC readings from saved outcome files (after every read; no new model):
(a) the geometric-mean prediction of the proposition in LOG-LOSS: for the findings step at the transferred state, with the
    saved class probabilities, C_own = nll(v00) - nll(v01), C_perf = nll(v01r_own) - nll(v01r), D* = nll(v00) - nll(v01r);
    compare D* with sqrt(C_own * C_perf), per direction (Parts 13 LR/trees, 15, 17 at every keep rate: detection step there).
(b) the annotation learning curve against the matched credit (Part 12): realized gain of re-annotating findings at target
    fractions 1/16..1 (acc(v00 at (0, f)) - acc(v00 at (0, 0))) against D* = acc(v01r) - acc(v00) at (0, 0).
Writes <out_dir>/tab_geomean.tex (supplement table) and <out_dir>/numbers_geomean.tex (Pgm macros).
  python posthoc/posthoc_geomean_curve.py [<out_dir>]"""
import glob
import os
import re
import sys

import numpy as np

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IGN = -100


def nll(P, y):
    return float(-np.log(np.clip(P[np.arange(len(y)), y], 1e-6, 1)).mean())


def geo(files, probs):
    """probs(z) -> dict k -> [n, C] at the step under study; returns mean C_own, C_perf, D*, sqrt(C_own C_perf)"""
    rows = []
    for f in files:
        z = np.load(f); y = z['y']; ok = y != IGN; P = probs(z)
        a = lambda k: nll(P[k][ok], y[ok])
        rows.append((a('v00') - a('v01'), a('v01r_own') - a('v01r'), a('v00') - a('v01r')))
    r = np.array(rows).mean(0)
    g = float(np.sqrt(r[0] * r[1])) if r[0] > 0 and r[1] > 0 else float('nan')
    return r[0], r[1], r[2], g


def fmt(x):
    return 'n/a' if x != x else '%+.3f' % x


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(R, 'paper_v17')
    rows = []
    for d, nm in (('mit2sv', 'ECG, MIT-BIH to SVDB, beat labels'), ('sv2mit', 'ECG, SVDB to MIT-BIH, beat labels')):
        fs = sorted(glob.glob(os.path.join(R, 'artifacts/part15/ecg15/cf/ecg15_%s_s*_g*_out.npz' % d)))
        rows.append((nm, 15) + geo(fs, lambda z: {k: z['pr_' + k] for k in ('v00', 'v01', 'v01r', 'v01r_own')}))
    for d, nm in (('hf2icbhi', 'adults to ICBHI'), ('spr2icbhi', 'children to ICBHI')):
        fs = sorted(glob.glob(os.path.join(R, 'artifacts/part13/mca/cf/mca_%s_s*_g*_out.npz' % d)))
        for pre, fam in (('', 'logistic'), ('g_', 'trees')):
            rows.append(('%s, %s consumer, findings' % (nm, fam), 13) + geo(fs, lambda z, pre=pre: {k: z[pre + 'pr_' + k][0] for k in ('v00', 'v01', 'v01r', 'v01r_own')}))
    for d, nm in (('mit2sv', 'MIT-BIH to SVDB'), ('sv2mit', 'SVDB to MIT-BIH')):
        fs = sorted(glob.glob(os.path.join(R, 'artifacts/part17/ecg17/cf/ecg17_%s_s*_g*_out.npz' % d)))
        OS = [str(s) for s in np.load(fs[0])['opts_s']]
        for keep in (50, 30, 20, 10):
            iw = OS.index('weak%d' % keep)
            rows.append(('ECG, %s, detection, %d\\%% of beats kept' % (nm, keep), 17)
                        + geo(fs, lambda z, iw=iw: {'v00': z['pr_v00'][iw], 'v01': z['pr_v10'][iw], 'v01r': z['pr_v10r'][iw], 'v01r_own': z['pr_v10r_own'][iw]}))
    print('(a) geometric mean in log-loss: C_own, C_perf, D*, sqrt(C_own C_perf)  [D*/sqrt]')
    L = ['\\begin{tabular}{@{}lrrrrr@{}}', '\\toprule', 'Setting & $C_{\\mathrm{own}}$ & $C_{\\mathrm{perf}}$ & $D^{*}$ & $\\sqrt{C_{\\mathrm{own}}C_{\\mathrm{perf}}}$ & ratio\\\\', '\\midrule']
    for nm, part, co, cp, ds, g in rows:
        ratio = ds / g if g == g and g > 0 else float('nan')
        print('  P%d %-50s %+.3f %+.3f %+.3f %s  [%s]' % (part, nm, co, cp, ds, fmt(g), 'n/a' if ratio != ratio else '%.2f' % ratio))
        L.append('%s & %s & %s & %s & %s & %s\\\\' % (nm, fmt(co), fmt(cp), fmt(ds), fmt(g), 'n/a' if ratio != ratio else '%.2f' % ratio))
    L += ['\\bottomrule', '\\end{tabular}']
    os.makedirs(out_dir, exist_ok=True)
    open(os.path.join(out_dir, 'tab_geomean.tex'), 'w', encoding='utf-8', newline='\n').write('\n'.join(L).replace('+', '$+$').replace('-0.', '$-$0.') + '\n')
    print('(b) Part 12 annotation learning curve of the findings step vs the matched credit (accuracy)')
    M = []
    for d, tag in (('hf2spr', 'AC'), ('spr2hf', 'CA')):
        fs = sorted(glob.glob(os.path.join(R, 'artifacts/part12/crosspop/cf/crosspop_%s_s*_g*_out.npz' % d)))
        curve, dstar = [], []
        for f in fs:
            z = np.load(f); y = z['y']; ok = y != IGN
            acc = lambda k, i, j: float((z[k][i, j][ok] == y[ok]).mean())
            a0 = acc('v00', 0, 0)
            curve.append([acc('v00', 0, j) - a0 for j in range(1, 6)]); dstar.append(acc('v01r', 0, 0) - a0)
        c = np.array(curve).mean(0)
        print('  %-7s realized at 1/16, 1/8, 1/4, 1/2, 1: %s | matched D* %+.3f' % (d, ' '.join('%+.3f' % v for v in c), np.mean(dstar)))
        for name, v in zip(('Sixteenth', 'Eighth', 'Quarter', 'Half', 'Full'), c):
            M.append('\\newcommand{\\PgmCurve%s%s}{%+.3f}' % (tag, name, v))
        M.append('\\newcommand{\\PgmDstar%s}{%+.3f}' % (tag, np.mean(dstar)))
        M.append('\\newcommand{\\PgmShare%s}{%.0f}' % (tag, 100 * c[-1] / np.mean(dstar)))
    open(os.path.join(out_dir, 'numbers_geomean.tex'), 'w', encoding='utf-8', newline='\n').write(
        '% POST HOC (posthoc/posthoc_geomean_curve.py)\n' + '\n'.join(M).replace('{-0.', '{\\textminus{}0.') + '\n')
    print('wrote', out_dir)


if __name__ == '__main__':
    main()
