"""Score the cross-fitted internal replication (run_crossfit.py outputs) with the Part-4 rules.

Per recording, correctness is averaged over the available seeds; contrasts are seed-averaged paired
differences with 2000-replicate patient-cluster bootstrap CIs (pv3.metrics), printed beside the
per-seed paired differences.

usage: python make_crossfit_tables.py <out_dir> <dataset> [<dataset> ...]
writes: <out_dir>/crossfit_summary.json, <out_dir>/numbers_crossfit.tex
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


def macro_name(*parts):
    s = ''.join(str(p).replace('-', ' ').title().replace(' ', '') for p in parts)
    for a, b in (('_', ''), ('.', ''), ('0', 'Zero'), ('1', 'One'), ('2', 'Two'), ('3', 'Three'), ('4', 'Four'),
                 ('5', 'Five'), ('6', 'Six'), ('7', 'Seven'), ('8', 'Eight'), ('9', 'Nine')):
        s = s.replace(a, b)
    return s


def load(ds, backbone):
    files = sorted(glob.glob(os.path.join(ROOT, 'crossfit', f'crossfit_{ds}_{backbone}_seed*.npz')))
    Z = []
    for f in files:
        with np.load(f) as z:
            Z.append({k: z[k] for k in z.files})
    return Z, [int(f.rsplit('seed', 1)[1][:-4]) for f in files]


def per_recording(Z, variant, arm):
    """[n_seeds, n] correctness for one variant and arm, aligned to the first seed's recording order."""
    ref = Z[0]['idx']
    out = []
    for z in Z:
        pos = {r: i for i, r in enumerate(z['idx'])}
        o = np.array([pos[r] for r in ref])
        diag = z['diag'][o]
        if arm == 'det':
            c = z[f'{variant}_dp_det'][o] == diag
        elif arm == 'gold':
            c = z[f'{variant}_dp_gold'][o] == diag
        elif arm == 'cand':
            cand = z[f'{variant}_dp_cand'][o]
            nd = z['cand_kind'] != 0
            c = (cand[:, nd] == diag[:, None]).mean(1)
        elif arm.startswith('kind'):
            kk = int(arm[4:])
            cand = z[f'{variant}_dp_cand'][o]
            sel = z['cand_kind'] == kk
            c = (cand[:, sel] == diag[:, None]).mean(1)
        else:
            raise ValueError(arm)
        out.append(c.astype(float))
    return np.array(out)


def macro_recall(Z, variant, arm):
    vals = []
    for z in Z:
        diag, hd = z['diag'], z['has_diag'].astype(bool)
        pred = z[f'{variant}_dp_{arm}']
        rec = [((pred == c) & (diag == c))[hd].sum() / max(((diag == c) & hd).sum(), 1) for c in np.unique(diag[hd])]
        vals.append(np.mean(rec))
    return float(np.mean(vals))


def main():
    out = sys.argv[1]
    datasets = sys.argv[2:]
    backbone = os.environ.get('PV3_BACKBONE', 'audioset')
    os.makedirs(out, exist_ok=True)
    summary, macros = {}, []
    for ds in datasets:
        Z, seeds = load(ds, backbone)
        if not Z:
            print('no crossfit files for', ds)
            continue
        variants = sorted({k.split('_dp_')[0] for k in Z[0] if '_dp_' in k})
        hd = Z[0]['has_diag'].astype(bool)
        groups = patient_groups(Z[0]['patient'][hd])
        S = {'n': int(hd.sum()), 'patients': len(groups), 'seeds': seeds, 'acc': {}, 'diff': {}, 'macro': {}}
        print('\n%s/%s crossfit | %d recordings with a diagnosis, %d patients | seeds %s'
              % (ds, backbone, hd.sum(), len(groups), seeds))
        arms = ['gold', 'det', 'cand', 'kind1', 'kind4']
        print('%-6s ' % 'head' + ' '.join('%8s' % a for a in arms) + '   macro-recall det')
        cache = {}
        for v in variants:
            row = []
            for a in arms:
                x = per_recording(Z, v, a)[:, hd]
                cache[(v, a)] = x
                S['acc'][f'{v}/{a}'] = {'mean': float(x.mean()), 'per_seed': x.mean(1).tolist()}
                macros.append((macro_name('cf', ds, v, a), '%.3f' % x.mean()))
                row.append('%8.3f' % x.mean())
            S['macro'][v] = macro_recall(Z, v, 'det')
            print('%-6s ' % v + ' '.join(row) + '   %.3f' % S['macro'][v])
        contrasts = [('edt', 'sq', 'det'), ('edt', 'jit', 'det'), ('edt', 'det', 'det'), ('jit', 'sq', 'det'),
                     ('edt', 'sq', 'cand'), ('edt', 'jit', 'cand'), ('edt', 'det', 'cand'), ('jit', 'sq', 'cand'),
                     ('edt', 'sq', 'gold'), ('edt', 'jit', 'gold'), ('edt', 'sq', 'kind4'), ('edt', 'jit', 'kind4')]
        print('paired differences (seed-averaged; patient-cluster bootstrap 95% CI; per-seed values):')
        for a, b, arm in contrasts:
            if (a, arm) not in cache or (b, arm) not in cache:
                continue
            xa, xb = cache[(a, arm)], cache[(b, arm)]
            d_rec = (xa - xb).mean(0)

            def fn(ix, d_rec=d_rec):
                return float(d_rec[ix].mean())
            grp = patient_groups(Z[0]['patient'][hd])
            d = fn(np.arange(len(d_rec)))
            lo, hi = ci(cluster_boot(grp, fn, n_boot=2000, seed=1))
            per_seed = (xa - xb).mean(1)
            key = f'{arm}/{a}-{b}'
            S['diff'][key] = {'d': d, 'lo': lo, 'hi': hi, 'per_seed': per_seed.tolist(),
                              'all_seeds_pos': bool((per_seed > 0).all())}
            for nm, val in (('', d), ('lo', lo), ('hi', hi)):
                macros.append((macro_name('cf', ds, arm, a, b, nm), '%+.3f' % val))
            print('  %-6s %-4s - %-4s %+.3f [%+.3f, %+.3f]%s  seeds %s'
                  % (arm, a, b, d, lo, hi, ' *' if (lo > 0 or hi < 0) else '', ' '.join('%+.3f' % p for p in per_seed)))
        # residual consequence: (gold - det) gap per head
        for v in variants:
            gap = (cache[(v, 'gold')] - cache[(v, 'det')]).mean()
            S['acc'][f'{v}/gap'] = {'mean': float(gap)}
            macros.append((macro_name('cf', ds, v, 'gap'), '%.3f' % gap))
        # pre-registered CF1-CF3 (PREREGISTRATION.md Part 4), SPRSound only
        if ds == 'sprsound':
            hyp = []
            e = S['diff'].get('det/edt-sq')
            if e:
                ok = e['d'] >= 0.05 and e['lo'] > 0 and e['all_seeds_pos'] and len(e['per_seed']) == 5
                hyp.append(('CF1', 'detector cycles: search-trained$-$status-quo $\\ge+0.05$, CI$>0$, 5/5 seeds',
                            '%+.3f [%+.3f, %+.3f], seeds %d/%d' % (e['d'], e['lo'], e['hi'], sum(x > 0 for x in e['per_seed']), len(e['per_seed'])), ok))
            e = S['diff'].get('cand/edt-jit')
            if e:
                ok = e['d'] >= 0.03 and e['lo'] > 0 and e['all_seeds_pos'] and len(e['per_seed']) == 5
                hyp.append(('CF2', 'search space: search-trained$-$matched-jitter $\\ge+0.03$, CI$>0$, 5/5 seeds',
                            '%+.3f [%+.3f, %+.3f], seeds %d/%d' % (e['d'], e['lo'], e['hi'], sum(x > 0 for x in e['per_seed']), len(e['per_seed'])), ok))
            e = S['diff'].get('gold/edt-sq')
            if e:
                ok = e['d'] >= -0.03 and e['lo'] >= -0.08
                hyp.append(('CF3', 'annotated cycles: search-trained$-$status-quo $\\ge-0.03$ (lower $\\ge-0.08$)',
                            '%+.3f [%+.3f, %+.3f]' % (e['d'], e['lo'], e['hi']), ok))
            S['hypotheses'] = [dict(h=h, text=t, observed=o, ok=bool(k)) for h, t, o, k in hyp]
            open(os.path.join(out, 'prereg_crossfit_rows.tex'), 'w').write(
                '\n'.join('%s & %s & %s & %s \\\\' % (h, t, o, r'\checkmark' if k else r'$\times$') for h, t, o, k in hyp) + '\n')
            for h, t, o, k in hyp:
                print('%-3s %s | %s' % (h, 'PASS' if k else 'FAIL', o))
            macros += [('CfHypPass', str(sum(k for *_, k in hyp))), ('CfHypTotal', str(len(hyp)))]
        summary[ds] = S
        macros.append((macro_name('cf', ds, 'n'), str(S['n'])))
        macros.append((macro_name('cf', ds, 'patients'), str(S['patients'])))
    json.dump(summary, open(os.path.join(out, 'crossfit_summary.json'), 'w'), indent=1)
    seen, lines = set(), []
    for k, v in macros:
        if k not in seen:
            seen.add(k)
            lines.append('\\newcommand{\\%s}{%s}' % (k, v))
    open(os.path.join(out, 'numbers_crossfit.tex'), 'w').write('\n'.join(lines) + '\n')
    print('wrote crossfit_summary.json and %d macros' % len(lines))


if __name__ == '__main__':
    main()
