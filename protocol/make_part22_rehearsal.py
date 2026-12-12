"""Part 22 rehearsal summary -> constants (VALIDATION patients only; FIT = every other patient of the population).
  python make_part22_rehearsal.py <rehearsal_dir> <constants_out.json>"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import glob
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import part22_gate as GATE      # noqa: E402
import score_part22 as SC       # noqa: E402

RUN_SEEDS = {p: [42, 123, 456, 789, 1234] for p in SC.POPS}


def fmt(v):
    v = np.asarray(v)
    if v.ndim == 0:
        return '%+.3f' % float(v)
    return '[' + ' '.join(fmt(x) for x in v) + ']'


def main():
    d, out = sys.argv[1], sys.argv[2]
    Z = {p: [] for p in SC.POPS}
    for f in sorted(glob.glob(os.path.join(d, 'p22_*_seed*.npz'))):
        m = re.search(r'p22_(\w+?)_seed(\d+)[.]npz', os.path.basename(f))
        Z[m.group(1)].append((int(m.group(2)), dict(np.load(f, allow_pickle=False))))
    Z = {p: v for p, v in Z.items() if v}
    assert Z, 'no rehearsal files'
    rng = np.random.default_rng(22)
    res, readings, extra, npat, grids = SC.analyze(Z, 4000, rng)
    pd = lambda v: ' '.join('%s %+.3f' % (a, b) for a, b in v.items())
    for k in SC.TESTS:
        v = res[k]
        print('%s (margin %.2f): %+.4f [%+.4f, %+.4f] p %.4f  per population %s' % (k, v['margin'], v['T'], v['lo'], v['hi'], v['p'], pd(v['per_pop'])))
    lv, cs, qs = grids['levels'], grids['cs'], grids['qs']
    for q, name in (('A_ll', 'ARM A, log-loss (rows: lambda; columns: C %s)' % cs), ('A_ac', 'ARM A, accuracy')):
        print('==== %s' % name)
        for key in ('r_own', 'r_perf', 'dstar', 'own', 'perf'):
            T = np.array(readings[q][key]['T'])
            for k in range(len(lv)):
                print('  %-7s lambda %.2f: %s' % (key, lv[k], ' '.join('%+.3f' % x for x in T[k])))
        print('  viol by C: %s' % ' '.join('%.2f' % x for x in readings[q]['viol']['T']))
    for q, name in (('B_ll', 'ARM B, log-loss (rows: lambda; columns: q %s)' % qs), ('B_ls', 'ARM B, least squares'), ('B_ac', 'ARM B, accuracy')):
        print('==== %s' % name)
        for key in ('r_own', 'r_perf', 'gm', 'dstar'):
            T = np.array(readings[q][key]['T'])
            for k in range(len(lv)):
                print('  %-7s lambda %.2f: %s' % (key, lv[k], ' '.join('%+.3f' % x for x in T[k])))
        for key in ('err_own', 'err_perf', 'err_gm', 'slope_own', 'slope_perf', 'wslope_own', 'wslope_perf', 'viol'):
            r = readings[q][key]
            print('  %-10s by q: %s   lo %s hi %s' % (key, ' '.join('%+.4f' % x for x in r['T']), ' '.join('%+.3f' % x for x in r['lo']), ' '.join('%+.3f' % x for x in r['hi'])))
            for pp, v in r['per_pop'].items():
                print('      %-9s %s' % (pp, ' '.join('%+.3f' % x for x in v)))
    for pp, e in extra.items():
        print('  %s realized reliability %s; flip share %s; coef ratio f0/fj at C grid, lambda rows %s' % (
            pp, ' '.join('%.3f' % v for v in e['B_lam_hat']), ' '.join('%.3f' % v for v in e['B_flip_share']),
            '; '.join(' '.join('%.2f' % x for x in row) for row in e['A_coef_ratio'])))
    h = GATE.part22_hash()
    json.dump(dict(run_seeds=RUN_SEEDS, levels=lv, cs=cs, qs=qs, margins=dict(j1=SC.MARGIN_J1, j2=SC.MARGIN_J2, delta=SC.DELTA, d_floor=SC.D_FLOOR),
                   order=list(SC.TESTS), rehearsal=res, readings=readings, extra=extra, part22_hash=h,
                   rehearsal_seeds={pp: sorted({s for s, _ in Z[pp]}) for pp in Z},
                   n_records={pp: int(len(Z[pp][0][1]['y'])) for pp in Z}, n_patients=npat),
              open(out, 'w'), indent=1, default=float)
    print('wrote', out, 'hash', h)


if __name__ == '__main__':
    main()
