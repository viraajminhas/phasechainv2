"""Part 19 rehearsal summary -> constants (VALIDATION patients only; FIT = every other patient of the population).
  python make_part19_rehearsal.py <rehearsal_dir> <constants_out.json>"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import glob
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import part19_gate as GATE      # noqa: E402
import score_part19 as SC       # noqa: E402

RUN_SEEDS = {p: [42, 123, 456, 789, 1234] for p in SC.POPS}


def main():
    d, out = sys.argv[1], sys.argv[2]
    Z = {p: [] for p in SC.POPS}
    for f in sorted(glob.glob(os.path.join(d, 'p19_*_seed*.npz'))):
        m = re.search(r'p19_(\w+?)_seed(\d+)[.]npz', os.path.basename(f))
        Z[m.group(1)].append((int(m.group(2)), dict(np.load(f, allow_pickle=False))))
    Z = {p: v for p, v in Z.items() if v}
    assert Z, 'no rehearsal files'
    rng = np.random.default_rng(19)
    res, readings, extra, npat, lv = SC.analyze(Z, 4000, rng)
    pd = lambda v: ' '.join('%s %+.3f' % (a, b) for a, b in v.items())
    for k in SC.TESTS:
        v = res[k]
        print('%s (tolerance %.2f): %+.4f [%+.4f, %+.4f] p %.4f  per population %s' % (k, v['margin'], v['T'], v['lo'], v['hi'], v['p'], pd(v['per_pop'])))
    for q, name in (('ll', 'log-loss (the paper consumer)'), ('ls', 'least squares'), ('ac', 'accuracy')):
        print('==== %s' % name)
        R = readings[q]
        for key in ('r_own', 'r_perf', 'gm', 'dstar', 'own', 'perf'):
            print('  %-7s ' % key + ' | '.join('%.2f: %+.3f [%+.3f, %+.3f]' % (lv[k], r['T'], r['lo'], r['hi']) for k, r in enumerate(R[key])))
            for k, r in enumerate(R[key]):
                print('      lambda %.2f per population %s' % (lv[k], pd(r['per_pop'])))
        for key in ('slope_own', 'icpt_own', 'slope_perf', 'icpt_perf', 'err_own', 'err_perf', 'err_gm', 'viol'):
            r = R[key]
            print('  %-10s %+.4f [%+.4f, %+.4f]  per population %s' % (key, r['T'], r['lo'], r['hi'], pd(r['per_pop'])))
    for pp, e in extra.items():
        print('  %s realized reliability %s; coef ratio lr %s; ls %s' % (pp, ' '.join('%.3f' % v for v in e['lam_hat']),
              ' '.join('%.2f' % v for v in e['coef_ratio']), ' '.join('%.2f' % v for v in e['coef_ratio_ls'])))
    h = GATE.part19_hash()
    json.dump(dict(run_seeds=RUN_SEEDS, levels=lv, tolerances=dict(ls=SC.DELTA_LS, own=SC.DELTA_OWN, perf=SC.DELTA_PERF, gamma=SC.GAMMA),
                   order=list(SC.TESTS), rehearsal=res, readings=readings, extra=extra, part19_hash=h,
                   rehearsal_seeds={pp: sorted({s for s, _ in Z[pp]}) for pp in Z},
                   n_records={pp: int(len(Z[pp][0][1]['y'])) for pp in Z}, n_patients=npat),
              open(out, 'w'), indent=1, default=float)
    print('wrote', out, 'hash', h)


if __name__ == '__main__':
    main()
