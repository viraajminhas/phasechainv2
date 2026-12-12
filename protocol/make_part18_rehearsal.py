"""Part 18 rehearsal summary -> constants (target VALIDATION patients only).
  python make_part18_rehearsal.py <rehearsal_dir> <constants_out.json>"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import glob
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import part18_gate as GATE      # noqa: E402
import score_part18 as SC       # noqa: E402

RUN_SEEDS = {'mit2sv': [42, 123, 456, 789, 1234], 'sv2mit': [42, 123, 456, 789, 1234]}


def main():
    d, out = sys.argv[1], sys.argv[2]
    Z = {}
    for f in sorted(glob.glob(os.path.join(d, 'ecg18_*_seed*.npz'))):
        m = re.search(r'ecg18_(\w+?)_seed(\d+)\.npz', os.path.basename(f))
        z = dict(np.load(f)); Z[m.group(1), int(m.group(2)), 0] = (z, z)
    assert Z, 'no rehearsal files'
    SC.DIRS = tuple(sorted({k[0] for k in Z}))
    keeps = [int(k) for k in next(iter(Z.values()))[0]['keeps']]
    rng = np.random.default_rng(18)
    est = SC.run_tests(Z, 4000, rng)
    for k, v in est.items():
        print('%s (keep %d, margin %.2f): %+.4f [%+.4f, %+.4f] p %.4f  per direction %s' % (k, v['keep'], v['margin'], v['T'], v['lo'], v['hi'], v['p'],
                                                                                           {a: round(b, 4) for a, b in v['per_dir'].items()}))
    per_keep = {}
    for keep in keeps:
        per_keep[str(keep)] = {r: SC.S15.T_stat(SC.rows_for(Z, r, keep), 2000, rng) for r in SC.READINGS}
        print('==== keep %d' % keep)
        for r, v in per_keep[str(keep)].items():
            print('  %-14s %+.4f [%+.4f, %+.4f]  per direction %s' % (r, v['T'], v['lo'], v['hi'], {a: round(b, 4) for a, b in v['per_dir'].items()}))
        for dd in SC.DIRS:
            ba = np.mean([zo['beat_acc'][SC.ki(zo, keep)] for (a, s, g), (zo, _) in Z.items() if a == dd], 0)
            print('  beat accuracy %s src/1/m/1nr: %s' % (dd, ' '.join('%.3f' % b for b in ba)))
    h = GATE.part18_hash()
    json.dump(dict(run_seeds=RUN_SEEDS, keeps=keeps, margins=dict(acc=SC.MARGIN_ACC, ll=SC.MARGIN_LL), rehearsal=est, per_keep=per_keep,
                   rehearsal_seeds={dd: sorted({s for (a, s, g) in Z if a == dd}) for dd in SC.DIRS}, part18_hash=h,
                   n_records={dd: int(len(next(z for (a, s, g), (z, _) in Z.items() if a == dd)['y'])) for dd in SC.DIRS}),
              open(out, 'w'), indent=1, default=float)
    print('wrote', out, 'hash', h)


if __name__ == '__main__':
    main()
