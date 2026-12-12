"""Part 16 rehearsal summary -> constants. The end-to-end rehearsal files (VALIDATION rows) are paired with the Parts 12-13
rehearsal files of the same targets and seeds (VALIDATION rows, never outcomes).
  python make_part16_rehearsal.py <e2e_rehearsal_dir> <p12_rehearsal_dir> <p13_rehearsal_dir> <constants_out.json>"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import part16_gate as GATE      # noqa: E402
import score_part16 as SC       # noqa: E402

RUN_SEEDS = {'sprsound': [42, 123, 456, 789, 1234], 'hflung': [42, 123, 456, 789, 1234], 'icbhi_rec': [42, 123, 456, 789, 1234]}


def main():
    ed, p12, p13, out = sys.argv[1:5]
    Z = {}
    for d, (t, part) in SC.DIRS.items():
        for s in RUN_SEEDS[t]:
            fe = os.path.join(ed, 'e2e16_%s_seed%d.npz' % (t, s))
            fp = os.path.join(p12, 'crosspop_%s_seed%d.npz' % (d, s)) if part == 12 else os.path.join(p13, 'mca_%s_seed%d.npz' % (d, s))
            if not (os.path.exists(fe) and os.path.exists(fp)):
                continue
            ze, zp = dict(np.load(fe)), dict(np.load(fp))
            assert np.array_equal(ze['idx'], zp['idx']), 'validation rows differ (%s, %s)' % (fe, fp)
            Z[d, s, 0] = (zp, ze)
    print('paired rehearsal files:', sorted({(d, s) for d, s, g in Z}))
    rng = np.random.default_rng(16)
    est = SC.run_tests(Z, 4000, rng)
    for k, v in est.items():
        print('%s: %+.4f [%+.4f, %+.4f] p %.4f  per direction %s' % (k, v['T'], v['lo'], v['hi'], v['p'], {a: round(b, 4) for a, b in v['per_dir'].items()}))
    rd = {k: SC.T_stat(SC.rows_for(Z, k), 2000, rng) for k in SC.READINGS}
    for k, v in rd.items():
        print('  %-14s %.4f  per direction %s' % (k, v['T'], {a: round(b, 4) for a, b in v['per_dir'].items()}))
    h = GATE.part16_hash()
    json.dump(dict(run_seeds=RUN_SEEDS, rehearsal=est, readings=rd, rehearsal_pairs=sorted('%s_%d' % (d, s) for d, s, g in Z), part16_hash=h,
                   n_records={d: int((next(zp for (dd, s, g), (zp, ze) in Z.items() if dd == d)['y'] != SC.IGN).sum()) for d in SC.DIRS}),
              open(out, 'w'), indent=1, default=float)
    print('wrote', out, 'hash', h)


if __name__ == '__main__':
    main()
