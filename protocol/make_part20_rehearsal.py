"""Part 20 rehearsal summary -> constants (target VALIDATION patients only; decisions and outcomes both on the validation
file, so the decision statistics are optimistic).
  python make_part20_rehearsal.py <rehearsal_dir> <constants_out.json>"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import glob
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import part20_gate as GATE      # noqa: E402
import score_part20 as SC       # noqa: E402

RUN_SEEDS = {d: [42, 123, 456, 789, 1234] for d in SC.DIRS}


def main():
    d, out = sys.argv[1], sys.argv[2]
    Z = {}
    for f in sorted(glob.glob(os.path.join(d, 'ecg20_*_seed*.npz'))):
        m = re.search(r'ecg20_(\w+?)_seed(\d+)[.]npz', os.path.basename(f))
        z = dict(np.load(f)); Z[m.group(1), int(m.group(2)), 0] = (z, z)
    assert Z, 'no rehearsal files'
    have = tuple(sorted({k[0] for k in Z}))
    SC.DIRS = have
    SC.TESTS = tuple((k, side, m, tuple(x for x in dirs if x in have)) for k, side, m, dirs in SC.TESTS)
    rng = np.random.default_rng(20)
    est = SC.run_tests(Z, 4000, rng)
    for k, v in est.items():
        print('%s (margin %.2f, dirs %s): %+.4f [%+.4f, %+.4f] p %.4f  per direction %s' % (k, v['margin'], v['dirs'], v['T'], v['lo'], v['hi'], v['p'],
                                                                                        {a: round(b, 4) for a, b in v['per_dir'].items()}))
    rd = {k: SC.S15.T_stat(SC.rows_for(Z, k), 2000, rng) for k in SC.READINGS}
    for k, v in rd.items():
        print('  %-26s %+.4f [%+.4f, %+.4f]  per direction %s' % (k, v['T'], v['lo'], v['hi'], {a: round(b, 4) for a, b in v['per_dir'].items()}))
    dec = SC.decisions(Z)
    for k, v in dec.items():
        print('  decision %-20s findings %.2f right %.2f agree %.2f (n %d)' % (k, v['findings'], v['right'], v['agree'], v['n']))
    for dd in have:
        for (a, s, g), (zo, _) in sorted(Z.items()):
            if a == dd:
                print('  %s seed %d: det F1 src/1-16/1 %s; beat acc %s' % (dd, s, ' '.join('%.2f' % v for v in zo['seg_f1']), ' '.join('%.2f' % v for v in zo['beat_acc'])))
    h = GATE.part20_hash()
    json.dump(dict(run_seeds=RUN_SEEDS, rehearsal=est, readings=rd, decisions=dec, rehearsal_seeds={dd: sorted({s for (a, s, g) in Z if a == dd}) for dd in have},
                   part20_hash=h, n_records={dd: int(len(next(z for (a, s, g), (z, _) in Z.items() if a == dd)['y'])) for dd in have}),
              open(out, 'w'), indent=1, default=float)
    print('wrote', out, 'hash', h)


if __name__ == '__main__':
    main()
