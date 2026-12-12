"""Part 14 rehearsal summary -> constants (rehearsal files hold VALIDATION rows only: HF_Lung VAL clusters, ICBHI VAL patients).
  python make_part14_rehearsal.py <rehearsal_dir> <constants_out.json>"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import glob
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import part14_gate as GATE      # noqa: E402
import score_part14 as SC       # noqa: E402

RUN_SEEDS = {'icbhi_rec': [42, 123, 456, 789, 1234], 'hflung': [42, 123, 456]}


def main():
    d, out = sys.argv[1], sys.argv[2]
    Z = {}
    for f in sorted(glob.glob(os.path.join(d, 'heads14_*_seed*.npz'))):
        m = re.search(r'heads14_(\w+?)_seed(\d+)\.npz', os.path.basename(f))
        Z[m.group(1), int(m.group(2)), 0] = dict(np.load(f))
    assert Z, 'no rehearsal files'
    SC.DS = tuple(sorted({k[0] for k in Z}))
    rng = np.random.default_rng(14)
    est = SC.run_tests(Z, 4000, rng)
    for k, v in est.items():
        print('%s: %+.4f [%+.4f, %+.4f] p %.4f  per dataset %s' % (k, v['T'], v['lo'], v['hi'], v['p'], {a: round(b, 4) for a, b in v['per_dir'].items()}))
    rd = {}
    for k in SC.READINGS:
        rd[k] = SC.T_stat(SC.rows_for(Z, k), 2000, rng)
        print('  %-22s %+.4f [%+.4f, %+.4f]  per dataset %s' % (k, rd[k]['T'], rd[k]['lo'], rd[k]['hi'], {a: round(b, 4) for a, b in rd[k]['per_dir'].items()}))
    h = GATE.part14_hash()
    seeds = {dd: sorted({s for (a, s, g) in Z if a == dd}) for dd in SC.DS}
    json.dump(dict(run_seeds=RUN_SEEDS, rehearsal=est, readings=rd, rehearsal_seeds=seeds, part14_hash=h,
                   n_records={dd: int((next(z for (a, s, g), z in Z.items() if a == dd)['y'] != SC.IGN).sum()) for dd in SC.DS}),
              open(out, 'w'), indent=1, default=float)
    print('wrote', out, 'hash', h)


if __name__ == '__main__':
    main()
