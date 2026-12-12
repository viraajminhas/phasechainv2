"""Part 13 rehearsal summary -> constants (no outcome row is read: the rehearsal files hold ICBHI VALIDATION rows only,
with target taggers trained on ICBHI FIT rows). Decisions and outcomes both come from the validation file (as Part 12's
rehearsal), so the rehearsal decision statistics are optimistic.

  python make_part13_rehearsal.py <rehearsal_dir> <constants_out.json>"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import glob
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import part13_gate as GATE      # noqa: E402
import score_part13 as SC       # noqa: E402

RUN_SEEDS = [42, 123, 456, 789, 1234]


def main():
    d, out = sys.argv[1], sys.argv[2]
    Z = {}
    for f in sorted(glob.glob(os.path.join(d, 'mca_*_seed*.npz'))):
        m = re.search(r'mca_(\w+)_seed(\d+)\.npz', os.path.basename(f))
        z = dict(np.load(f)); Z[m.group(1), int(m.group(2)), 0] = (z, z)
    assert Z, 'no rehearsal files in %s' % d
    dirs = sorted({k[0] for k in Z})
    SC.DIRS = tuple(dirs)
    rng = np.random.default_rng(13)
    est = SC.run_tests(Z, 4000, rng)
    for k, v in est.items():
        print('%s: %+.4f [%+.4f, %+.4f] p %.4f  per direction %s' % (k, v['T'], v['lo'], v['hi'], v['p'], {a: round(b, 4) for a, b in v['per_dir'].items()}))
    rd = {}
    for k in SC.READINGS:
        rd[k] = SC.T_stat(SC.rows_for(Z, k), 2000, rng)
        print('  %-24s %+.4f [%+.4f, %+.4f]  per direction %s' % (k, rd[k]['T'], rd[k]['lo'], rd[k]['hi'], {a: round(b, 4) for a, b in rd[k]['per_dir'].items()}))
    for name, (i, j) in (('abn_src', (0, 0)), ('abn_lab', (0, 5)), ('abn_seg', (6, 0)), ('abn_both', (6, 5))):
        rd[name] = SC.T_stat(SC.rows_abn(Z, i, j), 2000, rng)
        print('  %-24s %.4f  per direction %s' % (name, rd[name]['T'], {a: round(b, 4) for a, b in rd[name]['per_dir'].items()}))
    dec = SC.decision_table(Z)
    for k, v in dec.items():
        print('  decision %-34s findings %.2f right %.2f (n %d)' % (k, v['findings'], v['right'], v['n']))
    seeds = {dd: sorted({s for (a, s, g) in Z if a == dd}) for dd in dirs}
    pil = {dd: [int(next(z for (a, s, g), (z, _) in Z.items() if a == dd)['n_pilot'][k]) for k in (0, 1)] for dd in dirs}
    ncp = {dd: int(sum(int(z['n_const_p']) for (a, s, g), (z, _) in Z.items() if a == dd)) for dd in dirs}
    print('pilot rows (boundaries, findings):', pil, '; constant pilot refits:', ncp)
    h = GATE.part13_hash()
    json.dump(dict(run_seeds={'hf2icbhi': RUN_SEEDS, 'spr2icbhi': RUN_SEEDS}, rehearsal=est, readings=rd, decisions=dec,
                   rehearsal_seeds=seeds, part13_hash=h, pilot_rows=pil, constant_pilot_refits=ncp,
                   n_records={dd: int((next(z for (a, s, g), (z, _) in Z.items() if a == dd)['y'] != SC.IGN).sum()) for dd in dirs}),
              open(out, 'w'), indent=1, default=float)
    print('wrote', out, 'hash', h)


if __name__ == '__main__':
    main()
