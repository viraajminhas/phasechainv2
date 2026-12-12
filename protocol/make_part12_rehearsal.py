"""Part 12 rehearsal analysis (VALIDATION only): R1-R4 and readings with the frozen scorer's statistics, per direction and
combined, and the constants file (seed lists). The rehearsal has no DEV set: the R3 decision is made on the validation
file itself (the cross-fit decides on DEV_g and scores on OUT_g).
  python make_part12_rehearsal.py <rehearsal_dir> <out.json>"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import glob
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import score_part12 as SC      # noqa: E402


def main():
    d, out = sys.argv[1], sys.argv[2]
    Z = {}
    for f in sorted(glob.glob(os.path.join(d, 'crosspop_*_seed*.npz'))):
        m = re.search(r'crosspop_(\w+)_seed(\d+)\.npz', os.path.basename(f))
        z = dict(np.load(f)); Z[m.group(1), int(m.group(2)), 0] = (z, z)
    assert Z, 'no rehearsal files in %s' % d
    dirs = sorted({k[0] for k in Z})
    h = SC.GATE.part12_hash()
    for k, (z, _) in Z.items():
        assert str(z.get('part12_hash', h)) == h, 'rehearsal file %s carries another hash' % (k,)
    rng = np.random.default_rng(12)
    est, rd = {}, {}
    SC.DIRS = tuple(d for d in dirs if d != 'spr2ext') or tuple(dirs)
    Zx = {k: v for k, v in Z.items() if k[0] == 'spr2ext'}; Z = {k: v for k, v in Z.items() if k[0] != 'spr2ext'}
    for k, side, tdirs in SC.TESTS:
        dd = tuple(d for d in tdirs if d in SC.DIRS) or SC.DIRS
        est[k] = SC.T_stat(SC.rows_for(Z, k, dd), 4000, rng, side); est[k]['dirs'] = list(dd)
        print('%s (%s): %+.4f [%+.4f, %+.4f] p %.4f  per direction %s' % (k, ','.join(dd), est[k]['T'], est[k]['lo'], est[k]['hi'], est[k]['p'],
                                                                         {a: round(b, 4) for a, b in est[k]['per_dir'].items()}))
    for k in ('R2', 'R3', 'R4'):
        rd[k.lower() + '_both'] = SC.T_stat(SC.rows_for(Z, k), 4000, rng)
        print('  %-26s %+.4f [%+.4f, %+.4f]  per direction %s' % (k + ' both', rd[k.lower() + '_both']['T'], rd[k.lower() + '_both']['lo'],
                                                                 rd[k.lower() + '_both']['hi'], {a: round(b, 4) for a, b in rd[k.lower() + '_both']['per_dir'].items()}))
    for k in SC.READINGS:
        rd[k] = SC.T_stat(SC.rows_for(Z, k), 4000, rng)
        print('  %-26s %+.4f [%+.4f, %+.4f]  per direction %s' % (k, rd[k]['T'], rd[k]['lo'], rd[k]['hi'], {a: round(b, 4) for a, b in rd[k]['per_dir'].items()}))
    for name, (i, j) in (('abn_src', (0, 0)), ('abn_lab', (0, 5)), ('abn_seg', (5, 0)), ('abn_both', (5, 5))):
        rd[name] = SC.T_stat(SC.rows_abn(Z, i, j), 4000, rng)
        print('  %-26s %.4f  per direction %s' % (name, rd[name]['T'], {a: round(b, 4) for a, b in rd[name]['per_dir'].items()}))
    rd.update(SC.screening_summary(Z, rng, 1000))
    for k in sorted(x for x in rd if x.startswith(('auroc', 'spec95'))):
        print('  %-26s %.4f [%.4f, %.4f]  per direction %s' % (k, rd[k]['T'], rd[k]['lo'], rd[k]['hi'], {a: round(b, 4) for a, b in rd[k]['per_dir'].items()}))
    if Zx:
        for k in ('R1', 'R2', 'acc_src', 'acc_lab', 'acc_seg', 'credit_lab', 'credit_lab_refit'):
            v = SC.T_stat(SC.rows_for(Zx, k, ('spr2ext',)), 2000, rng)
            print('  spr2ext smoke (release taggers read on 2022 VAL) %-16s %+.4f [%+.4f, %+.4f]' % (k, v['T'], v['lo'], v['hi']))
    seeds = {dd: sorted({s for (a, s, g) in {**Z, **Zx} if a == dd}) for dd in dirs}
    json.dump(dict(run_seeds={'hf2spr': [42, 123, 456, 789, 1234], 'spr2hf': [42, 123, 456, 789, 1234], 'spr2ext': [42, 123, 456]}, rehearsal=est, readings=rd,
                   rehearsal_seeds=seeds, part12_hash=h, n_records={dd: int((next(z for (a, s, g), (z, _) in {**Z, **Zx}.items() if a == dd)['y'] != SC.IGN).sum()) for dd in dirs}),
              open(out, 'w'), indent=1)
    print('wrote', out)


if __name__ == '__main__':
    main()
