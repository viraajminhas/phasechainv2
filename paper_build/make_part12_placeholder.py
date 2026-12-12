"""Development only: build a part12_summary-shaped JSON from REHEARSAL files (validation), so the paper can be
test-compiled and the figure previewed before the single read. Never used for the paper's numbers.
  python make_part12_placeholder.py <rehearsal_dir> <out_summary.json>"""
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
    rng = np.random.default_rng(1)
    res, alive = {}, True
    for k, side, dirs in SC.TESTS:
        st = SC.T_stat(SC.rows_for(Z, k, dirs), 2000, rng, side); st['dirs'] = list(dirs)
        st['tested'] = alive; st['rejected'] = bool(alive and st['p'] <= SC.ALPHA)
        st['guard'] = bool(all((v > 0) if side == 'greater' else (v < 0) for v in st['per_dir'].values()))
        st['passed'] = bool(st['rejected'] and st['guard']); alive = st['rejected']; res[k] = st
    rd = {k: SC.T_stat(SC.rows_for(Z, k), 2000, rng) for k in SC.READINGS}
    for k in ('R2', 'R3', 'R4'):
        rd[k.lower() + '_both'] = SC.T_stat(SC.rows_for(Z, k), 2000, rng)
    Zx = {k: v for k, v in Z.items() if k[0] in SC.EXTRA}; Z = {k: v for k, v in Z.items() if k[0] in SC.DIRS}
    rx = {k: SC.T_stat(SC.rows_for(Zx, k, SC.EXTRA), 500, rng) for k in ('R1', 'R2', 'R3', 'R4', 'R5') + SC.READINGS} if Zx else {}
    if Zx:
        for name, (i, j) in (('abn_src', (0, 0)), ('abn_lab', (0, 5)), ('abn_seg', (5, 0)), ('abn_both', (5, 5))):
            rx[name] = SC.T_stat(SC.rows_abn(Zx, i, j, SC.EXTRA), 500, rng)
        rx.update(SC.screening_summary(Zx, rng, 200, dirs=SC.EXTRA))
    for name, (i, j) in (('abn_src', (0, 0)), ('abn_lab', (0, 5)), ('abn_seg', (5, 0)), ('abn_both', (5, 5))):
        rd[name] = SC.T_stat(SC.rows_abn(Z, i, j), 2000, rng)
    rd.update(SC.screening_summary(Z, rng, 500))
    IGN = SC.IGN
    ZA = {**Z, **Zx}; DX = tuple(d for d in SC.DIRS + SC.EXTRA if any(k[0] == d for k in ZA))
    choice_seg = {dd: float(np.mean([SC.contrast(zo, zd, 'R3')[zo['y'] != IGN].mean() < 0 for (a, s, g), (zo, zd) in ZA.items() if a == dd])) for dd in DX}
    pilot_lab = {dd: float(np.mean([SC.contrast(zo, zd, 'gain_lab16')[zo['y'] != IGN].mean() > SC.contrast(zo, zd, 'gain_seg16')[zo['y'] != IGN].mean()
                                    for (a, s, g), (zo, zd) in ZA.items() if a == dd])) for dd in DX}
    segf1 = {dd: dict(src=float(np.mean([zo['seg_f1'][0] for (a, s, g), (zo, zd) in ZA.items() if a == dd])),
                      full=float(np.mean([zo['seg_f1'][5] for (a, s, g), (zo, zd) in ZA.items() if a == dd]))) for dd in DX}
    counts = {dd: dict(n_records=int((next(zo for (a, s, g), (zo, zd) in ZA.items() if a == dd)['y'] != IGN).sum()),
                       n_patients=int(len(np.unique(next(zo for (a, s, g), (zo, zd) in ZA.items() if a == dd)['patient'])))) for dd in DX}
    json.dump(dict(tests=res, readings=rd, readings_ext=rx, choice_seg=choice_seg, pilot_lab=pilot_lab, seg_f1=segf1, counts=counts, placeholder=True),
              open(out, 'w'), indent=1, default=float)
    print('wrote placeholder', out)


if __name__ == '__main__':
    main()
