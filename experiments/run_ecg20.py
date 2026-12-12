"""Part 20: a third ECG population. Part 15's experiment (consumer matching in ECG: beat detector -> beat classifier ->
consumer -> window label) on four new transfer directions with the St Petersburg INCART 12-lead Arrhythmia Database
(incart; 75 half-hour records from 32 patients, 257 Hz, lead II, built by ecg/prep_incart.py in Part 15's format) as
target and as source: mit2inc, sv2inc, inc2mit, inc2sv. Everything else is Part 15's frozen code, imported and not changed:
run_ecg15.run_one (source models on all source windows; target detector and classifier at fractions 1/16 and 1 of FIT_g's
patients, cross-fitted on FIT_g by 5 patient folds; every (S, L) pair with its own consumer f0; the oracles 10, 01, 11, 01r,
10r, 01r_own, 10r_own; class probabilities at (src, src); the end-to-end 1-D CNN), run_ecg15.splits (VALIDATION =
md5('part15val_<patient>') mod 100 < 20, five outer groups by md5('part15outer_<patient>') mod 5), the same seeds.

  python run_ecg20.py <direction> <seed> [...]                REHEARSAL: FIT -> target VAL patients
  PV3_TEST=1 python run_ecg20.py cf <direction> <seed> [...]  CROSS-FIT (frozen)
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import run_ecg15 as R                                         # noqa: E402  (Part 15's frozen pipeline and splits)
from ecg import models as EM                                  # noqa: E402

OUT = os.path.join(R.ROOT, 'ecg20')
DIRS = {'mit2inc': ('mitdb', 'incart'), 'sv2inc': ('svdb', 'incart'), 'inc2mit': ('incart', 'mitdb'), 'inc2sv': ('incart', 'svdb')}


def main():
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    args = sys.argv[1:]
    mode = 'cf' if args[0] == 'cf' else 'rehearsal'
    direction = args[1] if mode == 'cf' else args[0]
    seeds = [int(a) for a in (args[2:] if mode == 'cf' else args[1:])]
    assert direction in DIRS
    if mode == 'rehearsal' and os.environ.get('PV3_TEST') == '1':
        raise SystemExit('rehearsal mode never reads outcome rows; unset PV3_TEST')
    if mode == 'cf':
        if os.environ.get('PV3_TEST') != '1':
            raise SystemExit('cf mode requires PV3_TEST=1 (and the Part-20 freeze)')
        import part20_gate as GATE
        CONST = GATE.freeze_gate()
        assert seeds == CONST['run_seeds'][direction], 'seeds differ from the frozen list'
    src_db, tgt_db = DIRS[direction]
    sz, tz = R.load(src_db), R.load(tgt_db)
    cache = {}

    def src_models(seed):
        if seed not in cache:
            cache[seed] = (EM.train_detector(sz['x'], sz['r_peaks'], seed * 100 + 1),
                           EM.train_classifier(sz['x'], sz['r_peaks'], sz['beat_cls'], seed * 100 + 2))
        return cache[seed]
    if mode == 'rehearsal':
        od = os.path.join(OUT, 'rehearsal'); os.makedirs(od, exist_ok=True)
        fit, dev, _ = R.splits(tz, -1)
        for seed in seeds:
            t0 = time.time()
            z = R.run_one(src_models(seed), tz, fit, {'val': dev}, seed, 0)['val']
            np.savez_compressed(os.path.join(od, 'ecg20_%s_seed%d.npz' % (direction, seed)), **z)
            print(R.summary(z, direction, seed, '[%.0fs] VALIDATION' % (time.time() - t0)), flush=True)
        print('ECG20_DONE REHEARSAL', direction, flush=True)
        return
    import run_alloc as RA
    crashfix = os.environ.get('PV3_CRASHFIX') == '1'
    od = os.path.join(OUT, 'cf'); os.makedirs(od, exist_ok=True)
    if os.path.exists(os.path.join(od, 'SCORED.marker')):
        raise SystemExit('refused: outcomes were already scored')
    h = GATE.part20_hash()
    RA.start_marker(od, 'ecg20_' + direction, seeds, crashfix)
    open(os.path.join(od, 'STARTED_ecg20_' + direction), 'a').write('part20_hash %s\n' % h)
    for seed in seeds:
        for g in range(R.G_OUT):
            fo = os.path.join(od, 'ecg20_%s_s%d_g%d_out.npz' % (direction, seed, g)); fd = fo.replace('_out.npz', '_dev.npz')
            if os.path.exists(fo) and not crashfix:
                raise SystemExit('refused: %s exists (outcomes are read once)' % fo)
            if os.path.exists(fo) and crashfix:
                try:
                    if str(np.load(fo)['part20_hash']) == h and str(np.load(fd)['part20_hash']) == h:
                        continue
                except Exception:   # noqa: BLE001
                    pass
            t0 = time.time()
            fit, dev, outg = R.splits(tz, g)
            zz = R.run_one(src_models(seed), tz, fit, {'dev': dev, 'out': outg}, seed, g)
            RA.save_atomic(fd, **zz['dev'], part20_hash=h); RA.save_atomic(fo, **zz['out'], part20_hash=h)
            print('%s seed %d group %d done [%.0fs] (outcomes saved, not printed)' % (direction, seed, g, time.time() - t0), flush=True)
    print('ECG20_DONE CF', direction, flush=True)


if __name__ == '__main__':
    main()
