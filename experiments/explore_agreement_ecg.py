"""EXPLORATION (development only, target VALIDATION windows; no outcome patient is touched): does split-half agreement
between two independently trained copies of the findings step (beat classifier) estimate its reliability on the new
population, and does it line up with the false ceiling measured in Part 15's rehearsal (validation) files?

For each direction and seed: the source detector as in Part 15; two beat classifiers trained on disjoint halves of the
source patients (md5('part18half_<p>') mod 100 < 50); both applied to the same detected beats on the target validation
windows; presence features [max P(S), max P(V)] from each copy; split-half Pearson r per feature and the Spearman-Brown
reliability 2r/(1+r). For reference only (uses labels): the correlation of the full classifier's presence with the
annotated presence, and the Part 15 rehearsal credits on the same validation windows.

  python explore_agreement_ecg.py <direction> <seed> [...]"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import run_ecg15 as R                                         # noqa: E402
from ecg import models as EM                                  # noqa: E402


def sb(r):
    return 2 * r / (1 + r) if r > -1 else float('nan')


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else float('nan')


def main():
    direction = sys.argv[1]; seeds = [int(a) for a in sys.argv[2:]]
    src_db, tgt_db = R.DIRS[direction]
    sz, tz = R.load(src_db), R.load(tgt_db)
    half = np.array([R.h100('part18half_' + p) < 50 for p in sz['patient']])
    _, dev, _ = R.splits(tz, -1)
    x, rp, bc = tz['x'][dev], tz['r_peaks'][dev], tz['beat_cls'][dev]
    gold = EM.gold_presence_on([r[r >= 0] for r in rp], rp, bc)[:, :2]       # annotated presence on annotated beats
    for seed in seeds:
        S = EM.train_detector(sz['x'], sz['r_peaks'], seed * 100 + 1)
        Lf = EM.train_classifier(sz['x'], sz['r_peaks'], sz['beat_cls'], seed * 100 + 2)
        La = EM.train_classifier(sz['x'][half], sz['r_peaks'][half], sz['beat_cls'][half], seed * 100 + 3)
        Lb = EM.train_classifier(sz['x'][~half], sz['r_peaks'][~half], sz['beat_cls'][~half], seed * 100 + 4)
        pk = EM.detect(S, x)
        Pf = EM.presence(EM.classify(Lf, x, pk))[:, :2]
        Pa = EM.presence(EM.classify(La, x, pk))[:, :2]
        Pb = EM.presence(EM.classify(Lb, x, pk))[:, :2]
        out = []
        for k, nm in ((0, 'S'), (1, 'V')):
            r = corr(Pa[:, k], Pb[:, k])
            out.append('%s: split-half r %.3f SB %.3f | validity r(full, gold) %.3f' % (nm, r, sb(r), corr(Pf[:, k], gold[:, k])))
        print('%s seed %d (%d windows): %s' % (direction, seed, len(dev), ' || '.join(out)), flush=True)
    # Part 15 rehearsal credits on the same validation windows (labels; reference)
    rd = os.path.join(R.ROOT, 'ecg15', 'rehearsal')
    for seed in seeds:
        f = os.path.join(rd, 'ecg15_%s_seed%d.npz' % (direction, seed))
        if os.path.exists(f):
            z = np.load(f); y = z['y']
            a = lambda k: float((z[k][0, 0] == y).mean())
            print('   rehearsal %s seed %d: textbook credit %+.3f, matched %+.3f, annotation-trained %+.3f'
                  % (direction, seed, a('v01') - a('v00'), a('v01r') - a('v00'), a('v01r') - a('v01r_own')), flush=True)


if __name__ == '__main__':
    main()
