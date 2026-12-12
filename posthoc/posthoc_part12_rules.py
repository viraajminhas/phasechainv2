"""POST HOC (after the Part 12 read; development evidence for Part 13, not a test): decision rules on Part 12's saved
dev/out files. At each state (i, j) of the 6 x 6 grid with a next level for both steps, each rule chooses a step on DEV_g;
the realized gain of the choice is read on OUT_g. Rules: fixed (textbook ceiling analysis, consumer fit on own output),
matched (consumer refit on the substituted input), perf (consumer fit on annotated input, read on both), pilot (the step
whose 1/16 retraining gained more on DEV; only at the transferred state), always-findings.
   python posthoc/posthoc_part12_rules.py <cf_dir>"""
import glob
import os
import re
import sys

import numpy as np

IGN = -100


def acc(z, k, i, j):
    ok = z['y'] != IGN
    return float((z[k][i, j][ok] == z['y'][ok]).mean())


def choose(zd, i, j, rule):
    a0 = acc(zd, 'v00', i, j)
    if rule == 'fixed':
        cs, cl = acc(zd, 'v10', i, j) - a0, acc(zd, 'v01', i, j) - a0
    elif rule == 'matched':
        cs, cl = acc(zd, 'v10r', i, j) - a0, acc(zd, 'v01r', i, j) - a0
    elif rule == 'perf':
        cs, cl = acc(zd, 'v10r', i, j) - acc(zd, 'v10r_own', i, j), acc(zd, 'v01r', i, j) - acc(zd, 'v01r_own', i, j)
    elif rule == 'lab':
        return 'lab'
    return 'seg' if cs > cl else 'lab'


def main():
    files = sorted(glob.glob(os.path.join(sys.argv[1], 'crosspop_*_s*_g*_out.npz')))
    rules = ('fixed', 'matched', 'perf', 'lab')
    res = {}
    for fo in files:
        d = re.search(r'crosspop_(\w+?)_s\d', os.path.basename(fo)).group(1)
        zo, zd = np.load(fo), np.load(fo.replace('_out.npz', '_dev.npz'))
        # transferred state: full re-annotation of the chosen step (as R3)
        go = {'seg': acc(zo, 'v00', 5, 0) - acc(zo, 'v00', 0, 0), 'lab': acc(zo, 'v00', 0, 5) - acc(zo, 'v00', 0, 0)}
        best = max(go, key=go.get)
        pil = 'lab' if (acc(zd, 'v00', 0, 1) - acc(zd, 'v00', 1, 0)) >= 0 else 'seg'
        for r in rules + ('pilot',):
            c = pil if r == 'pilot' else choose(zd, 0, 0, r)
            res.setdefault((d, 'transferred', r), []).append((go[c] - go['lab'], c == best, c == 'lab'))
        # doubling decisions at target states (i, j) in 1..4
        for i in range(1, 5):
            for j in range(1, 5):
                g2 = {'seg': acc(zo, 'v00', i + 1, j) - acc(zo, 'v00', i, j), 'lab': acc(zo, 'v00', i, j + 1) - acc(zo, 'v00', i, j)}
                b2 = max(g2, key=g2.get)
                for r in rules:
                    c = choose(zd, i, j, r)
                    res.setdefault((d, 'doubling', r), []).append((g2[c] - g2['lab'], c == b2, c == 'lab'))
                # source segmenter kept, labeller doubled vs target segmenter: skipped (not a doubling decision)
    print('%-8s %-12s %-8s %5s %10s %8s %8s' % ('dir', 'decision', 'rule', 'n', 'gain-vsLab', 'hit%', 'lab%'))
    for (d, kind, r), v in sorted(res.items()):
        v = np.array(v, float)
        print('%-8s %-12s %-8s %5d %+10.4f %8.1f %8.1f' % (d, kind, r, len(v), v[:, 0].mean(), 100 * v[:, 1].mean(), 100 * v[:, 2].mean()))


if __name__ == '__main__':
    main()
