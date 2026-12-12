"""POST HOC reading on Part 10's saved outcomes (after the single read; development of a candidate Part-12 rule, not a
test): does weighting the ceiling credit by each step's local attainability rate track realized gains better than the
credit alone?

Rules decided on each (seed, group) development file, scored on the matching outcome file, exactly as Part 10 did:
  blame   ceiling analysis with the state's (cross-fitted) composer: seg if O_seg > O_lab (O = oracle jump on dev)
  AC      attainable credit: seg if O_seg * A_seg > O_lab * A_lab, where A_k = (local gain of step k in its last
          doubling) / (local gap before that doubling); at the smallest fraction of either step (no history) AC = blame
  BD      backward difference of record accuracy on dev: the step whose last doubling raised dev accuracy more
  L1, L4, DRG (pilot), ALab (constant), hindsight (best realized action; not a rule)
Output: mean realized accuracy gain per doubling of each rule's choice over all decision states, per arena, and the
share of states where the hindsight-best step is segmentation.
  python posthoc_attainable_credit.py <alloc_cf_dir>
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import glob
import os
import re
import sys

import numpy as np

import part10_rules as PR

IGN = -100


def local_metrics(z, sel):
    es, el = PR.local_L1(z, sel)            # errors per fraction index
    return 1 - es, 1 - el                   # F1 of S per ia, unit accuracy of L per ib


def main():
    cf = sys.argv[1]
    for ds in ('sprsound', 'hflung'):
        fs = sorted(glob.glob(os.path.join(cf, 'alloc_cf_%s_s*_g*_dev.npz' % ds)))
        gains = {r: [] for r in ('blame', 'AC', 'BD', 'L1', 'L4', 'DRG', 'ALab', 'hind')}
        agree = {r: [] for r in ('blame', 'AC', 'BD', 'L4', 'DRG')}
        flips = []
        for fd in fs:
            m = re.search(r'_s(\d+)_g(\d+)_dev', fd); seed, g = int(m.group(1)), int(m.group(2))
            zd = dict(np.load(fd)); zo = dict(np.load(fd.replace('_dev.npz', '_out.npz')))
            sel = np.ones(len(zd['y']), bool)
            dec = PR.decisions(zd, sel, 'acc', n_boot=0, seed=seed, parity=seed % 2)
            real, ok = PR.realized(zo, np.ones(len(zo['y']), bool), 'acc')
            Os, Ol = PR.oracle_jumps(zd, sel, 'acc')
            f1, la = local_metrics(zd, sel)
            okd = PR.scored(zd); sc = PR.score(zd, '00', 'acc')
            for (ia, ib), r in dec.items():
                # attainable credit
                if ia >= 1 and ib >= 1:
                    As = (f1[ia] - f1[ia - 1]) / max(1 - f1[ia - 1], 1e-9)
                    Al = (la[ib] - la[ib - 1]) / max(1 - la[ib - 1], 1e-9)
                    ac = 'seg' if Os[ia, ib] * As > Ol[ia, ib] * Al else 'lab'
                    bs = sc[ia, ib][okd].mean() - sc[ia - 1, ib][okd].mean()
                    bl = sc[ia, ib][okd].mean() - sc[ia, ib - 1][okd].mean()
                    bd = 'seg' if bs > bl else 'lab'
                else:
                    ac = r['blame']; bd = r['blame']
                r['AC'] = ac; r['BD'] = bd
                gs, gl = real[ia, ib]
                hind = 'seg' if gs.mean() > gl.mean() else 'lab'
                flips.append(hind == 'seg')
                for rule in gains:
                    choice = hind if rule == 'hind' else r[rule]
                    gains[rule].append((gs if choice == 'seg' else gl).mean())
                for rule in agree:
                    agree[rule].append(r[rule] == hind)
        print('%s: %d files, %d decisions; hindsight-best step is segmentation in %.0f%% of states' % (
            ds, len(fs), len(flips), 100 * np.mean(flips)))
        for rule in gains:
            line = '  %-6s mean realized acc gain per doubling %+.4f' % (rule, np.mean(gains[rule]))
            if rule in agree:
                line += ' | agrees with hindsight %.0f%%' % (100 * np.mean(agree[rule]))
            print(line)


if __name__ == '__main__':
    main()


def clinical():
    """second reading: realized gains under clinical objectives (abnormal-record recall; macro recall) instead of accuracy."""
    cf = sys.argv[1]
    for ds in ('sprsound', 'hflung'):
        fs = sorted(glob.glob(os.path.join(cf, 'alloc_cf_%s_s*_g*_out.npz' % ds)))
        for name in ('abnormal recall', 'macro recall'):
            flips, gseg, glab = [], [], []
            for fo in fs:
                zo = dict(np.load(fo)); ok = PR.scored(zo); y = zo['y'][ok]; v = zo['v00'][:, :, ok]
                K = int(y.max()) + 1
                def metric(pred):
                    if name == 'abnormal recall':
                        m = y != 0
                        return (pred[m] == y[m]).mean() if m.any() else np.nan
                    return np.mean([(pred[y == c] == c).mean() for c in range(K) if (y == c).any()])
                for ia in range(4):
                    for ib in range(4):
                        base = metric(v[ia, ib]); gs = metric(v[ia + 1, ib]) - base; gl = metric(v[ia, ib + 1]) - base
                        flips.append(gs > gl); gseg.append(gs); glab.append(gl)
            print('%s, %s: hindsight-best is segmentation in %.0f%% of states; mean gain seg %+.4f, lab %+.4f, hindsight %+.4f'
                  % (ds, name, 100 * np.mean(flips), np.mean(gseg), np.mean(glab), np.mean(np.maximum(gseg, glab))))


if __name__ == '__main__' and len(sys.argv) > 2 and sys.argv[2] == 'clinical':
    clinical()
