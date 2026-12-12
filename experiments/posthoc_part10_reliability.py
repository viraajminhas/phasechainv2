"""POST HOC readings on Part 10's saved outcomes (after the single read; readings, not tests):
(1) Reliability of the per-state best step across training seeds: split the seeds into two halves at random; in each
    (group, state) take the sign of the seed-mean realized gain difference (seg minus lab) in each half; report the share
    of agreeing signs against the chance agreement implied by the two halves' labelling-best shares (p1 p2 + (1-p1)(1-p2)),
    averaged over 200 random splits. Agreement near chance means the per-state best step is seed noise, so no rule
    decided per state can beat a constant on these pipelines.
(2) Substitution order: the two textbook sequential ceiling analyses (pipeline order: seg credit M10 - M00, lab credit
    M11 - M10; reverse order: lab credit M01 - M00, seg credit M11 - M01) against the Shapley average, decided on the
    development file and scored on the outcome file as Part 10 did; share of decisions on which the orders disagree,
    the interaction M11 - M10 - M01 + M00, and each rule's mean realized gain (accuracy and Brier).
  python posthoc_part10_reliability.py <alloc_cf_dir>
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import glob
import os
import re
import sys

import numpy as np

import part10_rules as PR


def main():
    cf = sys.argv[1]
    rng = np.random.default_rng(0)
    for ds in ('sprsound', 'hflung'):
        fs = sorted(glob.glob(os.path.join(cf, 'alloc_cf_%s_s*_g*_out.npz' % ds)))
        D = {}                                   # (seed, g) -> dict(state -> (gs_mean, gl_mean)) on outcomes, accuracy
        order_stats = {'disagree': [], 'inter_acc': [], 'inter_brier': []}
        gains = {cur: {r: [] for r in ('shapley', 'pipeline', 'reverse', 'ALab', 'hind')} for cur in ('acc', 'brier')}
        for fo in fs:
            m = re.search(r'_s(\d+)_g(\d+)_out', fo); seed, g = int(m.group(1)), int(m.group(2))
            zo = dict(np.load(fo)); zd = dict(np.load(fo.replace('_out.npz', '_dev.npz')))
            real, _ = PR.realized(zo, np.ones(len(zo['y']), bool), 'acc')
            D[seed, g] = {st: (gs.mean(), gl.mean()) for st, (gs, gl) in real.items()}
            okd = PR.scored(zd)
            for cur in ('acc', 'brier'):
                s = {k: PR.score(zd, k, cur)[..., okd].mean(-1) for k in ('00', '10', '01', '11')}
                realc, _ = PR.realized(zo, np.ones(len(zo['y']), bool), cur)
                for ia in range(4):
                    for ib in range(4):
                        shap = 'seg' if s['10'][ia, ib] > s['01'][ia, ib] else 'lab'
                        pipe = 'seg' if (s['10'][ia, ib] - s['00'][ia, ib]) > (s['11'][ia, ib] - s['10'][ia, ib]) else 'lab'
                        rev = 'seg' if (s['11'][ia, ib] - s['01'][ia, ib]) > (s['01'][ia, ib] - s['00'][ia, ib]) else 'lab'
                        gs, gl = realc[ia, ib]; gs, gl = gs.mean(), gl.mean()
                        pick = lambda r: gs if r == 'seg' else gl
                        gains[cur]['shapley'].append(pick(shap)); gains[cur]['pipeline'].append(pick(pipe)); gains[cur]['reverse'].append(pick(rev))
                        gains[cur]['ALab'].append(gl); gains[cur]['hind'].append(max(gs, gl))
                        inter = s['11'][ia, ib] - s['10'][ia, ib] - s['01'][ia, ib] + s['00'][ia, ib]
                        if cur == 'acc':
                            order_stats['disagree'].append(pipe != rev); order_stats['inter_acc'].append(inter)
                        else:
                            order_stats['inter_brier'].append(inter)
        seeds = sorted({k[0] for k in D}); groups = sorted({k[1] for k in D})
        agree, chance = [], []
        for _ in range(200):
            perm = rng.permutation(seeds); h1, h2 = perm[:len(seeds) // 2], perm[len(seeds) // 2:]
            a, p1, p2 = [], [], []
            for g in groups:
                for st in D[seeds[0], g]:
                    d1 = np.mean([D[s, g][st][0] - D[s, g][st][1] for s in h1]); d2 = np.mean([D[s, g][st][0] - D[s, g][st][1] for s in h2])
                    a.append((d1 > 0) == (d2 > 0)); p1.append(d1 <= 0); p2.append(d2 <= 0)
            agree.append(np.mean(a)); q1, q2 = np.mean(p1), np.mean(p2); chance.append(q1 * q2 + (1 - q1) * (1 - q2))
        print('%s: %d seeds, split-half agreement of the per-state best step %.3f (chance %.3f); excess %.3f' % (
            ds, len(seeds), np.mean(agree), np.mean(chance), np.mean(agree) - np.mean(chance)))
        print('   substitution orders disagree in %.0f%% of decisions; interaction M11-M10-M01+M00 mean %+.4f acc, %+.4f Brier (positive in %.0f%% of decisions)' % (
            100 * np.mean(order_stats['disagree']), np.mean(order_stats['inter_acc']), np.mean(order_stats['inter_brier']),
            100 * np.mean(np.array(order_stats['inter_acc']) > 0)))
        for cur in ('acc', 'brier'):
            print('   %s realized gain per doubling: ' % cur + ', '.join('%s %+.4f' % (r, np.mean(v)) for r, v in gains[cur].items()))


if __name__ == '__main__':
    main()
