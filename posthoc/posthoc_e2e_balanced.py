"""POST HOC (2026-10-25): the annotated pipeline against the end-to-end model at matched objectives and operating points,
from the re-trained end-to-end runs of run_e2e_posthoc.py (artifacts/e2e_posthoc/<target>_s<seed>_g<g>.npz: class
probabilities of the plain model, which replicates Part 16, and of a class-balanced model) paired with the Part 12/13
pipeline files by recording index (labelled recordings only).
Decision rules compared, per direction (four lung transfers) and pooled, in macro recall, accuracy and recall of the
rarest class:
  e2e            the plain end-to-end model's argmax (replicates the frozen decisions)
  e2e-bal        the class-balanced end-to-end model's argmax
  e2e-prior      the plain model's probabilities divided by the FIT class shares, then argmax (Bayes rule for balanced
                 accuracy; the same prior correction is applied to the pipeline)
  pipeW3         the fully re-annotated pipeline's consumer, argmax (as in the paper)
  pipeW3-prior   the same consumer's probabilities with the same prior correction
  pipeW2, pipeW2-prior   findings re-annotated only
95% crossed bootstrap (patients x seeds); nothing selected: every rule and metric is printed.
  python posthoc/posthoc_e2e_balanced.py [B]
"""
import json
import os
import sys

import numpy as np

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
B = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
SEEDS = (42, 123, 456, 789, 1234)
LUNG = {'hf2spr': ('part12', 'crosspop', 'sprsound'), 'spr2hf': ('part12', 'crosspop', 'hflung'),
        'hf2icbhi': ('part13', 'mca', 'icbhi_rec'), 'spr2icbhi': ('part13', 'mca', 'icbhi_rec')}
RULES = ('e2e', 'e2e-bal', 'e2e-prior', 'pipeW3', 'pipeW3-prior', 'pipeW2', 'pipeW2-prior')
METRICS = ('macroR', 'acc', 'recRare')


def prior_argmax(p, prior):
    q = p / np.maximum(prior, 1e-6)[None, :]
    return q.argmax(1)


def load_direction(d):
    part, prefix, target = LUNG[d]
    files = []
    for s in SEEDS:
        for g in range(5):
            zp = np.load(os.path.join(R, 'artifacts', part, prefix, 'cf', '%s_%s_s%d_g%d_out.npz' % (prefix, d, s, g)))
            ze = np.load(os.path.join(R, 'artifacts', 'e2e_posthoc', '%s_s%d_g%d.npz' % (target, s, g)))
            zf = np.load(os.path.join(R, 'artifacts', 'part16', 'e2e16', 'cf', 'e2e16_%s_s%d_g%d.npz' % (target, s, g)))
            oS, oL = ([str(o) for o in zp['opts']],) * 2 if part == 'part12' else ([str(o) for o in zp['opts_S']], [str(o) for o in zp['opts_L']])
            pos = {int(k): n for n, k in enumerate(ze['idx'])}
            sel = np.array([pos[int(k)] for k in zp['idx']])
            assert np.array_equal(ze['y'][sel], zp['y']) and np.array_equal(zf['idx'], ze['idx'])
            keep = zp['y'] >= 0
            prior = ze['prior']
            P3 = zp['p00'][oS.index('1'), oL.index('1')]; P2 = zp['p00'][oS.index('src'), oL.index('1')]
            preds = {'e2e': ze['e2e_plain'][sel], 'e2e-bal': ze['e2e_bal'][sel], 'e2e-prior': prior_argmax(ze['p_plain'][sel], prior),
                     'pipeW3': P3.argmax(1), 'pipeW3-prior': prior_argmax(P3, prior), 'pipeW2': P2.argmax(1), 'pipeW2-prior': prior_argmax(P2, prior)}
            rep = float((zf['e2e'][sel] == preds['e2e']).mean())
            files.append((s, zp['y'][keep], {k: v[keep] for k, v in preds.items()}, zp['patient'][keep], rep))
    return files


def direction_stats(files, rng):
    pats = sorted(set(np.concatenate([f[3] for f in files]).tolist())); pid = {p: i for i, p in enumerate(pats)}
    P, F = len(pats), len(files); cs = np.array([SEEDS.index(f[0]) for f in files])
    N = np.zeros((F, P, 4)); H = np.zeros((len(RULES), F, P, 4))
    for fi, (s, y, preds, pat, _) in enumerate(files):
        ix = np.array([pid[p] for p in pat])
        np.add.at(N[fi], (ix, y), 1)
        for mi, m in enumerate(RULES):
            np.add.at(H[mi, fi], (ix, y), (preds[m] == y).astype(float))
    tot = N.sum((0, 1)); rare = int(np.argmin(np.where(tot > 0, tot, np.inf)))

    def stat(wp, ws):
        n = (N * wp[None, :, None]).sum(1); w = ws[cs]; w = w / w.sum()
        out = np.zeros((len(RULES), len(METRICS)))
        for mi in range(len(RULES)):
            h = (H[mi] * wp[None, :, None]).sum(1)
            with np.errstate(invalid='ignore', divide='ignore'):
                rec = np.where(n > 0, h / n, np.nan)
            macro = np.array([np.nanmean(r) for r in rec])
            acc = h.sum(1) / np.maximum(n.sum(1), 1e-9)
            rr = np.nan_to_num(rec[:, rare]); wr = w * (n[:, rare] > 0)
            out[mi] = [(macro * w).sum(), (acc * w).sum(), (rr * wr).sum() / max(wr.sum(), 1e-9)]
        return out
    p0 = stat(np.ones(P), np.ones(5)); dr = np.empty((B,) + p0.shape)
    for b in range(B):
        wp = np.bincount(rng.integers(P, size=P), minlength=P).astype(float); ws = np.bincount(rng.integers(5, size=5), minlength=5).astype(float)
        dr[b] = stat(wp, ws)
    return p0, dr, P, rare, float(np.mean([f[4] for f in files]))


def main():
    rng = np.random.default_rng(2026)
    per = {d: direction_stats(load_direction(d), rng) for d in LUNG}
    dirs = list(LUNG)
    print('replication of the frozen Part-16 decisions by the plain re-run (mean agreement per direction):', {d: round(per[d][4], 4) for d in dirs})
    print('rarest class per direction:', {d: per[d][3] for d in dirs})
    pooled0 = np.mean([per[d][0] for d in dirs], 0); pooledD = np.mean([per[d][1] for d in dirs], 0)
    res = {}
    for k, met in enumerate(METRICS):
        print('\n=== %s: pooled [95%%]; per direction %s' % (met, dirs))
        for mi, m in enumerate(RULES):
            print('   %-13s %.3f [%.3f, %.3f]   %s' % (m, pooled0[mi, k], np.percentile(pooledD[:, mi, k], 2.5), np.percentile(pooledD[:, mi, k], 97.5),
                                                      '  '.join('%.3f' % per[d][0][mi, k] for d in dirs)))
        print('   --- contrasts (pooled [95%]; one-sided p; per direction):')
        for a, b_ in (('pipeW3', 'e2e'), ('pipeW3', 'e2e-bal'), ('pipeW3', 'e2e-prior'), ('pipeW3-prior', 'e2e-prior'), ('pipeW3-prior', 'e2e-bal'),
                      ('pipeW2', 'e2e'), ('pipeW2-prior', 'e2e-prior'), ('e2e-bal', 'e2e'), ('e2e-prior', 'e2e'), ('pipeW3-prior', 'pipeW3'), ('pipeW2-prior', 'pipeW2')):
            ia, ib = RULES.index(a), RULES.index(b_)
            dd = pooledD[:, ia, k] - pooledD[:, ib, k]; d0 = pooled0[ia, k] - pooled0[ib, k]
            p = (1 + (dd <= 0).sum()) / (B + 1)
            perd = {d: float(per[d][0][ia, k] - per[d][0][ib, k]) for d in dirs}
            res['%s-%s|%s' % (a, b_, met)] = dict(T=float(d0), lo=float(np.percentile(dd, 2.5)), hi=float(np.percentile(dd, 97.5)), p=float(p), per_dir=perd)
            print('   %-13s minus %-9s %+.4f [%+.4f, %+.4f] p=%.4f %s  %s' % (a, b_, d0, res['%s-%s|%s' % (a, b_, met)]['lo'], res['%s-%s|%s' % (a, b_, met)]['hi'], p,
                                                                             'ALL>0' if all(v > 0 for v in perd.values()) else '     ', '  '.join('%+.3f' % v for v in perd.values())))
    json.dump(dict(B=B, results=res, replication={d: per[d][4] for d in dirs}), open(os.path.join(R, 'artifacts', 'posthoc_e2e_balanced.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
