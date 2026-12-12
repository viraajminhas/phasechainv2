"""DEVELOPMENT evaluation of the evidence ladder by patient-grouped 5-fold cross-validation
over the TRAINING POOL (fit + validation). The test split is never read.

usage: python run_ladder.py <dataset> <backbone> <seed> [arms...]
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import json
import os
import sys
import time

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pv3.data import Data, ROOT, FIT, VAL                     # noqa: E402
from pv3.outputs import Outputs                               # noqa: E402
from pv3.clf import patient_folds                             # noqa: E402
from pv3 import verifier as V                                 # noqa: E402
from pv3.metrics import auroc, patient_groups, cluster_boot, ci  # noqa: E402

STEPS = ['quality', 'segment', 'finding', 'diagnosis']


def blind_feats(data, o, idx_t):
    """Audio-blind floor inputs: functions of the PREDICTED LABELS only."""
    nf, nd = data.cfg['n_find'], data.cfg['n_diag']
    oh = lambda x, n: torch.nn.functional.one_hot(x, n).float()
    valid = data.find_valid[idx_t].float()
    fh = oh(o.fhat[idx_t], nf) * valid[..., None]
    hist = fh.sum(1) / valid.sum(1, keepdim=True).clamp(min=1)
    rec3 = torch.cat([hist, valid.sum(1, keepdim=True) / 10.0], 1)
    cyc = torch.cat([fh, hist[:, None, :].expand(-1, fh.shape[1], -1)], -1)
    return oh(o.qhat[idx_t], 2), rec3, cyc, oh(o.dhat[idx_t], nd)


def lr_fit_score(xtr, ytr, xte):
    if ytr.min() == ytr.max():
        return np.zeros(len(xte))
    m = LogisticRegression(max_iter=2000, C=1.0).fit(xtr, ytr)
    return m.decision_function(xte)


def main():
    ds, backbone, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
    arms = sys.argv[4:] or ['Z', 'ZW', 'placebo', 'geom']
    t0 = time.time()
    data = Data(ds, backbone)
    o = Outputs(data, seed)
    dev = data.dev
    pool = np.concatenate([data.idx(FIT), data.idx(VAL)])
    folds = patient_folds(data.patient[pool], 5, 7000 + seed)
    G = data.cfg['max_gt']
    pt = torch.as_tensor(pool, device=dev)
    y = o.y[pt].cpu().numpy(); dfd = o.defd[pt].cpu().numpy()
    cv = data.find_valid[pt].cpu().numpy(); cok = o.cyc_ok[pt].cpu().numpy()

    S = {}                                  # name -> [n_pool, 4] recording-level scores
    C = {}                                  # name -> [n_pool, G] per-cycle scores
    for nm, sc in list(o.base.items()) + list(o.free.items()):
        S[nm] = sc[pt].cpu().numpy()
    for nm, sc in o.base_cyc.items():
        C[nm] = sc[pt].cpu().numpy()

    # audio-blind floor
    b1, b3, bc, b4 = [x.cpu().numpy() for x in blind_feats(data, o, pt)]
    S['blind'] = np.full((len(pool), 4), np.nan); C['blind'] = np.full((len(pool), G), np.nan)
    for k in range(5):
        tr, te = folds != k, folds == k
        S['blind'][te, 0] = lr_fit_score(b1[tr], y[tr, 0], b1[te])
        m3 = dfd[:, 2]
        S['blind'][te, 2] = lr_fit_score(b3[tr & m3], y[tr & m3, 2], b3[te])
        m4 = dfd[:, 3]
        S['blind'][te, 3] = lr_fit_score(b4[tr & m4], y[tr & m4, 3], b4[te])
        xtr = bc[tr][cv[tr]]; ytr = cok[tr][cv[tr]]
        sc = np.full((te.sum(), G), np.nan); sc[cv[te]] = lr_fit_score(xtr, ytr, bc[te][cv[te]])
        C['blind'][te] = sc

    for arm in arms:
        S[arm] = np.full((len(pool), 4), np.nan); C[arm] = np.full((len(pool), G), np.nan)
        for k in range(5):
            tr, te = pool[folds != k], pool[folds == k]
            fs = seed * 100 + k
            S[arm][folds == k, 1] = V.fit_score_seg(data, o, arm, tr, te, fs)
            if arm == 'geom':
                continue                                   # geometry arm exists for step 2 only
            S[arm][folds == k, 0] = V.fit_score_rec(data, o, 1, arm, tr, te, fs)
            c, r = V.fit_score_cyc(data, o, arm, tr, te, fs)
            C[arm][folds == k] = c; S[arm][folds == k, 2] = r
            S[arm][folds == k, 3] = V.fit_score_rec(data, o, 4, arm, tr, te, fs)
        print('arm %-8s done  [%.0fs]' % (arm, time.time() - t0), flush=True)
    S['blind'][:, 1] = S['Z'][:, 1] if 'Z' in S else np.nan   # the detector exposes only its output

    groups = patient_groups(data.patient[pool])
    names = [n for n in ('conf', 'mcd', 'ens', 'rarity', 'blind', 'Z', 'geom', 'ZW', 'placebo', 'sites', 'period') if n in S]
    print('\n%s/%s seed %d | training pool: %d recordings, %d patients | 5-fold patient-grouped CV'
          % (ds, backbone, seed, len(pool), len(groups)))
    print('step        n   err | ' + ' '.join('%7s' % n for n in names))
    res = {}
    for k, st in enumerate(STEPS):
        m = dfd[:, k]
        row = []
        for n in names:
            a = auroc(y[m, k], S[n][m, k]); res[(st, n)] = a
            row.append('   -   ' if a != a else '%7.3f' % a)
        print('%-9s %4d %5d | %s' % (st, m.sum(), int((~y[m, k]).sum()), ' '.join(row)))
    row = []
    for n in names:
        if n in C:
            a = auroc(cok[cv], C[n][cv]); res[('cycle', n)] = a
            row.append('%7.3f' % a)
        else:
            row.append('   -   ')
    print('%-9s %4d %5d | %s' % ('per-cycle', cv.sum(), int((~cok[cv]).sum()), ' '.join(row)))

    def diff(k, a, b, cyc=False):
        def fn(ix):
            if cyc:
                mm = cv[ix]
                return auroc(cok[ix][mm], C[a][ix][mm]) - auroc(cok[ix][mm], C[b][ix][mm])
            mm = dfd[ix, k]
            return auroc(y[ix][mm, k], S[a][ix][mm, k]) - auroc(y[ix][mm, k], S[b][ix][mm, k])
        pt_ = fn(np.arange(len(pool)))
        lo, hi = ci(cluster_boot(groups, fn, n_boot=500, seed=1))
        return pt_, lo, hi

    print('\npaired differences (patient-cluster bootstrap, 95% CI):')
    for k, st in enumerate(STEPS + ['per-cycle']):
        cyc = st == 'per-cycle'; kk = 2 if cyc else k
        pairs = [('Z', 'conf', 'repair'), ('ZW', 'Z', 'new evidence'), ('placebo', 'Z', 'placebo'),
                 ('ZW', 'blind', 'above blind floor'), ('conf', 'blind', 'confidence above floor')]
        if st == 'segment':
            pairs = [('ZW', 'Z', 'new evidence vs stats'), ('geom', 'Z', 'geometry beyond stats'), ('ZW', 'geom', 'audio beyond geometry'),
                     ('placebo', 'geom', 'placebo vs geometry'), ('ZW', 'placebo', 'ZW vs placebo'), ('period', 'conf', 'periodicity vs regularity')]
        if st == 'diagnosis':
            pairs += [('sites', 'conf', 'sites vs confidence'), ('ZW', 'ens', 'ZW vs ensemble')]
        for a, b, lab in pairs:
            src = C if cyc else S
            if a in src and b in src and np.isfinite(src[a][..., kk] if not cyc else src[a]).any():
                d, lo, hi = diff(kk, a, b, cyc)
                star = ' *' if (lo > 0 or hi < 0) else ''
                print('  %-9s %-24s %-7s - %-7s %+.3f [%+.3f, %+.3f]%s' % (st, lab, a, b, d, lo, hi, star))
    os.makedirs(os.path.join(ROOT, 'dev'), exist_ok=True)
    np.savez(os.path.join(ROOT, 'dev', f'ladder_{ds}_{backbone}_seed{seed}.npz'), pool=pool, y=y, dfd=dfd, cv=cv, cok=cok,
             **{'S_' + k: v for k, v in S.items()}, **{'C_' + k: v for k, v in C.items()})
    print('LADDER_DONE [%.0fs]' % (time.time() - t0), flush=True)


if __name__ == '__main__':
    main()
