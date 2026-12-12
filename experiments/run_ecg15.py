"""Part 15: consumer matching in a second clinical domain (ECG). Beat detector (segmentation) -> beat classifier
(labelling) -> consumer (multinomial logistic regression on [max P(S), max P(V), product]) -> 30-s window label (none,
supraventricular ectopy, ventricular ectopy, both). Two populations: MIT-BIH Arrhythmia (mitdb, 360 Hz, Boston, 1975-79)
and MIT-BIH Supraventricular Arrhythmia (svdb, 128 Hz, chosen for supraventricular ectopy). Frozen with Part 15 of
docs/PREREGISTRATION.md (hash in part15_gate.py).

Per (direction, seed, target outer group g): source detector and classifier trained on all source windows; target
detector and classifier at fractions 1/16 and 1 of FIT_g's patients (nested subsets, independent streams for the two
steps), each cross-fitted on FIT_g (5 patient folds). Every (S, L) pair, S and L in {src, 1/16, 1}, gets a consumer
fitted on FIT_g's window labels and its own cross-fitted presence (f0). Oracles, as Part 12: 10 = annotated beats with
L's probabilities; 01 = annotated classes on S's detected beats (binary presence; f0 held fixed); 11 = annotated presence;
01r / 10r = the same substitutions with the consumer refit on FIT_g's substituted presence, and 01r_own / 10r_own = those
refits read on the pair's own presence. Class probabilities at (src, src) for log-loss. End-to-end baseline: a 1-D CNN
trained on FIT_g's window labels only, read on OUT_g.

  python run_ecg15.py <direction> <seed> [...]                REHEARSAL: FIT -> target VAL patients
  PV3_TEST=1 python run_ecg15.py cf <direction> <seed> [...]  CROSS-FIT
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import hashlib
import math
import os
import sys
import time

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ecg import models as EM                                  # noqa: E402

ROOT = r'C:\Projects\PhaseChainV3'
DATA = os.path.join(ROOT, 'ecg')
OUT = os.path.join(ROOT, 'ecg15')
DIRS = {'mit2sv': ('mitdb', 'svdb'), 'sv2mit': ('svdb', 'mitdb')}
FRACS = (0.0625, 1.0)
OPTS = ('src', '0.0625', '1')
G_OUT, N_FOLDS = 5, 5
LR_C = 1.0
KEYS = ('v00', 'v10', 'v01', 'v11', 'v01r', 'v10r', 'v01r_own', 'v10r_own')
PKEYS = ('v00', 'v10', 'v01', 'v01r', 'v10r', 'v01r_own', 'v10r_own')


def h100(s):
    return int(hashlib.md5(s.encode()).hexdigest(), 16) % 100


def load(db):
    z = dict(np.load(os.path.join(DATA, 'ecg_%s.npz' % db)))
    return z


def splits(z, g):
    """target pools: VAL = patients with md5('part15val_<p>') mod 100 < 20 (decisions, rehearsal); the rest in 5 groups by
    md5('part15outer_<p>') mod 5. Returns FIT_g, DEV (VAL rows), OUT_g as row indices."""
    pat = z['patient']
    val = np.array([h100('part15val_' + p) < 20 for p in pat])
    grp = np.array([h100('part15outer_' + p) % G_OUT for p in pat])
    idx = np.arange(len(pat))
    if g < 0:
        return idx[~val], idx[val], idx[val]
    return idx[~val & (grp != g)], idx[val], idx[~val & (grp == g)]


def nested(patients, stream):
    u = np.array(sorted(set(patients.tolist())))
    np.random.default_rng(stream).shuffle(u)
    return {f: set(u[:max(1, math.ceil(f * len(u)))].tolist()) for f in FRACS}


def folds_of(patients, stream):
    u = np.array(sorted(set(patients.tolist())))
    np.random.default_rng(stream).shuffle(u)
    k = {p: i % N_FOLDS for i, p in enumerate(u)}
    return np.array([k[p] for p in patients])


def fit_lr(X, y):
    if len(np.unique(y)) < 2:
        c = int(np.bincount(y).argmax())

        class Const:
            classes_ = np.array([c]); constant = True

            def predict(self, X):
                return np.full(len(X), c)
        return Const()
    return LogisticRegression(C=LR_C, max_iter=5000).fit(X, y)


def proba(model, X, C=4):
    P = np.zeros((len(X), C), np.float32)
    if hasattr(model, 'constant'):
        P[:, int(model.classes_[0])] = 1.0
    else:
        P[:, model.classes_] = model.predict_proba(X)
    return P


def target_models(z, fit, seed, g, step):
    """cross-fitted outputs on FIT_g and final models, per fraction. step 'S' (detector) or 'L' (classifier).
    -> {frac: (fold_models [N_FOLDS], final_model)}; folds fixed per (seed, g)."""
    pats = z['patient'][fit]
    sub = nested(pats, (7001 if step == 'S' else 8001) + seed + 100 * g)
    folds = folds_of(pats, seed + 1000 * g)
    out, n_fallback = {}, 0
    for f in FRACS:
        fm = []
        for k in range(N_FOLDS):
            tr = fit[(folds != k) & np.isin(pats, list(sub[f]))]
            if len(tr) == 0:
                tr = fit[np.isin(pats, list(sub[f]))]; n_fallback += 1
            fm.append(train(z, tr, seed * 100 + (10 if step == 'S' else 50) + 10000 * g + k + int(f * 1000), step))
        final = train(z, fit[np.isin(pats, list(sub[f]))], seed * 100 + (10 if step == 'S' else 50) + 10000 * g + 9 + int(f * 1000), step)
        out[f] = (fm, final)
    return out, folds, sub, n_fallback


def train(z, rows, seed, step):
    if step == 'S':
        return EM.train_detector(z['x'][rows], z['r_peaks'][rows], seed)
    return EM.train_classifier(z['x'][rows], z['r_peaks'][rows], z['beat_cls'][rows], seed)


def peaks_of(z, rows, model):
    return EM.detect(model, z['x'][rows])


def run_one(src_models, tz, fit, evals, seed, g):
    S_src, L_src = src_models
    TS, folds, subA, fbA = target_models(tz, fit, seed, g, 'S')
    TL, _, subB, fbB = target_models(tz, fit, seed, g, 'L')
    x, rp, bc, y = tz['x'], tz['r_peaks'], tz['beat_cls'], tz['y']
    # cross-fitted peaks / probabilities on FIT_g for every option
    def cf_peaks(name):
        if name == 'src':
            return peaks_of(tz, fit, S_src)
        fm = TS[float(name)][0]; out = [None] * len(fit)
        for k in range(N_FOLDS):
            ix = np.flatnonzero(folds == k)
            for j, p in zip(ix, peaks_of(tz, fit[ix], fm[k])):
                out[j] = p
        return out

    def cf_probs(name, peak_lists):
        if name == 'src':
            return EM.classify(L_src, x[fit], peak_lists)
        fm = TL[float(name)][0]; out = [None] * len(fit)
        for k in range(N_FOLDS):
            ix = np.flatnonzero(folds == k)
            for j, p in zip(ix, EM.classify(fm[k], x[fit[ix]], [peak_lists[i] for i in ix])):
                out[j] = p
        return out
    ann_fit = [r[r >= 0] for r in rp[fit]]
    pk_fit = {s: cf_peaks(s) for s in OPTS}
    yf = y[fit]
    f0, refit, refit10 = {}, {}, {}
    for s in OPTS:
        refit[s] = fit_lr(EM.gold_presence_on(pk_fit[s], rp[fit], bc[fit]), yf)
        for l in OPTS:
            f0[s, l] = fit_lr(EM.presence(cf_probs(l, pk_fit[s])), yf)
    for l in OPTS:
        refit10[l] = fit_lr(EM.presence(cf_probs(l, ann_fit)), yf)
    e2e = EM.train_e2e(x[fit], yf, seed * 100 + 77 + 10000 * g)
    final_S = {'src': S_src, '0.0625': TS[FRACS[0]][1], '1': TS[FRACS[1]][1]}
    final_L = {'src': L_src, '0.0625': TL[FRACS[0]][1], '1': TL[FRACS[1]][1]}
    out = {}
    nO = len(OPTS)
    for name, ev in evals.items():
        n = len(ev)
        z = dict(idx=ev, patient=tz['patient'][ev], y=y[ev], opts=np.array(OPTS), n_fallback=np.array([fbA, fbB]),
                 n_sub=np.array([len(subA[f]) for f in FRACS] + [len(subB[f]) for f in FRACS]),
                 const=int(np.bincount(yf).argmax()), seg_f1=np.zeros(nO), beat_acc=np.zeros(nO))
        for k in KEYS:
            z[k] = np.zeros((nO, nO, n), np.int64)
        for k in PKEYS:
            z['pr_' + k] = np.zeros((n, 4), np.float32)
        ann = [r[r >= 0] for r in rp[ev]]
        X11 = EM.annotated_presence(bc[ev])
        pk = {s: peaks_of(tz, ev, final_S[s]) for s in OPTS}
        probs_ann = {l: EM.classify(final_L[l], x[ev], ann) for l in OPTS}
        gold_cls = np.concatenate([b[b >= 0] for b in bc[ev]])
        for j, l in enumerate(OPTS):
            pa = np.concatenate(probs_ann[l]) if len(probs_ann[l]) else np.zeros((0, 3))
            z['beat_acc'][j] = float((pa.argmax(-1) == gold_cls).mean()) if len(pa) else 0.0
        for i, s in enumerate(OPTS):
            z['seg_f1'][i] = EM.detection_f1(pk[s], rp[ev])
            X01 = EM.gold_presence_on(pk[s], rp[ev], bc[ev])
            for j, l in enumerate(OPTS):
                X00 = EM.presence(EM.classify(final_L[l], x[ev], pk[s])); X10 = EM.presence(probs_ann[l])
                c = f0[s, l]
                z['v00'][i, j] = c.predict(X00); z['v10'][i, j] = c.predict(X10); z['v01'][i, j] = c.predict(X01); z['v11'][i, j] = c.predict(X11)
                z['v01r'][i, j] = refit[s].predict(X01); z['v01r_own'][i, j] = refit[s].predict(X00)
                z['v10r'][i, j] = refit10[l].predict(X10); z['v10r_own'][i, j] = refit10[l].predict(X00)
                if i == 0 and j == 0:
                    for k, (mdl, X) in dict(v00=(c, X00), v10=(c, X10), v01=(c, X01), v01r=(refit[s], X01), v10r=(refit10[l], X10),
                                            v01r_own=(refit[s], X00), v10r_own=(refit10[l], X00)).items():
                        z['pr_' + k] = proba(mdl, X)
        z['e2e'] = EM.predict_e2e(e2e, x[ev])
        out[name] = z
    return out


def summary(z, direction, seed, tag):
    y = z['y']; acc = lambda v: (v == y).mean()
    a0 = acc(z['v00'][0, 0])
    return ('%s seed %d %s: majority %.3f; det F1 %s; beat acc %s; corners src/src %.3f, src/L1 %.3f, S1/src %.3f, S1/L1 %.3f; '
            'fixed credit seg %+.3f lab %+.3f; matched seg %+.3f lab %+.3f; perf lab %+.3f; matched-training gain %+.3f; e2e %.3f; fallbacks %s'
            % (direction, seed, tag, (y == z['const']).mean(), ' '.join('%.2f' % v for v in z['seg_f1']), ' '.join('%.2f' % v for v in z['beat_acc']),
               a0, acc(z['v00'][0, 2]), acc(z['v00'][2, 0]), acc(z['v00'][2, 2]), acc(z['v10'][0, 0]) - a0, acc(z['v01'][0, 0]) - a0,
               acc(z['v10r'][0, 0]) - a0, acc(z['v01r'][0, 0]) - a0, acc(z['v01r'][0, 0]) - acc(z['v01r_own'][0, 0]),
               a0 - acc(z['v01r_own'][0, 0]), acc(z['e2e']), z['n_fallback'].tolist()))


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
            raise SystemExit('cf mode requires PV3_TEST=1 (and the Part-15 freeze)')
        import part15_gate as GATE
        CONST = GATE.freeze_gate()
        assert seeds == CONST['run_seeds'][direction], 'seeds differ from the frozen list'
    src_db, tgt_db = DIRS[direction]
    sz, tz = load(src_db), load(tgt_db)
    allsrc = np.arange(len(sz['y']))
    cache = {}

    def src_models(seed):
        if seed not in cache:
            cache[seed] = (EM.train_detector(sz['x'], sz['r_peaks'], seed * 100 + 1),
                           EM.train_classifier(sz['x'], sz['r_peaks'], sz['beat_cls'], seed * 100 + 2))
        return cache[seed]
    if mode == 'rehearsal':
        od = os.path.join(OUT, 'rehearsal'); os.makedirs(od, exist_ok=True)
        fit, dev, _ = splits(tz, -1)
        for seed in seeds:
            t0 = time.time()
            z = run_one(src_models(seed), tz, fit, {'val': dev}, seed, 0)['val']
            np.savez_compressed(os.path.join(od, 'ecg15_%s_seed%d.npz' % (direction, seed)), **z)
            print(summary(z, direction, seed, '[%.0fs] VALIDATION' % (time.time() - t0)), flush=True)
        print('ECG15_DONE REHEARSAL', direction, flush=True)
        return
    import run_alloc as RA
    crashfix = os.environ.get('PV3_CRASHFIX') == '1'
    od = os.path.join(OUT, 'cf'); os.makedirs(od, exist_ok=True)
    if os.path.exists(os.path.join(od, 'SCORED.marker')):
        raise SystemExit('refused: outcomes were already scored')
    h = GATE.part15_hash()
    RA.start_marker(od, 'ecg15_' + direction, seeds, crashfix)
    open(os.path.join(od, 'STARTED_ecg15_' + direction), 'a').write('part15_hash %s\n' % h)
    for seed in seeds:
        for g in range(G_OUT):
            fo = os.path.join(od, 'ecg15_%s_s%d_g%d_out.npz' % (direction, seed, g)); fd = fo.replace('_out.npz', '_dev.npz')
            if os.path.exists(fo) and not crashfix:
                raise SystemExit('refused: %s exists (outcomes are read once)' % fo)
            if os.path.exists(fo) and crashfix:
                try:
                    if str(np.load(fo)['part15_hash']) == h and str(np.load(fd)['part15_hash']) == h:
                        continue
                except Exception:   # noqa: BLE001
                    pass
            t0 = time.time()
            fit, dev, outg = splits(tz, g)
            zz = run_one(src_models(seed), tz, fit, {'dev': dev, 'out': outg}, seed, g)
            RA.save_atomic(fd, **zz['dev'], part15_hash=h); RA.save_atomic(fo, **zz['out'], part15_hash=h)
            print('%s seed %d group %d done [%.0fs] (outcomes saved, not printed)' % (direction, seed, g, time.time() - t0), flush=True)
    print('ECG15_DONE CF', direction, flush=True)
    del allsrc


if __name__ == '__main__':
    main()
