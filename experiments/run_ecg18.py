"""Part 18: matching one link up. Part 17 found that at a weakened beat detector the matched credit of the findings step
(perfect beat labels on the detected beats) was large while re-annotating the step by real retraining bought nothing,
and explained it by a mismatch: the retrained classifier (L_1, trained on annotated beats) reads RR features from the
weak detector's sparse beats, which it never saw in training. Part 18 asks whether a classifier trained on the beats the
weak detector actually finds (L_m: Part 17's kept beats on the training patients, each given the AAMI class of the
annotated beat within 150 ms, else normal) realizes what L_1 could not, and whether that is more than dropping the RR
features (control L_1nr: L_1 trained and read with the RR vector zeroed).

Per (direction, seed, target outer group g), Part 15's data, splits, seeds and folds: source detector S_src and classifier
L_src on all source windows; weak detectors from Part 17 (S_src's beats kept iff md5('part17weak_<row>_<sample>') mod 100
< KEEP) at KEEPS; classifier arms at each weak state: src (L_src), 1 (annotated beats of FIT_g, cross-fitted by Part 15's
folds, seeds identical to Part 15's fraction-1 classifier), m (kept beats of FIT_g with matched classes, cross-fitted),
1nr (as 1 with RR zeroed in training and reading). Every (weak state, arm) pair gets its own consumer f0 (logistic
regression on the pair's cross-fitted presence on FIT_g); the matched credit of findings at each weak state as Part 17
(consumer refit on annotated classes of the kept beats). Saved per evaluation row: v00 and probabilities per (keep, arm),
v01r and probabilities per keep, v01r_own (that refit read on the src pair's presence), beat-level accuracy of each arm on
the kept beats.

  python run_ecg18.py <direction> <seed> [...]                REHEARSAL: FIT -> target VAL patients
  PV3_TEST=1 python run_ecg18.py cf <direction> <seed> [...]  CROSS-FIT (frozen)
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import contextlib
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import run_ecg15 as R                                         # noqa: E402  (Part 15's frozen pipeline and splits)
import run_ecg17 as R17                                       # noqa: E402  (Part 17's frozen weak detector)
from ecg import models as EM                                  # noqa: E402

ROOT = R.ROOT
OUT = os.path.join(ROOT, 'ecg18')
DIRS = R.DIRS
KEEPS = (20, 50)
ARMS = ('src', '1', 'm', '1nr')


def match_classes(pk, rp, bc):
    """class of the annotated beat within 150 ms of each detected beat, else 0 (normal); as gold_presence_on"""
    rp, bc = rp[rp >= 0], bc[: (rp >= 0).sum()]
    out = np.zeros(len(pk), np.int64)
    for i, p in enumerate(pk):
        if len(rp):
            j = int(np.argmin(np.abs(rp - p)))
            if abs(int(rp[j]) - int(p)) <= EM.TOL:
                out[i] = int(bc[j])
    return out


@contextlib.contextmanager
def zero_rr():
    """the 1nr arm: RR features replaced by zeros (entered at call time, for training and for reading)"""
    orig = EM.rr_features
    EM.rr_features = lambda peaks, T: np.zeros((len(peaks), 5), np.float32)
    try:
        yield
    finally:
        EM.rr_features = orig


def fold_models(train_fn, folds):
    """train_fn(train_index_in_fit, k) -> model, for k in folds and k = N_FOLDS (the final model on all of FIT)"""
    return [train_fn(np.flatnonzero(folds != k), k) for k in range(R.N_FOLDS)], train_fn(np.arange(len(folds)), R.N_FOLDS)


def cf_read(fms, read_fn, folds):
    """read_fn(model, index_in_fit) -> per-row outputs for those rows; cross-fitted outputs for every FIT row"""
    out = [None] * len(folds)
    for k, m in enumerate(fms):
        ho = np.flatnonzero(folds == k)
        for j, p in zip(ho, read_fn(m, ho)):
            out[j] = p
    return out


def run_one(src_models, tz, fit, evals, seed, g):
    S_src, L_src = src_models
    x, rp, bc, y = tz['x'], tz['r_peaks'], tz['beat_cls'], tz['y']
    folds = R.folds_of(tz['patient'][fit], seed + 1000 * g)
    yf = y[fit]
    pk_src_fit = EM.detect(S_src, x[fit])
    salt = lambda k: 9 if k == R.N_FOLDS else k
    seed_1 = lambda k: seed * 100 + 50 + 10000 * g + salt(k) + 1000          # Part 15's fraction-1 classifier seeds
    seed_m = lambda k, keep: seed * 100 + 60 + 10000 * g + salt(k) + 10 * keep
    seed_nr = lambda k: seed * 100 + 70 + 10000 * g + salt(k)

    def train_1(tr, k):
        return EM.train_classifier(x[fit[tr]], rp[fit[tr]], bc[fit[tr]], seed_1(k))

    def train_nr(tr, k):
        with zero_rr():
            return EM.train_classifier(x[fit[tr]], rp[fit[tr]], bc[fit[tr]], seed_nr(k))

    weak_fit = {keep: R17.drop(pk_src_fit, fit, keep) for keep in KEEPS}
    cls_fit = {keep: [match_classes(p, rp[r], bc[r]) for p, r in zip(weak_fit[keep], fit)] for keep in KEEPS}
    fm_1, fin_1 = fold_models(train_1, folds)
    fm_nr, fin_nr = fold_models(train_nr, folds)
    final, f0, refit = {}, {}, {}
    for keep in KEEPS:
        wf = weak_fit[keep]

        def read(m, ho, wf=wf):
            return EM.classify(m, x[fit[ho]], [wf[i] for i in ho])

        def read_nr(m, ho, wf=wf):
            with zero_rr():
                return EM.classify(m, x[fit[ho]], [wf[i] for i in ho])

        def train_m(tr, k, keep=keep, wf=wf):
            return EM.train_classifier(x[fit[tr]], [wf[i] for i in tr], [cls_fit[keep][i] for i in tr], seed_m(k, keep))

        fm_m, fin_m = fold_models(train_m, folds)
        cf = {'src': EM.classify(L_src, x[fit], wf), '1': cf_read(fm_1, read, folds), 'm': cf_read(fm_m, read, folds), '1nr': cf_read(fm_nr, read_nr, folds)}
        final[keep] = {'src': L_src, '1': fin_1, 'm': fin_m, '1nr': fin_nr}
        for arm in ARMS:
            f0[keep, arm] = R.fit_lr(EM.presence(cf[arm]), yf)
        refit[keep] = R.fit_lr(EM.gold_presence_on(wf, rp[fit], bc[fit]), yf)
        del fm_m
    out = {}
    for name, ev in evals.items():
        n = len(ev)
        z = dict(idx=ev, patient=tz['patient'][ev], y=y[ev], keeps=np.array(KEEPS), arms=np.array(ARMS),
                 const=int(np.bincount(yf).argmax()), n_beats=np.zeros(len(KEEPS)), beat_acc=np.zeros((len(KEEPS), len(ARMS))),
                 v00=np.zeros((len(KEEPS), len(ARMS), n), np.int64), pr_v00=np.zeros((len(KEEPS), len(ARMS), n, 4), np.float32),
                 v01r=np.zeros((len(KEEPS), n), np.int64), pr_v01r=np.zeros((len(KEEPS), n, 4), np.float32),
                 v01r_own=np.zeros((len(KEEPS), n), np.int64))
        pk_src_ev = EM.detect(S_src, x[ev])
        for i, keep in enumerate(KEEPS):
            wk = R17.drop(pk_src_ev, ev, keep)
            gc = np.concatenate([match_classes(p, rp[r], bc[r]) for p, r in zip(wk, ev)])
            z['n_beats'][i] = float(np.mean([len(p) for p in wk]))
            X01 = EM.gold_presence_on(wk, rp[ev], bc[ev])
            z['v01r'][i] = refit[keep].predict(X01); z['pr_v01r'][i] = R.proba(refit[keep], X01)
            for j, arm in enumerate(ARMS):
                if arm == '1nr':
                    with zero_rr():
                        probs = EM.classify(final[keep][arm], x[ev], wk)
                else:
                    probs = EM.classify(final[keep][arm], x[ev], wk)
                X00 = EM.presence(probs)
                c = f0[keep, arm]
                z['v00'][i, j] = c.predict(X00); z['pr_v00'][i, j] = R.proba(c, X00)
                pa = np.concatenate(probs) if len(probs) else np.zeros((0, 3))
                z['beat_acc'][i, j] = float((pa.argmax(-1) == gc).mean()) if len(pa) else 0.0
                if arm == 'src':
                    z['v01r_own'][i] = refit[keep].predict(X00)
        out[name] = z
    return out


def ll(y, P):
    return float(np.mean(np.log(np.clip(P[np.arange(len(y)), y], 1e-7, 1))))


def summary(z, direction, seed, tag):
    y = z['y']; acc = lambda v: float((v == y).mean())
    lines = ['%s seed %d %s (%d windows)' % (direction, seed, tag, len(y))]
    for i, keep in enumerate(z['keeps']):
        a = {str(arm): acc(z['v00'][i, j]) for j, arm in enumerate(z['arms'])}
        ds = acc(z['v01r'][i]) - a['src']
        share = lambda v: 100 * v / ds if ds else 0.0
        lines.append('  keep %2d (%.1f beats/window): acc src %.3f | 1 %.3f | m %.3f | 1nr %.3f || matched D* findings %+.3f; realized by 1 %+.3f (%.0f%%), '
                     'by m %+.3f (%.0f%%), by 1nr %+.3f (%.0f%%) || beat acc src/1/m/1nr %s || loglik 1 %.3f m %.3f 1nr %.3f'
                     % (keep, z['n_beats'][i], a['src'], a['1'], a['m'], a['1nr'], ds, a['1'] - a['src'], share(a['1'] - a['src']),
                        a['m'] - a['src'], share(a['m'] - a['src']), a['1nr'] - a['src'], share(a['1nr'] - a['src']),
                        ' '.join('%.2f' % b for b in z['beat_acc'][i]), ll(y, z['pr_v00'][i, 1]), ll(y, z['pr_v00'][i, 2]), ll(y, z['pr_v00'][i, 3])))
    return '\n'.join(lines)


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
            raise SystemExit('cf mode requires PV3_TEST=1 (and the Part-18 freeze)')
        import part18_gate as GATE
        CONST = GATE.freeze_gate()
        assert seeds == CONST['run_seeds'][direction], 'seeds differ from the frozen list'
        assert tuple(int(k) for k in CONST['keeps']) == KEEPS, 'keep rates differ from the frozen list'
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
            z = run_one(src_models(seed), tz, fit, {'val': dev}, seed, 0)['val']
            np.savez_compressed(os.path.join(od, 'ecg18_%s_seed%d.npz' % (direction, seed)), **z)
            print(summary(z, direction, seed, '[%.0fs] VALIDATION' % (time.time() - t0)), flush=True)
        print('ECG18_DONE REHEARSAL', direction, flush=True)
        return
    import run_alloc as RA
    crashfix = os.environ.get('PV3_CRASHFIX') == '1'
    od = os.path.join(OUT, 'cf'); os.makedirs(od, exist_ok=True)
    if os.path.exists(os.path.join(od, 'SCORED.marker')):
        raise SystemExit('refused: outcomes were already scored')
    h = GATE.part18_hash()
    RA.start_marker(od, 'ecg18_' + direction, seeds, crashfix)
    open(os.path.join(od, 'STARTED_ecg18_' + direction), 'a').write('part18_hash %s\n' % h)
    for seed in seeds:
        for g in range(R.G_OUT):
            fo = os.path.join(od, 'ecg18_%s_s%d_g%d_out.npz' % (direction, seed, g)); fd = fo.replace('_out.npz', '_dev.npz')
            if os.path.exists(fo) and not crashfix:
                raise SystemExit('refused: %s exists (outcomes are read once)' % fo)
            if os.path.exists(fo) and crashfix:
                try:
                    if str(np.load(fo)['part18_hash']) == h and str(np.load(fd)['part18_hash']) == h:
                        continue
                except Exception:   # noqa: BLE001
                    pass
            t0 = time.time()
            fit, dev, outg = R.splits(tz, g)
            zz = run_one(src_models(seed), tz, fit, {'dev': dev, 'out': outg}, seed, g)
            RA.save_atomic(fd, **zz['dev'], part18_hash=h); RA.save_atomic(fo, **zz['out'], part18_hash=h)
            print('%s seed %d group %d done [%.0fs] (outcomes saved, not printed)' % (direction, seed, g, time.time() - t0), flush=True)
    print('ECG18_DONE CF', direction, flush=True)


if __name__ == '__main__':
    main()
