"""Part 17: a positive control for the matched credit in ECG. Part 15's pipeline (beat detector -> beat classifier ->
consumer on [max P(S), max P(V), product] -> window label) and splits, with one added source state: a WEAK detector,
the source detector whose detected beats are kept only if md5('part17weak_<row>_<sample>') mod 100 < KEEP (fixed,
independent of the seed). At the weak state the detection step, not the findings step, is meant to be the bottleneck;
the test is whether the matched credit (consumer refit to each substituted input) names detection there, and whether
choosing by it beats always re-annotating findings.

Per (direction, seed, target outer group g), as Part 15: source detector and classifier trained on all source windows;
target detector and classifier trained on FIT_g (Part 15's cross-fitted models; only the all-patients fraction is used
here). Options: S in (src, weak<K>..., 1), L in (src, 1). Every (S, L) pair gets a consumer fitted on FIT_g's window
labels and its own cross-fitted presence (f0). Substitutions as Part 15: 10 = annotated beats with L's probabilities;
01 = annotated classes on S's detected beats; 11 = annotated presence; 01r / 10r = refit on the substituted presence,
01r_own / 10r_own = those refits read on the pair's own presence. Class probabilities at every (S, src) pair.

  python run_ecg17.py <direction> <seed> [...]                REHEARSAL: FIT -> target VAL patients; KEEP in REH_KEEPS
  PV3_TEST=1 python run_ecg17.py cf <direction> <seed> [...]  CROSS-FIT, every frozen keep rate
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

ROOT = R.ROOT
OUT = os.path.join(ROOT, 'ecg17')
DIRS = R.DIRS
REH_KEEPS = (50, 30, 20, 10)
OPTS_L = ('src', '1')
KEYS = R.KEYS
PKEYS = R.PKEYS


def weak_name(k):
    return 'weak%d' % k


def opts_s(keeps):
    return ('src',) + tuple(weak_name(k) for k in keeps) + ('1',)


def drop(peak_lists, rows, keep):
    """keep a detected beat at sample p of target row r iff md5('part17weak_<r>_<p>') mod 100 < keep"""
    return [np.array([p for p in pk if R.h100('part17weak_%d_%d' % (int(r), int(p))) < keep], dtype=np.int64)
            for pk, r in zip(peak_lists, rows)]


def run_one(src_models, tz, fit, evals, seed, g, keeps):
    S_src, L_src = src_models
    OS = opts_s(keeps)
    TS, folds, subA, fbA = R.target_models(tz, fit, seed, g, 'S')
    TL, _, subB, fbB = R.target_models(tz, fit, seed, g, 'L')
    x, rp, bc, y = tz['x'], tz['r_peaks'], tz['beat_cls'], tz['y']

    def cf_det(rows_all, name):
        """peaks on FIT_g: source (and its weak versions) applied directly, target detector cross-fitted"""
        if name == 'src':
            return R.peaks_of(tz, rows_all, S_src)
        if name.startswith('weak'):
            return drop(R.peaks_of(tz, rows_all, S_src), rows_all, int(name[4:]))
        fm = TS[1.0][0]; out = [None] * len(rows_all)
        for k in range(R.N_FOLDS):
            ix = np.flatnonzero(folds == k)
            for j, p in zip(ix, R.peaks_of(tz, rows_all[ix], fm[k])):
                out[j] = p
        return out

    def cf_probs(name, peak_lists):
        if name == 'src':
            return EM.classify(L_src, x[fit], peak_lists)
        fm = TL[1.0][0]; out = [None] * len(fit)
        for k in range(R.N_FOLDS):
            ix = np.flatnonzero(folds == k)
            for j, p in zip(ix, EM.classify(fm[k], x[fit[ix]], [peak_lists[i] for i in ix])):
                out[j] = p
        return out
    src_fit = R.peaks_of(tz, fit, S_src)
    pk_fit = {}
    for s in OS:
        pk_fit[s] = src_fit if s == 'src' else (drop(src_fit, fit, int(s[4:])) if s.startswith('weak') else cf_det(fit, s))
    ann_fit = [r[r >= 0] for r in rp[fit]]
    yf = y[fit]
    f0, refit, refit10 = {}, {}, {}
    for s in OS:
        refit[s] = R.fit_lr(EM.gold_presence_on(pk_fit[s], rp[fit], bc[fit]), yf)
        for l in OPTS_L:
            f0[s, l] = R.fit_lr(EM.presence(cf_probs(l, pk_fit[s])), yf)
    for l in OPTS_L:
        refit10[l] = R.fit_lr(EM.presence(cf_probs(l, ann_fit)), yf)
    final_L = {'src': L_src, '1': TL[1.0][1]}
    out = {}
    nS, nL = len(OS), len(OPTS_L)
    for name, ev in evals.items():
        n = len(ev)
        z = dict(idx=ev, patient=tz['patient'][ev], y=y[ev], opts_s=np.array(OS), opts_l=np.array(OPTS_L),
                 keeps=np.array(keeps), n_fallback=np.array([fbA, fbB]), const=int(np.bincount(yf).argmax()),
                 seg_f1=np.zeros(nS), beat_acc=np.zeros(nL), n_beats=np.zeros(nS))
        for k in KEYS:
            z[k] = np.zeros((nS, nL, n), np.int64)
        for k in PKEYS:
            z['pr_' + k] = np.zeros((nS, n, 4), np.float32)        # probabilities at every (S, src) pair
        ann = [r[r >= 0] for r in rp[ev]]
        X11 = EM.annotated_presence(bc[ev])
        src_ev = R.peaks_of(tz, ev, S_src)
        pk = {}
        for s in OS:
            pk[s] = src_ev if s == 'src' else (drop(src_ev, ev, int(s[4:])) if s.startswith('weak') else R.peaks_of(tz, ev, TS[1.0][1]))
        probs_ann = {l: EM.classify(final_L[l], x[ev], ann) for l in OPTS_L}
        gold_cls = np.concatenate([b[b >= 0] for b in bc[ev]])
        for j, l in enumerate(OPTS_L):
            pa = np.concatenate(probs_ann[l]) if len(probs_ann[l]) else np.zeros((0, 3))
            z['beat_acc'][j] = float((pa.argmax(-1) == gold_cls).mean()) if len(pa) else 0.0
        for i, s in enumerate(OS):
            z['seg_f1'][i] = EM.detection_f1(pk[s], rp[ev]); z['n_beats'][i] = float(np.mean([len(p) for p in pk[s]]))
            X01 = EM.gold_presence_on(pk[s], rp[ev], bc[ev])
            for j, l in enumerate(OPTS_L):
                X00 = EM.presence(EM.classify(final_L[l], x[ev], pk[s])); X10 = EM.presence(probs_ann[l])
                c = f0[s, l]
                z['v00'][i, j] = c.predict(X00); z['v10'][i, j] = c.predict(X10); z['v01'][i, j] = c.predict(X01); z['v11'][i, j] = c.predict(X11)
                z['v01r'][i, j] = refit[s].predict(X01); z['v01r_own'][i, j] = refit[s].predict(X00)
                z['v10r'][i, j] = refit10[l].predict(X10); z['v10r_own'][i, j] = refit10[l].predict(X00)
                if j == 0:
                    for k, (mdl, X) in dict(v00=(c, X00), v10=(c, X10), v01=(c, X01), v01r=(refit[s], X01), v10r=(refit10[l], X10),
                                            v01r_own=(refit[s], X00), v10r_own=(refit10[l], X00)).items():
                        z['pr_' + k][i] = R.proba(mdl, X)
        out[name] = z
    return out


def ll(y, P):
    return float(np.mean(np.log(np.clip(P[np.arange(len(y)), y], 1e-7, 1))))


def summary(z, direction, seed, tag):
    """rehearsal printout: per weak state, realized gains of re-annotating detection / findings, credits, choices"""
    y = z['y']; OS = list(z['opts_s']); i1 = OS.index('1')
    acc = lambda v: float((v == y).mean())
    lines = ['%s seed %d %s: det F1 %s; beats/window %s; beat acc %s' % (
        direction, seed, tag, ' '.join('%s %.2f' % (s, f) for s, f in zip(OS, z['seg_f1'])),
        ' '.join('%.1f' % b for b in z['n_beats']), ' '.join('%.2f' % b for b in z['beat_acc']))]
    for i, s in enumerate(OS):
        if s == '1':
            continue
        a0 = acc(z['v00'][i, 0])
        g_seg, g_lab = acc(z['v00'][i1, 0]) - a0, acc(z['v00'][i, 1]) - a0
        d_seg, d_lab = acc(z['v10r'][i, 0]) - a0, acc(z['v01r'][i, 0]) - a0
        c_seg, c_lab = acc(z['v10'][i, 0]) - a0, acc(z['v01'][i, 0]) - a0
        L0 = ll(y, z['pr_v00'][i])
        q_lo = ll(y, z['pr_v10r'][i]) - ll(y, z['pr_v10'][i])                 # D*_seg - C_own_seg (log-loss)
        q_hi = ll(y, z['pr_v00'][i]) - ll(y, z['pr_v10r_own'][i])             # C_perf_seg - D*_seg
        lines.append('  %-7s acc %.3f | realized seg %+.3f lab %+.3f | matched D* seg %+.3f lab %+.3f -> %s | textbook seg %+.3f lab %+.3f -> %s | '
                     'loglik %.3f; bracket(seg) lo %+.3f hi %+.3f'
                     % (s, a0, g_seg, g_lab, d_seg, d_lab, 'seg' if d_seg > d_lab else 'lab', c_seg, c_lab,
                        'seg' if c_seg > c_lab else 'lab', L0, q_lo, q_hi))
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
            raise SystemExit('cf mode requires PV3_TEST=1 (and the Part-17 freeze)')
        import part17_gate as GATE
        CONST = GATE.freeze_gate()
        assert seeds == CONST['run_seeds'][direction], 'seeds differ from the frozen list'
        keeps = tuple(int(k) for k in CONST['keeps'])          # every frozen keep rate (the primary one is CONST['keep'])
    else:
        keeps = REH_KEEPS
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
            z = run_one(src_models(seed), tz, fit, {'val': dev}, seed, 0, keeps)['val']
            np.savez_compressed(os.path.join(od, 'ecg17_%s_seed%d.npz' % (direction, seed)), **z)
            print(summary(z, direction, seed, '[%.0fs] VALIDATION' % (time.time() - t0)), flush=True)
        print('ECG17_DONE REHEARSAL', direction, flush=True)
        return
    import run_alloc as RA
    crashfix = os.environ.get('PV3_CRASHFIX') == '1'
    od = os.path.join(OUT, 'cf'); os.makedirs(od, exist_ok=True)
    if os.path.exists(os.path.join(od, 'SCORED.marker')):
        raise SystemExit('refused: outcomes were already scored')
    h = GATE.part17_hash()
    RA.start_marker(od, 'ecg17_' + direction, seeds, crashfix)
    open(os.path.join(od, 'STARTED_ecg17_' + direction), 'a').write('part17_hash %s\n' % h)
    for seed in seeds:
        for g in range(R.G_OUT):
            fo = os.path.join(od, 'ecg17_%s_s%d_g%d_out.npz' % (direction, seed, g)); fd = fo.replace('_out.npz', '_dev.npz')
            if os.path.exists(fo) and not crashfix:
                raise SystemExit('refused: %s exists (outcomes are read once)' % fo)
            if os.path.exists(fo) and crashfix:
                try:
                    if str(np.load(fo)['part17_hash']) == h and str(np.load(fd)['part17_hash']) == h:
                        continue
                except Exception:   # noqa: BLE001
                    pass
            t0 = time.time()
            fit, dev, outg = R.splits(tz, g)
            zz = run_one(src_models(seed), tz, fit, {'dev': dev, 'out': outg}, seed, g, keeps)
            RA.save_atomic(fd, **zz['dev'], part17_hash=h); RA.save_atomic(fo, **zz['out'], part17_hash=h)
            print('%s seed %d group %d done [%.0fs] (outcomes saved, not printed)' % (direction, seed, g, time.time() - t0), flush=True)
    print('ECG17_DONE CF', direction, flush=True)


if __name__ == '__main__':
    main()
