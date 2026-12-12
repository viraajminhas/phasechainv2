"""Part 19: the proposition at known reliability. The paper's dilution result says that when a step's output is its
annotation plus independent noise of reliability lambda = Var(annotation) / Var(output), the textbook credit is lambda
times the value of perfect annotation D* and the annotation-trained credit is D* / lambda, so both gaps are set by one
number and the geometric mean of the two credits recovers D*. It is exact for least-squares consumers; the paper's
consumers are logistic regressions scored in log-loss. Part 19 builds step outputs of KNOWN reliability from the real
annotated presence features of five populations (ICBHI, HF_Lung, SPRSound, MIT-BIH, SVDB; extract_part19_data.py) and
asks whether the credits the paper's machinery computes land on the predicted curves.

Per (population, seed, outer group g): FIT_g = the population's patients outside VALIDATION and outside group g
(VALIDATION = md5('part19val_<patient>') mod 100 < 20; groups by md5('part19outer_<patient>') mod 5; rehearsal: g = -1,
FIT = all non-VALIDATION patients, read on VALIDATION). Z = annotated presence [cas, das, cas*das] (lungs) or [S, V, S*V]
(ECG); y = the record label. For each level lambda the synthetic step output is X = Z + e with
e ~ N(0, ((1 - lambda) / lambda) Cov(Z)), Cov(Z) over all rows of the population, one draw per (population, seed, level)
fixed per row (a window's output does not depend on the group), which gives every direction of feature space the
reliability lambda. Consumers fitted on FIT_g: f_j on Z and f_0 on X, the paper's multinomial logistic regression (C = 1),
and the least-squares pair on one-hot labels (the proposition's exact case). Saved per evaluation row and level: the
log-likelihood, correctness and least-squares score of the four (consumer, input) pairs; per level: the realized
reliability on FIT_g and the coefficient-norm ratio f_0 / f_j (readings).

  python run_p19.py <pop> <seed> [...]                 REHEARSAL: FIT -> VALIDATION patients (g = -1)
  PV3_TEST=1 python run_p19.py cf <pop> <seed> [...]   OUTCOME: the five outer groups (frozen)
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import hashlib
import os
import sys
import time

import numpy as np
from sklearn.linear_model import LogisticRegression

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get('P19_DATA', os.path.join(HERE, 'artifacts', 'part19', 'data'))
OUT = os.environ.get('P19_OUT', os.path.join(HERE, 'artifacts', 'part19', 'runs'))
POPS = ('icbhi', 'hflung', 'sprsound', 'mitdb', 'svdb')
LEVELS = (0.15, 0.30, 0.50, 0.70, 0.85)
G_OUT = 5
LR_C = 1.0
N_CLASS = 4
PAIRS = ('00', '01', '10', '11')          # (consumer, input): 0 = the step's output X, 1 = the annotation Z


def h100(s):
    return int(hashlib.md5(s.encode()).hexdigest(), 16) % 100


def load(pop):
    return dict(np.load(os.path.join(DATA, 'annot_%s.npz' % pop), allow_pickle=False))


def splits(patient, g):
    val = np.array([h100('part19val_' + str(p)) < 20 for p in patient])
    grp = np.array([h100('part19outer_' + str(p)) % G_OUT for p in patient])
    idx = np.arange(len(patient))
    if g < 0:
        return idx[~val], idx[val], idx[val]
    return idx[~val & (grp != g)], idx[val], idx[~val & (grp == g)]


def noise_root(Z, lam):
    """symmetric square root of ((1 - lam) / lam) Cov(Z): noise with the signal's own covariance, scaled so that every
    direction of feature space has reliability lam"""
    S = np.cov(Z.T.astype(np.float64))
    w, V = np.linalg.eigh(S)
    w = np.clip(w, 0.0, None)
    return (V * np.sqrt(w * (1.0 - lam) / lam)) @ V.T


def noisy(Z, lam, pop, seed, k):
    rng = np.random.default_rng(int(hashlib.md5(('part19noise_%s_%d_%d' % (pop, seed, k)).encode()).hexdigest()[:8], 16))
    return Z.astype(np.float64) + rng.standard_normal(Z.shape) @ noise_root(Z, lam)


def fit_lr(X, y):
    if len(np.unique(y)) < 2:
        c = int(np.bincount(y).argmax())

        class Const:
            classes_ = np.array([c]); constant = True
            coef_ = np.zeros((1, X.shape[1]))

            def predict(self, X):
                return np.full(len(X), c)
        return Const()
    return LogisticRegression(C=LR_C, max_iter=5000).fit(X, y)


def proba(model, X):
    P = np.zeros((len(X), N_CLASS), np.float64)
    if hasattr(model, 'constant'):
        P[:, int(model.classes_[0])] = 1.0
    else:
        P[:, model.classes_] = model.predict_proba(X)
    return P


def onehot(y):
    return np.eye(N_CLASS)[y]


def fit_ls(X, y):
    A = np.column_stack([np.ones(len(X)), X])
    return np.linalg.lstsq(A, onehot(y), rcond=None)[0]           # [1 + d, N_CLASS]


def pred_ls(W, X):
    return np.column_stack([np.ones(len(X)), X]) @ W


def scores(model, W, X, y):
    """per-row log-likelihood (clipped at 1e-6, as the paper's scorers), correctness, and the negative squared error of
    the least-squares consumer summed over the four classes"""
    P = proba(model, X)
    ll = np.log(np.maximum(P[np.arange(len(y)), y], 1e-6))
    ac = (P.argmax(1) == y).astype(np.float64)
    ls = -((onehot(y) - pred_ls(W, X)) ** 2).sum(1)
    return ll, ac, ls


def coef_norm(model):
    return float(np.sqrt((np.asarray(model.coef_) ** 2).sum()))


def run_one(z, pop, fit, evals, seed):
    Z, y = z['Z'].astype(np.float64), z['y'].astype(np.int64)
    yf = y[fit]
    fj, Wj = fit_lr(Z[fit], yf), fit_ls(Z[fit], yf)
    out = {}
    for name, ev in evals.items():
        o = dict(idx=ev, patient=z['patient'][ev], y=y[ev], levels=np.array(LEVELS), const=int(np.bincount(yf).argmax()),
                 lam_hat=np.zeros(len(LEVELS)), coef_ratio=np.zeros(len(LEVELS)), coef_ratio_ls=np.zeros(len(LEVELS)),
                 n_fit=len(fit), n_fit_patients=len(set(z['patient'][fit].tolist())))
        for q in ('ll', 'ac', 'ls'):
            for pr in PAIRS:
                o[q + pr] = np.zeros((len(LEVELS), len(ev)))
        out[name] = o
    for k, lam in enumerate(LEVELS):
        X = noisy(Z, lam, pop, seed, k)
        f0, W0 = fit_lr(X[fit], yf), fit_ls(X[fit], yf)
        vz, vx = Z[fit].var(0), X[fit].var(0)
        ok = vz > 1e-12
        lam_hat = float(np.mean(vz[ok] / vx[ok])) if ok.any() else float('nan')
        cr = coef_norm(f0) / max(coef_norm(fj), 1e-12)
        crl = float(np.sqrt((W0[1:] ** 2).sum()) / max(np.sqrt((Wj[1:] ** 2).sum()), 1e-12))
        for name, ev in evals.items():
            o = out[name]
            o['lam_hat'][k], o['coef_ratio'][k], o['coef_ratio_ls'][k] = lam_hat, cr, crl
            for pr, (m, W, inp) in {'00': (f0, W0, X), '01': (f0, W0, Z), '10': (fj, Wj, X), '11': (fj, Wj, Z)}.items():
                ll, ac, ls = scores(m, W, inp[ev], y[ev])
                o['ll' + pr][k], o['ac' + pr][k], o['ls' + pr][k] = ll, ac, ls
    return out


def summary(z, pop, seed, tag):
    m = {q + pr: z[q + pr].mean(1) for q in ('ll', 'ac', 'ls') for pr in PAIRS}
    lines = ['%s seed %d %s (%d rows; %d fit rows, %d fit patients)' % (pop, seed, tag, len(z['y']), z['n_fit'], z['n_fit_patients'])]
    for k, lam in enumerate(z['levels']):
        row = []
        for q in ('ll', 'ls', 'ac'):
            own = m[q + '01'][k] - m[q + '00'][k]; perf = m[q + '11'][k] - m[q + '10'][k]; ds = m[q + '11'][k] - m[q + '00'][k]
            row.append('%s own %.3f D* %.3f perf %.3f | own/D* %.2f D*/perf %.2f gm/D* %.2f' % (
                q, own, ds, perf, own / ds if ds else float('nan'), ds / perf if perf else float('nan'),
                np.sqrt(max(own * perf, 0)) / ds if ds else float('nan')))
        lines.append('  lambda %.2f (hat %.3f; coef ratio lr %.2f ls %.2f): %s' % (lam, z['lam_hat'][k], z['coef_ratio'][k], z['coef_ratio_ls'][k], ' || '.join(row)))
    return '\n'.join(lines)


def save_atomic(path, **arrays):
    tmp = path + '.tmp.npz'
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def start_marker(od, name, seeds, h, crashfix):
    mk = os.path.join(od, 'STARTED_' + name)
    if os.path.exists(mk) and not crashfix:
        raise SystemExit('refused: %s exists (this run was already started; PV3_CRASHFIX=1 for a logged crash fix)' % mk)
    open(mk, 'a').write('%s seeds %s part19_hash %s crashfix %s\n' % (time.strftime('%Y-%m-%d %H:%M:%S'), seeds, h, crashfix))


def main():
    args = sys.argv[1:]
    mode = 'cf' if args[0] == 'cf' else 'rehearsal'
    pop = args[1] if mode == 'cf' else args[0]
    seeds = [int(a) for a in (args[2:] if mode == 'cf' else args[1:])]
    assert pop in POPS
    if mode == 'rehearsal' and os.environ.get('PV3_TEST') == '1':
        raise SystemExit('rehearsal mode never reads outcome rows; unset PV3_TEST')
    if mode == 'cf':
        if os.environ.get('PV3_TEST') != '1':
            raise SystemExit('cf mode requires PV3_TEST=1 (and the Part-19 freeze)')
        import part19_gate as GATE
        CONST = GATE.freeze_gate()
        assert seeds == CONST['run_seeds'][pop], 'seeds differ from the frozen list'
        assert tuple(float(l) for l in CONST['levels']) == LEVELS, 'levels differ from the frozen list'
    z = load(pop)
    if mode == 'rehearsal':
        od = os.path.join(OUT, 'rehearsal'); os.makedirs(od, exist_ok=True)
        fit, dev, _ = splits(z['patient'], -1)
        for seed in seeds:
            t0 = time.time()
            r = run_one(z, pop, fit, {'val': dev}, seed)['val']
            save_atomic(os.path.join(od, 'p19_%s_seed%d.npz' % (pop, seed)), **r)
            print(summary(r, pop, seed, '[%.0fs] VALIDATION' % (time.time() - t0)), flush=True)
        print('P19_DONE REHEARSAL', pop, flush=True)
        return
    crashfix = os.environ.get('PV3_CRASHFIX') == '1'
    od = os.path.join(OUT, 'cf'); os.makedirs(od, exist_ok=True)
    if os.path.exists(os.path.join(od, 'SCORED.marker')):
        raise SystemExit('refused: outcomes were already scored')
    h = GATE.part19_hash()
    start_marker(od, 'p19_' + pop, seeds, h, crashfix)
    for seed in seeds:
        for g in range(G_OUT):
            fo = os.path.join(od, 'p19_%s_s%d_g%d_out.npz' % (pop, seed, g)); fd = fo.replace('_out.npz', '_dev.npz')
            if os.path.exists(fo) and not crashfix:
                raise SystemExit('refused: %s exists (outcomes are read once)' % fo)
            if os.path.exists(fo) and crashfix:
                try:
                    if str(np.load(fo)['part19_hash']) == h and str(np.load(fd)['part19_hash']) == h:
                        continue
                except Exception:   # noqa: BLE001
                    pass
            t0 = time.time()
            fit, dev, outg = splits(z['patient'], g)
            r = run_one(z, pop, fit, {'dev': dev, 'out': outg}, seed)
            save_atomic(fd, **r['dev'], part19_hash=h); save_atomic(fo, **r['out'], part19_hash=h)
            print('%s seed %d group %d done [%.0fs] (outcomes saved, not printed)' % (pop, seed, g, time.time() - t0), flush=True)
    print('P19_DONE CF', pop, flush=True)


if __name__ == '__main__':
    main()
