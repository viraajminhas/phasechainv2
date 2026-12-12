"""Part 22: what sets the logistic consumer's departure from the dilution law at known reliability?

Part 19 built step outputs of known reliability lambda from the real annotated presence features of five populations and
found the dilution law exact for least-squares consumers but only directional for the paper's logistic consumer (C = 1):
the textbook share C_own / D* rose with lambda at slope 1.33 rather than 1 and exceeded 1 at lambda = 0.85, and the
over-credit ratio D* / C_perf flattened near 0.6 from lambda = 0.5 up. Two explanations were written after that read
(supplement S1: item (v) and the Remark). (A) In every population the record label is a function of the annotated
findings, so the annotation-trained consumer f_j faces separable or nearly separable data; in log-loss its ideal fit is
unbounded and the fitted one is set by the regularizer, and every credit that contains A(f_j, Z), that is D* and C_perf,
inherits that. Weaker regularization should therefore lower both ratios (D* grows, C_perf grows faster) while the
textbook credit, which does not contain f_j, moves little. (B) The law is the small-signal form of a divergence identity
that holds for any proper scoring rule, so a label that carries noise of its own (a weaker signal, a bounded Bayes loss)
should bring the logistic ratios toward lambda. Part 22 tests both with Part 19's data, splits and noise construction,
with independent noise draws (keys 'part22noise_*'):
  Arm A (regularization sweep at the paper's label): both logistic consumers refit at C in {0.01, 0.1, 1, 10, 100, 1e4}.
  Arm B (label noise at the paper's C = 1): each row's record label is replaced, with probability q in {0, 0.1, 0.2, 0.3},
        by a uniformly drawn other class (one draw per population, seed and q, fixed per row, applied to fitting and
        evaluation rows alike, so the noisy label is the world's label); the least-squares pair runs alongside as the
        apparatus control (its identities hold for any label distribution).
Saved per evaluation row: the log-likelihood (clipped at 1e-6, as the paper's scorers) and correctness of the four
(consumer, input) pairs at every (level, C) and (level, q), and the least-squares score at every (level, q); per
(level, C): the coefficient norms of f_0 and f_j; per level: the realized reliability on FIT_g; per q: the realized flip
share on the evaluation rows.

  python run_p22.py <pop> <seed> [...]                 REHEARSAL: FIT -> VALIDATION patients (g = -1)
  PV3_TEST=1 python run_p22.py cf <pop> <seed> [...]   OUTCOME: the five outer groups (frozen)
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import hashlib
import os
import sys
import time

import numpy as np
from sklearn.linear_model import LogisticRegression

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import run_p19 as P19       # noqa: E402  (frozen Part 19 helpers: data, splits, noise root, least squares, probabilities)

OUT = os.environ.get('P22_OUT', os.path.join(HERE, 'artifacts', 'part22', 'runs'))
POPS = P19.POPS
LEVELS = P19.LEVELS
CS = (0.01, 0.1, 1.0, 10.0, 100.0, 1e4)
QS = (0.0, 0.1, 0.2, 0.3)
G_OUT = 5
N_CLASS = 4
PAIRS = P19.PAIRS           # (consumer, input): 0 = the step's output X, 1 = the annotation Z
C_PAPER = 1.0


def key32(s):
    return int(hashlib.md5(s.encode()).hexdigest()[:8], 16)


def noisy(Z, lam, pop, seed, k):
    rng = np.random.default_rng(key32('part22noise_%s_%d_%d' % (pop, seed, k)))
    return Z.astype(np.float64) + rng.standard_normal(Z.shape) @ P19.noise_root(Z, lam)


def flip(y, q, pop, seed, qi):
    """symmetric label noise: with probability q a row's label becomes a uniformly drawn other class"""
    if q <= 0:
        return y.copy()
    rng = np.random.default_rng(key32('part22flip_%s_%d_%d' % (pop, seed, qi)))
    m = rng.random(len(y)) < q
    other = (y + rng.integers(1, N_CLASS, size=len(y))) % N_CLASS
    return np.where(m, other, y)


def fit_lr(X, y, C):
    if len(np.unique(y)) < 2:
        c = int(np.bincount(y).argmax())

        class Const:
            classes_ = np.array([c]); constant = True
            coef_ = np.zeros((1, X.shape[1]))

            def predict(self, X):
                return np.full(len(X), c)
        return Const()
    return LogisticRegression(C=C, max_iter=5000).fit(X, y)


def ll_ac(model, X, y):
    P = P19.proba(model, X)
    return np.log(np.maximum(P[np.arange(len(y)), y], 1e-6)), (P.argmax(1) == y).astype(np.float64)


def ls_score(W, X, y):
    return -((P19.onehot(y) - P19.pred_ls(W, X)) ** 2).sum(1)


def coef_norm(model):
    return float(np.sqrt((np.asarray(model.coef_) ** 2).sum()))


def run_one(z, pop, fit, evals, seed):
    Z, y = z['Z'].astype(np.float64), z['y'].astype(np.int64)
    yf = y[fit]
    L, nC, nQ = len(LEVELS), len(CS), len(QS)
    Xs = [noisy(Z, lam, pop, seed, k) for k, lam in enumerate(LEVELS)]
    out = {}
    for name, ev in evals.items():
        o = dict(idx=ev, patient=z['patient'][ev], y=y[ev], levels=np.array(LEVELS), cs=np.array(CS), qs=np.array(QS),
                 const=int(np.bincount(yf).argmax()), n_fit=len(fit), n_fit_patients=len(set(z['patient'][fit].tolist())),
                 A_coef_ratio=np.zeros((L, nC)), A_normj=np.zeros(nC), A_norm0=np.zeros((L, nC)),
                 B_lam_hat=np.zeros(L), B_flip_share=np.zeros(nQ))
        for pr in PAIRS:
            o['A_ll' + pr] = np.zeros((L, nC, len(ev))); o['A_ac' + pr] = np.zeros((L, nC, len(ev)))
            for q in ('ll', 'ac', 'ls'):
                o['B_' + q + pr] = np.zeros((L, nQ, len(ev)))
        out[name] = o
    for k in range(L):
        vz, vx = Z[fit].var(0), Xs[k][fit].var(0)
        ok = vz > 1e-12
        lam_hat = float(np.mean(vz[ok] / vx[ok])) if ok.any() else float('nan')
        for o in out.values():
            o['B_lam_hat'][k] = lam_hat
    # Arm A: regularization sweep at the paper's label
    for ci, C in enumerate(CS):
        fj = fit_lr(Z[fit], yf, C)
        for k in range(L):
            X = Xs[k]
            f0 = fit_lr(X[fit], yf, C)
            for name, ev in evals.items():
                o = out[name]
                o['A_coef_ratio'][k, ci] = coef_norm(f0) / max(coef_norm(fj), 1e-12)
                o['A_normj'][ci] = coef_norm(fj); o['A_norm0'][k, ci] = coef_norm(f0)
                for pr, (m, inp) in {'00': (f0, X), '01': (f0, Z), '10': (fj, X), '11': (fj, Z)}.items():
                    ll, ac = ll_ac(m, inp[ev], y[ev])
                    o['A_ll' + pr][k, ci], o['A_ac' + pr][k, ci] = ll, ac
    # Arm B: label noise at the paper's C
    for qi, q in enumerate(QS):
        yq = flip(y, q, pop, seed, qi)
        yqf = yq[fit]
        fj, Wj = fit_lr(Z[fit], yqf, C_PAPER), P19.fit_ls(Z[fit], yqf)
        for k in range(L):
            X = Xs[k]
            f0, W0 = fit_lr(X[fit], yqf, C_PAPER), P19.fit_ls(X[fit], yqf)
            for name, ev in evals.items():
                o = out[name]
                if k == 0:
                    o['B_flip_share'][qi] = float((yq[ev] != y[ev]).mean())
                for pr, (m, W, inp) in {'00': (f0, W0, X), '01': (f0, W0, Z), '10': (fj, Wj, X), '11': (fj, Wj, Z)}.items():
                    ll, ac = ll_ac(m, inp[ev], yq[ev])
                    o['B_ll' + pr][k, qi], o['B_ac' + pr][k, qi] = ll, ac
                    o['B_ls' + pr][k, qi] = ls_score(W, inp[ev], yq[ev])
    return out


def ratios(m00, m01, m10, m11):
    own, perf, ds = m01 - m00, m11 - m10, m11 - m00
    f = lambda a, b: a / b if abs(b) > 1e-9 else float('nan')
    return own, ds, perf, f(own, ds), f(ds, perf)


def summary(z, pop, seed, tag):
    lines = ['%s seed %d %s (%d rows; %d fit rows, %d fit patients)' % (pop, seed, tag, len(z['y']), z['n_fit'], z['n_fit_patients'])]
    for k, lam in enumerate(z['levels']):
        row = []
        for ci, C in enumerate(z['cs']):
            own, ds, perf, ro, rp = ratios(*[z['A_ll' + pr][k, ci].mean() for pr in PAIRS])
            row.append('C %g: own/D* %.2f D*/perf %.2f (D* %.3f)' % (C, ro, rp, ds))
        lines.append('  A lambda %.2f (hat %.3f): %s' % (lam, z['B_lam_hat'][k], ' | '.join(row)))
    for k, lam in enumerate(z['levels']):
        row = []
        for qi, q in enumerate(z['qs']):
            own, ds, perf, ro, rp = ratios(*[z['B_ll' + pr][k, qi].mean() for pr in PAIRS])
            _, _, _, rol, rpl = ratios(*[z['B_ls' + pr][k, qi].mean() for pr in PAIRS])
            row.append('q %.1f: ll own/D* %.2f D*/perf %.2f (D* %.3f); ls %.2f %.2f' % (q, ro, rp, ds, rol, rpl))
        lines.append('  B lambda %.2f: %s' % (lam, ' | '.join(row)))
    lines.append('  flip share on evaluation rows by q: %s' % ' '.join('%.3f' % v for v in z['B_flip_share']))
    return '\n'.join(lines)


def start_marker(od, name, seeds, h, crashfix):
    mk = os.path.join(od, 'STARTED_' + name)
    if os.path.exists(mk) and not crashfix:
        raise SystemExit('refused: %s exists (this run was already started; PV3_CRASHFIX=1 for a logged crash fix)' % mk)
    open(mk, 'a').write('%s seeds %s part22_hash %s crashfix %s\n' % (time.strftime('%Y-%m-%d %H:%M:%S'), seeds, h, crashfix))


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
            raise SystemExit('cf mode requires PV3_TEST=1 (and the Part-22 freeze)')
        import part22_gate as GATE
        CONST = GATE.freeze_gate()
        assert seeds == CONST['run_seeds'][pop], 'seeds differ from the frozen list'
        assert tuple(float(l) for l in CONST['levels']) == LEVELS, 'levels differ from the frozen list'
        assert tuple(float(c) for c in CONST['cs']) == CS and tuple(float(q) for q in CONST['qs']) == QS, 'grids differ from the frozen lists'
    z = P19.load(pop)
    if mode == 'rehearsal':
        od = os.path.join(OUT, 'rehearsal'); os.makedirs(od, exist_ok=True)
        fit, dev, _ = P19.splits(z['patient'], -1)
        for seed in seeds:
            t0 = time.time()
            r = run_one(z, pop, fit, {'val': dev}, seed)['val']
            P19.save_atomic(os.path.join(od, 'p22_%s_seed%d.npz' % (pop, seed)), **r)
            print(summary(r, pop, seed, '[%.0fs] VALIDATION' % (time.time() - t0)), flush=True)
        print('P22_DONE REHEARSAL', pop, flush=True)
        return
    crashfix = os.environ.get('PV3_CRASHFIX') == '1'
    od = os.path.join(OUT, 'cf'); os.makedirs(od, exist_ok=True)
    if os.path.exists(os.path.join(od, 'SCORED.marker')):
        raise SystemExit('refused: outcomes were already scored')
    h = GATE.part22_hash()
    start_marker(od, 'p22_' + pop, seeds, h, crashfix)
    for seed in seeds:
        for g in range(G_OUT):
            fo = os.path.join(od, 'p22_%s_s%d_g%d_out.npz' % (pop, seed, g)); fd = fo.replace('_out.npz', '_dev.npz')
            if os.path.exists(fo) and not crashfix:
                raise SystemExit('refused: %s exists (outcomes are read once)' % fo)
            if os.path.exists(fo) and crashfix:
                try:
                    if str(np.load(fo)['part22_hash']) == h and str(np.load(fd)['part22_hash']) == h:
                        continue
                except Exception:   # noqa: BLE001
                    pass
            t0 = time.time()
            fit, dev, outg = P19.splits(z['patient'], g)
            r = run_one(z, pop, fit, {'dev': dev, 'out': outg}, seed)
            P19.save_atomic(fd, **r['dev'], part22_hash=h); P19.save_atomic(fo, **r['out'], part22_hash=h)
            print('%s seed %d group %d done [%.0fs] (outcomes saved, not printed)' % (pop, seed, g, time.time() - t0), flush=True)
    print('P22_DONE CF', pop, flush=True)


if __name__ == '__main__':
    main()
