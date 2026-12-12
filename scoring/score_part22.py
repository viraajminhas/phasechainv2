"""Part 22 scorer (frozen): regularization and label noise at known reliability. Freeze gate; refuses unless every frozen
(population, seed, group) dev and out file exists, carries the hash, was run at the frozen grids and has the expected
keys; writes a one-read marker with a sha256 manifest; computes.

  python score_part22.py <runs_dir> <constants.json> <out_dir>

Per population: the mean score of each (consumer, input) pair at each (level, C) and (level, q), a mean over outcome rows
within a (seed, group) file and then an equal-weight mean over files; from them the credits C_own = A(f0, Z) - A(f0, X),
C_perf = A(fj, Z) - A(fj, X), D* = A(fj, Z) - A(f0, X), the ratios r_own = C_own / D* and r_perf = D* / C_perf (the
proposition: both equal lambda) and the geometric-mean ratio sqrt(C_own C_perf) / D* (the proposition: 1). Calibration
errors are means over the five levels weighted by D* at each level (weights D*_k / sum D*, a negative D* given weight 0),
as in Part 19. Every contrast is a function of these per-population quantities; T = equal-weight mean over the five
populations. Bootstrap (10,000): seeds and patients resampled within each population, crossed (Part 15's scheme), the
same draw applied to both arms, every functional recomputed per replicate; one-sided p = share of replicates at or below
0. Fixed sequence at one-sided 0.025 in the order of TESTS; guard: every population's point estimate above 0; a test
passes only if it is rejected AND its guard holds. Log-loss throughout unless stated.
  J2  label noise straightens the dose response (Arm B, C = 1): [|slope_own(q = 0) - 1| - |slope_own(q = 0.3) - 1|] +
      [|slope_perf(q = 0) - 1| - |slope_perf(q = 0.3) - 1|] - MARGIN_J2 > 0, where slope_* is the least-squares slope of
      the ratio on lambda over the five levels, weighted by D* at each level (the proposition: 1 for both); the unweighted
      slopes of Part 19 are readings
  J1  the regularizer sets the over-credit side, not the under-credit side (Arm A, the paper's label): weighted mean over
      levels of [r_perf(C = 1) - r_perf(C = 1e4)] - |r_own(C = 1) - r_own(C = 1e4)| - MARGIN_J1 > 0, weights D* at C = 1
      restricted to levels whose D* at C = 1 is at least D_FLOOR nats (a ratio of two near-zero credits is not read)
  J3  the sizes hold under label noise (Arm B, q = 0.3): DELTA - (err_own(q = 0.3) + err_perf(q = 0.3)) / 2 > 0, Part 19's
      tolerance for the two calibration errors, now at the noisy label
The hypotheses J1 and J2 were revised after the rehearsal on validation patients and before the freeze (docs/prereg_part22.txt,
disclosure 6); the outcome patients were not read.
Readings: r_own, r_perf, D*, C_own, C_perf at every (level, C) and (level, q) in log-loss and accuracy; the least-squares
ratios and errors at every q (the apparatus control); the share of (level) cells with a ratio above 1 at each C; slopes
of r_own and r_perf on lambda at each q; the geometric-mean error at each q; coefficient-norm ratios; realized reliability
and flip shares.
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import hashlib
import json
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import part22_gate as GATE      # noqa: E402

B = 10000
ALPHA = 0.025
POPS = ('icbhi', 'hflung', 'sprsound', 'mitdb', 'svdb')
MARGIN_J1 = 0.05                # margins and order set from the rehearsal (validation patients) before the freeze; see
MARGIN_J2 = 0.15                # docs/prereg_part22.txt, disclosure 6
DELTA = 0.10                    # Part 19's calibration tolerance
D_FLOOR = 0.05                  # J1 reads ratios only at levels whose D* (C = 1) is at least this many nats
TESTS = ('J1', 'J2', 'J3')
MARGINS = {'J1': MARGIN_J1, 'J2': MARGIN_J2, 'J3': DELTA}
PAIRS = ('00', '01', '10', '11')
A_KEYS = tuple('A_' + q + pr for q in ('ll', 'ac') for pr in PAIRS)
B_KEYS = tuple('B_' + q + pr for q in ('ll', 'ac', 'ls') for pr in PAIRS)
EXTRA = ('A_coef_ratio', 'A_normj', 'A_norm0', 'B_lam_hat', 'B_flip_share')
KEYS = A_KEYS + B_KEYS + EXTRA + ('levels', 'cs', 'qs', 'patient', 'y')
EPS = 1e-9
I_CPAPER, I_CMAX = 2, 5         # indices of C = 1 and C = 1e4 in the frozen C grid
I_Q0, I_QMAX = 0, 3             # indices of q = 0 and q = 0.3 in the frozen q grid


def tables(files, keys):
    """files: [(seed, z)] of one population -> per-patient sums A [n_keys, F, K, P] with K the flattened (level, grid)
    cells, counts N [F, P], seed index per file"""
    pats = sorted(set(np.concatenate([z['patient'] for _, z in files]).tolist()))
    pid = {p: i for i, p in enumerate(pats)}
    seeds = sorted({s for s, _ in files})
    F, P = len(files), len(pats)
    shape = files[0][1][keys[0]].shape[:-1]
    K = int(np.prod(shape))
    A = np.zeros((len(keys), F, K, P)); N = np.zeros((F, P))
    for f, (s, z) in enumerate(files):
        ix = np.array([pid[p] for p in z['patient']])
        np.add.at(N[f], ix, 1)
        for qi, q in enumerate(keys):
            v = z[q].reshape(K, -1)
            for k in range(K):
                np.add.at(A[qi, f, k], ix, v[k])
    return dict(A=A, N=N, cs=np.array([seeds.index(s) for s, _ in files]), n_seeds=len(seeds), n_pat=P, shape=shape)


def means(T, wp, ws):
    den = T['N'] @ wp
    m = (T['A'] @ wp) / np.maximum(den, EPS)[None, :, None]
    w = ws[T['cs']] * (den > 0)
    return ((m * w[None, :, None]).sum(1) / max(w.sum(), EPS)).reshape((len(T['A']),) + tuple(T['shape']))


def sdiv(a, b):
    return a / np.where(np.abs(b) < EPS, EPS, b)


def slope(x, y):
    xc = x - x.mean()
    return float((xc * (y - y.mean())).sum() / (xc ** 2).sum())


def wslope(x, y, w):
    """least-squares slope of y on x with weights w (here D* at each level, so ratios of near-zero credits count little)"""
    w = np.maximum(w, 0.0); w = w / max(w.sum(), EPS)
    xm, ym = (w * x).sum(), (w * y).sum()
    return float((w * (x - xm) * (y - ym)).sum() / max((w * (x - xm) ** 2).sum(), EPS))


def credits(m, keys, q):
    i = lambda pr: keys.index(q + pr)
    own = m[i('01')] - m[i('00')]; perf = m[i('11')] - m[i('10')]; ds = m[i('11')] - m[i('00')]
    return own, perf, ds, sdiv(own, ds), sdiv(ds, perf), sdiv(np.sqrt(np.maximum(own * perf, 0.0)), ds)


def dweights(ds):
    w = np.maximum(ds, 0.0)
    return w / max(w.sum(), EPS)


def functionals(mA, mB, lv):
    """mA: [n_A_keys, L, nC]; mB: [n_B_keys, L, nQ] -> contrasts and readings"""
    R = {}
    for q in ('A_ll', 'A_ac'):
        own, perf, ds, ro, rp, gm = credits(mA, list(A_KEYS), q)
        R[q] = dict(own=own, perf=perf, dstar=ds, r_own=ro, r_perf=rp, gm=gm, viol=np.mean((ro > 1) | (rp > 1), axis=0))
    for q in ('B_ll', 'B_ac', 'B_ls'):
        own, perf, ds, ro, rp, gm = credits(mB, list(B_KEYS), q)
        nQ = ds.shape[1]
        err_own = np.array([(dweights(ds[:, j]) * np.abs(ro[:, j] - lv)).sum() for j in range(nQ)])
        err_perf = np.array([(dweights(ds[:, j]) * np.abs(rp[:, j] - lv)).sum() for j in range(nQ)])
        err_gm = np.array([(dweights(ds[:, j]) * np.abs(np.log(np.maximum(gm[:, j], 1e-6)))).sum() for j in range(nQ)])
        R[q] = dict(own=own, perf=perf, dstar=ds, r_own=ro, r_perf=rp, gm=gm, err_own=err_own, err_perf=err_perf, err_gm=err_gm,
                    slope_own=np.array([slope(lv, ro[:, j]) for j in range(nQ)]), slope_perf=np.array([slope(lv, rp[:, j]) for j in range(nQ)]),
                    wslope_own=np.array([wslope(lv, ro[:, j], ds[:, j]) for j in range(nQ)]), wslope_perf=np.array([wslope(lv, rp[:, j], ds[:, j]) for j in range(nQ)]),
                    viol=np.mean((ro > 1) | (rp > 1), axis=0))
    a, b = R['A_ll'], R['B_ll']
    for q in ('A_ll', 'A_ac'):
        R[q]['gap_own'] = R[q]['dstar'] - R[q]['own']; R[q]['gap_perf'] = R[q]['perf'] - R[q]['dstar']
    d1 = a['dstar'][:, I_CPAPER]
    w1 = dweights(np.where(d1 >= D_FLOOR, d1, 0.0))
    j1 = float((w1 * ((a['r_perf'][:, I_CPAPER] - a['r_perf'][:, I_CMAX]) - np.abs(a['r_own'][:, I_CPAPER] - a['r_own'][:, I_CMAX]))).sum()) - MARGIN_J1
    j2 = float((abs(b['wslope_own'][I_Q0] - 1) - abs(b['wslope_own'][I_QMAX] - 1)) + (abs(b['wslope_perf'][I_Q0] - 1) - abs(b['wslope_perf'][I_QMAX] - 1))) - MARGIN_J2
    j3 = float(DELTA - 0.5 * (b['err_own'][I_QMAX] + b['err_perf'][I_QMAX]))
    return {'J1': j1, 'J2': j2, 'J3': j3}, R


def boot_pop(TA, TB, B, rng):
    P, ns = TA['n_pat'], TA['n_seeds']
    lv = None
    C0, R0 = functionals(means(TA, np.ones(P), np.ones(ns)), means(TB, np.ones(P), np.ones(ns)), LV)
    names = list(C0)
    bs = np.empty((B, len(names)))
    reads = {q: {k: np.empty((B,) + np.shape(v)) for k, v in R0[q].items()} for q in R0}
    for b in range(B):
        wp = np.bincount(rng.integers(P, size=P), minlength=P).astype(float)
        ws = np.bincount(rng.integers(ns, size=ns), minlength=ns).astype(float)
        C, R = functionals(means(TA, wp, ws), means(TB, wp, ws), LV)
        bs[b] = [C[n] for n in names]
        for q in R:
            for k, v in R[q].items():
                reads[q][k][b] = v
    return names, C0, bs, R0, reads


LV = None


def ci(point, draws):
    return dict(T=float(point), lo=float(np.percentile(draws, 2.5)), hi=float(np.percentile(draws, 97.5)))


def analyze(Z, B, rng):
    """Z: {pop: [(seed, z), ...]} (outcome files) -> tests (fixed sequence), readings, extras, patient counts, grids"""
    global LV
    first = next(iter(Z.values()))[0][1]
    LV = np.array(first['levels'], float)
    per = {}
    for pop in Z:
        TA, TB = tables(Z[pop], list(A_KEYS)), tables(Z[pop], list(B_KEYS))
        names, C0, bs, R0, reads = boot_pop(TA, TB, B, rng)
        per[pop] = dict(names=names, C0=C0, bs=bs, R0=R0, reads=reads, n_pat=TA['n_pat'],
                        extra={k: np.mean([z[k] for _, z in Z[pop]], axis=0) for k in EXTRA})
    pops = list(per)
    names = per[pops[0]]['names']
    bs = np.mean([per[p]['bs'] for p in pops], 0)
    res, alive = {}, True
    for k in TESTS:
        j = names.index(k)
        point = float(np.mean([per[p]['C0'][k] for p in pops]))
        p = (1 + (bs[:, j] <= 0).sum()) / (B + 1)
        st = dict(ci(point, bs[:, j]), p=float(p), per_pop={pp: float(per[pp]['C0'][k]) for pp in pops}, margin=MARGINS[k],
                  tested=alive, rejected=bool(alive and p <= ALPHA), guard=bool(all(per[pp]['C0'][k] > 0 for pp in pops)))
        st['passed'] = bool(st['rejected'] and st['guard'])
        alive = st['rejected']
        res[k] = st
    readings = {}
    for q in per[pops[0]]['R0']:
        readings[q] = {}
        for key in per[pops[0]]['R0'][q]:
            point = np.mean([per[p]['R0'][q][key] for p in pops], 0)
            draws = np.mean([per[p]['reads'][q][key] for p in pops], 0)
            lo = np.percentile(draws, 2.5, axis=0); hi = np.percentile(draws, 97.5, axis=0)
            readings[q][key] = dict(T=np.asarray(point).tolist(), lo=np.asarray(lo).tolist(), hi=np.asarray(hi).tolist(),
                                    per_pop={pp: np.asarray(per[pp]['R0'][q][key]).tolist() for pp in pops})
    extra = {pp: {k: np.asarray(per[pp]['extra'][k]).tolist() for k in EXTRA} for pp in pops}
    return res, readings, extra, {pp: per[pp]['n_pat'] for pp in pops}, dict(levels=LV.tolist(), cs=np.asarray(first['cs']).tolist(), qs=np.asarray(first['qs']).tolist())


def main():
    rd, const_path, out_dir = sys.argv[1:4]
    C = GATE.freeze_gate(const_path)
    levels = tuple(float(l) for l in C['levels']); cs = tuple(float(c) for c in C['cs']); qs = tuple(float(q) for q in C['qs'])
    h = GATE.part22_hash()
    cf = os.path.join(rd, 'cf'); mk = os.path.join(cf, 'SCORED.marker'); summ = os.path.join(cf, 'part22_summary.json')
    crashfix = os.environ.get('PV3_CRASHFIX') == '1'
    if os.path.exists(mk) and not (crashfix and not os.path.exists(summ)):
        raise SystemExit('refused: Part 22 was already scored (%s)' % mk)
    Z, manifest, nrows = {p: [] for p in POPS}, {}, {}
    for pop in POPS:
        for s in C['run_seeds'][pop]:
            for g in range(5):
                for part in ('out', 'dev'):
                    f = os.path.join(cf, 'p22_%s_s%d_g%d_%s.npz' % (pop, s, g, part))
                    if not os.path.exists(f):
                        raise SystemExit('refused: missing %s' % f)
                    z = dict(np.load(f, allow_pickle=False))
                    if str(z.get('part22_hash')) != h:
                        raise SystemExit('refused: %s carries hash %s, not %s' % (f, z.get('part22_hash'), h))
                    if tuple(float(l) for l in z['levels']) != levels or tuple(float(c) for c in z['cs']) != cs or tuple(float(q) for q in z['qs']) != qs:
                        raise SystemExit('refused: %s was run at other grids' % f)
                    for k in KEYS:
                        if k not in z:
                            raise SystemExit('refused: %s lacks %s' % (f, k))
                    if z['A_ll00'].shape != (len(levels), len(cs), len(z['y'])) or z['B_ll00'].shape != (len(levels), len(qs), len(z['y'])):
                        raise SystemExit('refused: %s has the wrong array shapes' % f)
                    manifest[os.path.basename(f)] = hashlib.sha256(open(f, 'rb').read()).hexdigest()
                    if part == 'out':
                        Z[pop].append((s, z))
                        if s == C['run_seeds'][pop][0]:
                            nrows[pop] = nrows.get(pop, 0) + len(z['y'])
    open(mk, 'a').write(json.dumps(dict(part22_hash=h, manifest=manifest)) + '\n')    # every check passed: the single read
    rng = np.random.default_rng(2222)
    res, readings, extra, npat, grids = analyze(Z, B, rng)
    S = dict(tests=res, order=list(TESTS), readings=readings, extra=extra, grids=grids,
             counts={p: dict(n_rows=nrows[p], n_patients=npat[p]) for p in POPS},
             margins=dict(j1=MARGIN_J1, j2=MARGIN_J2, delta=DELTA, d_floor=D_FLOOR), part22_hash=h, manifest=manifest)
    json.dump(S, open(summ, 'w'), indent=1, default=float)
    os.makedirs(out_dir, exist_ok=True)
    shutil.copyfile(summ, os.path.join(out_dir, 'part22_summary.json'))
    print(json.dumps({k: (v['T'], v['lo'], v['hi'], v['p'], v['tested'], v['rejected'], v['guard']) for k, v in res.items()}, default=float))


if __name__ == '__main__':
    main()
