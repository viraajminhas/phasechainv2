"""Part 19 scorer (frozen): the proposition at known reliability. Freeze gate; refuses unless every frozen (population,
seed, group) dev and out file exists, carries the hash, was run at the frozen levels and has the expected keys; writes a
one-read marker with a sha256 manifest; computes.

  python score_part19.py <runs_dir> <constants.json> <out_dir>

Per population: the mean score of each (consumer, input) pair at each level, a mean over outcome rows within a (seed,
group) file and then an equal-weight mean over files; from them the credits C_own = A(f0, Z) - A(f0, X),
C_perf = A(fj, Z) - A(fj, X), D* = A(fj, Z) - A(f0, X); the ratios r_own = C_own / D* and r_perf = D* / C_perf (the
proposition: both equal lambda); and the geometric-mean ratio sqrt(C_own C_perf) / D* (the proposition: 1). Every
contrast is a function of these per-population quantities; T = equal-weight mean over the five populations. Bootstrap
(10,000): seeds and patients resampled within each population, crossed (Part 15's scheme), every functional recomputed
per replicate; one-sided p = share of replicates at or below 0. Fixed sequence at one-sided 0.025 in the order of TESTS;
guard: every population's point estimate above 0; a test passes only if it is rejected AND its guard holds.
  V0  least-squares positive control: DELTA_LS - D*-weighted mean over levels of (|r_own - lambda| + |r_perf - lambda|) / 2 > 0,
      with the least-squares consumers and score (the case the proposition covers exactly)
  V1  dose response, the paper's consumer in log-loss: the least-squares slope of r_own on lambda over the levels minus
      SLOPE_FLOOR > 0 (at least half the proposition's slope of 1)
  V2  lower bound calibrated: DELTA_OWN - D*-weighted mean over levels of |r_own - lambda| > 0 (log-loss)
  V3  upper bound calibrated: DELTA_PERF - D*-weighted mean over levels of |r_perf - lambda| > 0 (log-loss)
  V4  geometric mean recovers D*: log(1 + GAMMA) - D*-weighted mean over levels of |log(sqrt(C_own C_perf) / D*)| > 0 (log-loss)
Readings at every level: r_own, r_perf, the geometric-mean ratio and the credits in log-loss, least-squares score and
accuracy; slopes and intercepts of r_own and r_perf on lambda; realized reliability; coefficient-norm ratios; the share
of (population, level) cells where a ratio exceeds 1 (an ordering violation).
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import hashlib
import json
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import part19_gate as GATE      # noqa: E402

B = 10000
ALPHA = 0.025
POPS = ('icbhi', 'hflung', 'sprsound', 'mitdb', 'svdb')
DELTA_LS = 0.10                 # tolerances and order set from the rehearsal (validation patients) before the freeze; see
DELTA_OWN = 0.10                # docs/prereg_part19.txt, disclosures 5 and 6
DELTA_PERF = 0.10
GAMMA = 0.25
SLOPE_FLOOR = 0.5               # V1: the dose response must be at least half the proposition's slope of 1
TESTS = ('V0', 'V1', 'V4', 'V2', 'V3')
MARGINS = {'V0': DELTA_LS, 'V1': SLOPE_FLOOR, 'V2': DELTA_OWN, 'V3': DELTA_PERF, 'V4': GAMMA}
PAIRS = ('00', '01', '10', '11')
QUANT = tuple(q + pr for q in ('ll', 'ls', 'ac') for pr in PAIRS)
EXTRA = ('lam_hat', 'coef_ratio', 'coef_ratio_ls')
KEYS = QUANT + EXTRA + ('levels', 'patient', 'y')
EPS = 1e-9


def tables(files):
    """files: [(seed, z)] of one population -> per-patient sums A [n_quant, F, L, P], counts N [F, P], seed index per file"""
    pats = sorted(set(np.concatenate([z['patient'] for _, z in files]).tolist()))
    pid = {p: i for i, p in enumerate(pats)}
    seeds = sorted({s for s, _ in files})
    L, F, P = len(files[0][1]['levels']), len(files), len(pats)
    A = np.zeros((len(QUANT), F, L, P)); N = np.zeros((F, P))
    for f, (s, z) in enumerate(files):
        ix = np.array([pid[p] for p in z['patient']])
        np.add.at(N[f], ix, 1)
        for qi, q in enumerate(QUANT):
            for k in range(L):
                np.add.at(A[qi, f, k], ix, z[q][k])
    return dict(A=A, N=N, cs=np.array([seeds.index(s) for s, _ in files]), n_seeds=len(seeds), n_pat=P,
                levels=np.array(files[0][1]['levels'], float), extra={k: np.array([z[k] for _, z in files]) for k in EXTRA})


def means(T, wp, ws):
    """patient-weighted file means, then seed-weighted equal-weight mean over files -> [n_quant, L]"""
    den = T['N'] @ wp
    m = (T['A'] @ wp) / np.maximum(den, EPS)[None, :, None]
    w = ws[T['cs']] * (den > 0)
    return (m * w[None, :, None]).sum(1) / max(w.sum(), EPS)


def sdiv(a, b):
    return a / np.where(np.abs(b) < EPS, EPS, b)


def slope(x, y):
    xc = x - x.mean()
    return float((xc * (y - y.mean())).sum() / (xc ** 2).sum())


def functionals(m, lv):
    """credits, ratios and the calibration errors. The errors are means over levels weighted by D* at each level (weights
    D*_k / sum D*, negative D* given weight 0): under the proposition every error is 0 whatever the weights; the weights
    keep a level whose credits are near zero (a ratio of two small numbers) from dominating the statistic."""
    R = {}
    for q in ('ll', 'ls', 'ac'):
        i = lambda pr: QUANT.index(q + pr)
        own = m[i('01')] - m[i('00')]; perf = m[i('11')] - m[i('10')]; ds = m[i('11')] - m[i('00')]
        ro, rp = sdiv(own, ds), sdiv(ds, perf)
        gm = sdiv(np.sqrt(np.maximum(own * perf, 0.0)), ds)
        so, sp = slope(lv, ro), slope(lv, rp)
        w = np.maximum(ds, 0.0); w = w / max(w.sum(), EPS)
        R[q] = dict(own=own, perf=perf, dstar=ds, dstar_rel=sdiv(ds, np.full_like(ds, ds[0])), r_own=ro, r_perf=rp, gm=gm,
                    slope_own=so, slope_perf=sp, icpt_own=float(ro.mean() - so * lv.mean()), icpt_perf=float(rp.mean() - sp * lv.mean()),
                    err_own=float((w * np.abs(ro - lv)).sum()), err_perf=float((w * np.abs(rp - lv)).sum()),
                    err_gm=float((w * np.abs(np.log(np.maximum(gm, 1e-6)))).sum()), viol=float(np.mean((ro > 1) | (rp > 1))))
    ll, ls = R['ll'], R['ls']
    C = {'V0': DELTA_LS - 0.5 * (ls['err_own'] + ls['err_perf']), 'V1': ll['slope_own'] - SLOPE_FLOOR, 'V2': DELTA_OWN - ll['err_own'],
         'V3': DELTA_PERF - ll['err_perf'], 'V4': float(np.log1p(GAMMA)) - ll['err_gm']}
    return C, R


def boot_pop(T, B, rng):
    P, ns, lv = T['n_pat'], T['n_seeds'], T['levels']
    C0, R0 = functionals(means(T, np.ones(P), np.ones(ns)), lv)
    names = list(C0)
    bs = np.empty((B, len(names)))
    reads = {q: {k: np.empty((B,) + np.shape(v)) for k, v in R0[q].items()} for q in R0}
    for b in range(B):
        wp = np.bincount(rng.integers(P, size=P), minlength=P).astype(float)
        ws = np.bincount(rng.integers(ns, size=ns), minlength=ns).astype(float)
        C, R = functionals(means(T, wp, ws), lv)
        bs[b] = [C[n] for n in names]
        for q in R:
            for k, v in R[q].items():
                reads[q][k][b] = v
    return names, C0, bs, R0, reads


def ci(point, draws):
    return dict(T=float(point), lo=float(np.percentile(draws, 2.5)), hi=float(np.percentile(draws, 97.5)))


def analyze(Z, B, rng):
    """Z: {pop: [(seed, z), ...]} (outcome files) -> tests (fixed sequence), readings, extras, patient counts, levels"""
    per = {}
    for pop in Z:
        T = tables(Z[pop])
        names, C0, bs, R0, reads = boot_pop(T, B, rng)
        per[pop] = dict(names=names, C0=C0, bs=bs, R0=R0, reads=reads, levels=T['levels'], n_pat=T['n_pat'],
                        extra={k: T['extra'][k].mean(0) for k in EXTRA})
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
    for q in ('ll', 'ls', 'ac'):
        readings[q] = {}
        for key in per[pops[0]]['R0'][q]:
            point = np.mean([per[p]['R0'][q][key] for p in pops], 0)
            draws = np.mean([per[p]['reads'][q][key] for p in pops], 0)
            if np.ndim(point) == 0:
                readings[q][key] = dict(ci(point, draws), per_pop={pp: float(per[pp]['R0'][q][key]) for pp in pops})
            else:
                readings[q][key] = [dict(ci(point[k], draws[:, k]), per_pop={pp: float(per[pp]['R0'][q][key][k]) for pp in pops})
                                    for k in range(len(point))]
    extra = {pp: {k: per[pp]['extra'][k].tolist() for k in EXTRA} for pp in pops}
    return res, readings, extra, {pp: per[pp]['n_pat'] for pp in pops}, per[pops[0]]['levels'].tolist()


def main():
    rd, const_path, out_dir = sys.argv[1:4]
    C = GATE.freeze_gate(const_path)
    levels = tuple(float(l) for l in C['levels'])
    h = GATE.part19_hash()
    cf = os.path.join(rd, 'cf'); mk = os.path.join(cf, 'SCORED.marker'); summ = os.path.join(cf, 'part19_summary.json')
    crashfix = os.environ.get('PV3_CRASHFIX') == '1'
    if os.path.exists(mk) and not (crashfix and not os.path.exists(summ)):
        raise SystemExit('refused: Part 19 was already scored (%s)' % mk)
    Z, manifest, nrows = {p: [] for p in POPS}, {}, {}
    for pop in POPS:
        for s in C['run_seeds'][pop]:
            for g in range(5):
                for part in ('out', 'dev'):
                    f = os.path.join(cf, 'p19_%s_s%d_g%d_%s.npz' % (pop, s, g, part))
                    if not os.path.exists(f):
                        raise SystemExit('refused: missing %s' % f)
                    z = dict(np.load(f, allow_pickle=False))
                    if str(z.get('part19_hash')) != h:
                        raise SystemExit('refused: %s carries hash %s, not %s' % (f, z.get('part19_hash'), h))
                    if tuple(float(l) for l in z['levels']) != levels:
                        raise SystemExit('refused: %s was run at levels %s' % (f, z['levels']))
                    for k in KEYS:
                        if k not in z:
                            raise SystemExit('refused: %s lacks %s' % (f, k))
                    if z['ll00'].shape != (len(levels), len(z['y'])):
                        raise SystemExit('refused: %s has the wrong ll00 shape' % f)
                    manifest[os.path.basename(f)] = hashlib.sha256(open(f, 'rb').read()).hexdigest()
                    if part == 'out':
                        Z[pop].append((s, z))
                        if s == C['run_seeds'][pop][0]:
                            nrows[pop] = nrows.get(pop, 0) + len(z['y'])
    open(mk, 'a').write(json.dumps(dict(part19_hash=h, manifest=manifest)) + '\n')    # every check passed: the single read
    rng = np.random.default_rng(1919)
    res, readings, extra, npat, lv = analyze(Z, B, rng)
    S = dict(tests=res, order=list(TESTS), readings=readings, extra=extra, levels=lv,
             counts={p: dict(n_rows=nrows[p], n_patients=npat[p]) for p in POPS},
             tolerances=dict(ls=DELTA_LS, own=DELTA_OWN, perf=DELTA_PERF, gamma=GAMMA), part19_hash=h, manifest=manifest)
    json.dump(S, open(summ, 'w'), indent=1, default=float)
    os.makedirs(out_dir, exist_ok=True)
    shutil.copyfile(summ, os.path.join(out_dir, 'part19_summary.json'))
    print(json.dumps({k: (v['T'], v['lo'], v['hi'], v['p'], v['tested'], v['rejected'], v['guard']) for k, v in res.items()}, default=float))


if __name__ == '__main__':
    main()
