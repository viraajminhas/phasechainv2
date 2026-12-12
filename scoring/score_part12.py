"""Part 12 scorer (frozen). Freeze gate; refuses unless every frozen (direction, seed, group) dev and out file exists,
carries the hash and has the expected keys and shapes; only then writes <crosspop>/cf/SCORED.marker (with a sha256
manifest) and computes. Summary next to the marker and copied to <out_dir>; a logged crash fix (PV3_CRASHFIX=1) may
re-run only while that summary does not exist.

  python score_part12.py <crosspop_dir> <constants.json> <out_dir>

Grid index: 0 = source model, 1..5 = target fractions 1/16 .. 1 (5 = all of FIT_g). Accuracy per labelled outcome
recording; per-recording contrasts averaged within each (direction, seed, group) file; T = equal-weight mean of the
file means within a direction, then the equal-weight mean of the two directions. Bootstrap (10,000): seeds and patients
(clusters) resampled within each direction, crossed; one-sided p = (1 + replicates on the null side) / (B + 1).
Fixed sequence at one-sided 0.025 in the order R1, R5, R4, R2, R3 (each tested only if the previous rejected; the
order puts the strongest rehearsal effects first). R1 and R5 pool the two population directions with the guard that both
directions' point estimates have the hypothesised sign; R2, R3 and R4 are tested in the adults-to-children direction only
(the rehearsal showed the false ceiling there and not in the reverse direction, where the transferred labeller's output
stays informative), with the other direction reported as a reading:
  R1 stakes: re-annotating findings on all target patients beats re-annotating boundaries on all:
     acc(S_src, L_1) - acc(S_1, L_src) > 0.
  R2 false ceiling: the fixed-consumer credit of labelling at the transferred state under-predicts the realized gain of
     finding re-annotation: [acc(S_src, L_1) - acc(S_src, L_src)] - [acc(v01 at src,src) - acc(S_src, L_src)] > 0.
  R3 misdirection: ceiling analysis decided on DEV_g at the transferred state (seg if credit_seg > credit_lab, ties lab)
     realizes less on OUT_g than always re-annotating findings: realized(choice, full re-annotation) - realized(lab) < 0.
  R4 the fix: refitting the label model on annotated-finding presence restores a positive credit:
     [acc(v01r) - acc(v00)] - [acc(v01) - acc(v00)] at (src, src) > 0.
  R5 the matched rule decides right: with both label models refit on their substituted input, labelling's credit exceeds
     segmentation's at the transferred state: [acc(v01r) - acc(v00)] - [acc(v10r) - acc(v00)] > 0.
Bracket readings per step: C_own = fixed credit, D* = refit credit, C_perf = acc(refit on substituted) - acc(refit on own);
the proposition C_own <= D* <= C_perf is checked as the readings bracket_lo = D* - C_own and bracket_hi = C_perf - D*.
Readings with intervals: the four corner accuracies and abnormal-record recalls, credits (fixed and refit), the gains of
1/16 re-annotation of each step, the interaction M11 - M10 - M01 + M00 at the transferred state, the bracket reading
refit credit minus realized gain (the refit credit is expected to be an upper bound), S_src's event F1 against S_1's, the
share of files where ceiling analysis chose seg, the share where a 1/16 pilot (larger realized gain at 1/16) named
findings, and set-level screening readings per file (abnormal AUROC and specificity at 95% sensitivity from
1 - P(Normal); intervals from a bootstrap over files within each direction, averaged over directions).
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import hashlib
import json
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import part12_gate as GATE      # noqa: E402

B = 10000
ALPHA = 0.025
IGN = -100
NO = 6
DIRS = ('hf2spr', 'spr2hf')
EXTRA = ('spr2ext',)                 # readings only: no test, no guard
TESTS = (('R1', 'greater', DIRS), ('R5', 'greater', DIRS), ('R4', 'greater', ('hf2spr',)), ('R2', 'greater', ('hf2spr',)),
         ('R3', 'less', ('hf2spr',)))
KEYS = ('v00', 'v10', 'v01', 'v01r', 'v11', 'v10r', 'v10r_own', 'v01r_own')
READINGS = ('acc_src', 'acc_lab', 'acc_seg', 'acc_both', 'credit_seg', 'credit_lab', 'credit_lab_refit', 'gain_lab16', 'gain_seg16',
            'seg16_vs_seg1_given_lab1', 'src_vs_seg1_given_lab1', 'gain_lab_full', 'gain_seg_full', 'interaction', 'refit_minus_realized',
            'credit_seg_refit', 'cperf_lab', 'cperf_seg', 'bracket_lo_lab', 'bracket_hi_lab', 'bracket_lo_seg', 'bracket_hi_seg')


def boot_dir(rows, B, rng):
    """rows: [(seed, patients, per-record values)]; returns (T, bootstrap replicates)."""
    allp = np.unique(np.concatenate([r[1] for r in rows]))
    pid = {p: i for i, p in enumerate(allp)}
    seeds = sorted({r[0] for r in rows})
    S = np.zeros((len(rows), len(allp))); N = np.zeros_like(S)
    for j, (sd, pat, d) in enumerate(rows):
        ix = np.array([pid[p] for p in pat])
        np.add.at(S[j], ix, d); np.add.at(N[j], ix, 1)
    cs = np.array([seeds.index(r[0]) for r in rows])
    T = float(np.mean(S.sum(1) / np.maximum(N.sum(1), 1)))
    bs = np.empty(B)
    for b in range(B):
        ws = np.bincount(rng.integers(len(seeds), size=len(seeds)), minlength=len(seeds))[cs]
        wp = np.bincount(rng.integers(len(allp), size=len(allp)), minlength=len(allp))
        den = (N * wp).sum(1)
        v = np.where(den > 0, (S * wp).sum(1) / np.maximum(den, 1e-9), 0.0)
        bs[b] = (v * ws).sum() / max(ws.sum(), 1)
    return T, bs


def T_stat(rows_by_dir, B, rng, side='greater'):
    Ts, bss = {}, []
    for d, rows in rows_by_dir.items():
        T, bs = boot_dir(rows, B, rng); Ts[d] = T; bss.append(bs)
    bs = np.mean(bss, 0); T = float(np.mean(list(Ts.values())))
    p = (1 + ((bs <= 0) if side == 'greater' else (bs >= 0)).sum()) / (B + 1)
    return dict(T=T, lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)), p=float(p), per_dir=Ts)


def correct(z, key, i, j):
    return (z[key][i, j] == z['y']).astype(float)


def contrast(zo, zd, which):
    c = lambda k, i, j: correct(zo, k, i, j)
    if which == 'R1':
        return c('v00', 0, 5) - c('v00', 5, 0)
    if which == 'R2':
        return (c('v00', 0, 5) - c('v00', 0, 0)) - (c('v01', 0, 0) - c('v00', 0, 0))
    if which == 'R3':
        okd = zd['y'] != IGN
        cs = ((zd['v10'][0, 0] == zd['y']).astype(float) - (zd['v00'][0, 0] == zd['y']).astype(float))[okd].mean()
        cl = ((zd['v01'][0, 0] == zd['y']).astype(float) - (zd['v00'][0, 0] == zd['y']).astype(float))[okd].mean()
        chosen = c('v00', 5, 0) if cs > cl else c('v00', 0, 5)
        return chosen - c('v00', 0, 5)
    if which == 'R4':
        return (c('v01r', 0, 0) - c('v00', 0, 0)) - (c('v01', 0, 0) - c('v00', 0, 0))
    if which == 'R5':
        return c('v01r', 0, 0) - c('v10r', 0, 0)
    R = {'acc_src': lambda: c('v00', 0, 0), 'acc_lab': lambda: c('v00', 0, 5), 'acc_seg': lambda: c('v00', 5, 0),
         'acc_both': lambda: c('v00', 5, 5), 'credit_seg': lambda: c('v10', 0, 0) - c('v00', 0, 0),
         'credit_lab': lambda: c('v01', 0, 0) - c('v00', 0, 0), 'credit_lab_refit': lambda: c('v01r', 0, 0) - c('v00', 0, 0),
         'gain_lab16': lambda: c('v00', 0, 1) - c('v00', 0, 0), 'gain_seg16': lambda: c('v00', 1, 0) - c('v00', 0, 0),
         'seg16_vs_seg1_given_lab1': lambda: c('v00', 1, 5) - c('v00', 5, 5), 'src_vs_seg1_given_lab1': lambda: c('v00', 0, 5) - c('v00', 5, 5),
         'gain_lab_full': lambda: c('v00', 0, 5) - c('v00', 0, 0), 'gain_seg_full': lambda: c('v00', 5, 0) - c('v00', 0, 0),
         'interaction': lambda: c('v11', 0, 0) - c('v10', 0, 0) - c('v01', 0, 0) + c('v00', 0, 0),
         'credit_seg_refit': lambda: c('v10r', 0, 0) - c('v00', 0, 0),
         'cperf_lab': lambda: c('v01r', 0, 0) - c('v01r_own', 0, 0), 'cperf_seg': lambda: c('v10r', 0, 0) - c('v10r_own', 0, 0),
         'bracket_lo_lab': lambda: c('v01r', 0, 0) - c('v01', 0, 0), 'bracket_hi_lab': lambda: c('v00', 0, 0) - c('v01r_own', 0, 0),
         'bracket_lo_seg': lambda: c('v10r', 0, 0) - c('v10', 0, 0), 'bracket_hi_seg': lambda: c('v00', 0, 0) - c('v10r_own', 0, 0),
         'refit_minus_realized': lambda: c('v01r', 0, 0) - c('v00', 0, 5)}
    return R[which]()


def abn(z, i, j):
    y = z['y']; sel = (y != IGN) & (y != 0)
    return (z['v00'][i, j][sel] == y[sel]).astype(float), sel


def rows_for(Z, which, dirs=None):
    out = {d: [] for d in (dirs or DIRS)}
    for (d, s, g), (zo, zd) in Z.items():
        if d not in out:
            continue
        ok = zo['y'] != IGN
        out[d].append((s, zo['patient'][ok], contrast(zo, zd, which)[ok]))
    return out


def screening(z, i, j):
    """set-level: abnormal AUROC and specificity at 95% sensitivity from score 1 - P(Normal) at grid cell (i, j)."""
    y = z['y']; ok = y != IGN
    sc = 1.0 - z['p00'][i, j][ok, 0]; lab = (y[ok] != 0).astype(int)
    if lab.min() == lab.max():
        return float('nan'), float('nan')
    order = np.argsort(-sc); lab_s = lab[order]
    tp = np.cumsum(lab_s); fp = np.cumsum(1 - lab_s)
    sens = tp / lab.sum(); spec = 1 - fp / (1 - lab).sum()
    spec95 = float(spec[sens >= 0.95].max()) if (sens >= 0.95).any() else 0.0
    pos, neg = sc[lab == 1], sc[lab == 0]
    auc = float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())
    return auc, spec95


def screening_summary(Z, rng, B=2000, dirs=DIRS):
    out = {}
    for name, (i, j) in (('src', (0, 0)), ('lab', (0, 5)), ('seg', (5, 0)), ('both', (5, 5))):
        for m, metric in enumerate(('auroc', 'spec95')):
            per = {d: np.array([screening(zo, i, j)[m] for (dd, s, g), (zo, zd) in Z.items() if dd == d]) for d in dirs}
            per = {d: v[~np.isnan(v)] for d, v in per.items()}
            T = float(np.mean([v.mean() for v in per.values()]))
            bs = np.mean([v[rng.integers(len(v), size=(B, len(v)))].mean(1) for v in per.values()], 0)
            out['%s_%s' % (metric, name)] = dict(T=T, lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)),
                                                 per_dir={d: float(v.mean()) for d, v in per.items()})
    return out


def rows_abn(Z, i, j, dirs=None):
    out = {d: [] for d in (dirs or DIRS)}
    for (d, s, g), (zo, zd) in Z.items():
        if d not in out:
            continue
        v, sel = abn(zo, i, j)
        out[d].append((s, zo['patient'][sel], v))
    return out


def load_checked(path, h):
    z = dict(np.load(path))
    assert str(z.get('part12_hash')) == h, '%s carries hash %s, frozen %s' % (path, z.get('part12_hash'), h)
    n = len(z['y'])
    for k in KEYS:
        assert k in z and z[k].shape == (NO, NO, n), (path, k)
    for k in ('patient', 'split', 'idx'):
        assert z[k].shape == (n,), (path, k)
    assert z['p00'].shape[:3] == (NO, NO, n), (path, 'p00')
    assert z['seg_f1'].shape == (NO,) and z['lab_type_acc'].shape == (NO,), path
    return z


def sha256(path):
    return hashlib.sha256(open(path, 'rb').read()).hexdigest()


def main():
    cdir, const_path, out_dir = sys.argv[1:4]
    C = GATE.freeze_gate(const_path, check_artifacts=False)
    h = GATE.part12_hash()
    cf = os.path.join(cdir, 'cf'); mk = os.path.join(cf, 'SCORED.marker'); summ = os.path.join(cf, 'part12_summary.json')
    if os.path.exists(mk) and not (os.environ.get('PV3_CRASHFIX') == '1' and not os.path.exists(summ)):
        raise SystemExit('refused: outcomes were already scored (%s)' % mk)
    keys = [(d, s, g) for d in DIRS + EXTRA for s in C['run_seeds'][d] for g in range(5)]
    files = {k: (os.path.join(cf, 'crosspop_%s_s%d_g%d_out.npz' % k), os.path.join(cf, 'crosspop_%s_s%d_g%d_dev.npz' % k)) for k in keys}
    missing = [k for k, (fo, fd) in files.items() if not (os.path.exists(fo) and os.path.exists(fd))]
    if missing:
        raise SystemExit('refused: outcome files missing for %s' % missing[:5])
    Z = {k: (load_checked(fo, h), load_checked(fd, h)) for k, (fo, fd) in files.items()}
    for d in DIRS + EXTRA:                           # the same outcome records for every seed within a direction
        s0 = C['run_seeds'][d][0]
        for s in C['run_seeds'][d]:
            assert sorted(np.concatenate([Z[d, s, g][0]['idx'] for g in range(5)]).tolist()) == \
                sorted(np.concatenate([Z[d, s0, g][0]['idx'] for g in range(5)]).tolist())
            assert (Z[d, s, 0][0]['split'] != 1).all() or d == 'spr2hf'
    manifest = {os.path.basename(f): sha256(f) for pair in files.values() for f in pair}
    open(mk, 'a').write(json.dumps(dict(part12_hash=h, manifest=manifest)) + '\n')   # every check passed: the single read
    rng = np.random.default_rng(1212)
    Zx = {k: v for k, v in Z.items() if k[0] in EXTRA}
    Z = {k: v for k, v in Z.items() if k[0] in DIRS}
    res, alive = {}, True
    for k, side, dirs in TESTS:
        st = T_stat(rows_for(Z, k, dirs), B, rng, side)
        st['dirs'] = list(dirs)
        st['tested'] = alive
        st['rejected'] = bool(alive and st['p'] <= ALPHA)
        st['guard'] = bool(all((v > 0) if side == 'greater' else (v < 0) for v in st['per_dir'].values()))
        st['passed'] = bool(st['rejected'] and st['guard'])
        alive = st['rejected']
        res[k] = st
    rd = {k: T_stat(rows_for(Z, k), B, rng) for k in READINGS}
    for k in ('R2', 'R3', 'R4'):                                   # both directions, as readings
        rd[k.lower() + '_both'] = T_stat(rows_for(Z, k), B, rng)
    for name, (i, j) in (('abn_src', (0, 0)), ('abn_lab', (0, 5)), ('abn_seg', (5, 0)), ('abn_both', (5, 5))):
        rd[name] = T_stat(rows_abn(Z, i, j), B, rng)
    rd.update(screening_summary(Z, rng))
    rx = {k: T_stat(rows_for(Zx, k, EXTRA), B, rng) for k in ('R1', 'R2', 'R3', 'R4', 'R5') + READINGS}
    for name, (i, j) in (('abn_src', (0, 0)), ('abn_lab', (0, 5)), ('abn_seg', (5, 0)), ('abn_both', (5, 5))):
        rx[name] = T_stat(rows_abn(Zx, i, j, EXTRA), B, rng)
    rx.update(screening_summary(Zx, rng, dirs=EXTRA))
    ZA = {**Z, **Zx}
    choice_seg = {d: float(np.mean([contrast(zo, zd, 'R3')[zo['y'] != IGN].mean() < 0 for (dd, s, g), (zo, zd) in ZA.items() if dd == d]))
                  for d in DIRS + EXTRA}
    pilot_lab = {d: float(np.mean([contrast(zo, zd, 'gain_lab16')[zo['y'] != IGN].mean() > contrast(zo, zd, 'gain_seg16')[zo['y'] != IGN].mean()
                                   for (dd, s, g), (zo, zd) in ZA.items() if dd == d])) for d in DIRS + EXTRA}
    segf1 = {d: dict(src=float(np.mean([zo['seg_f1'][0] for (dd, s, g), (zo, zd) in ZA.items() if dd == d])),
                     full=float(np.mean([zo['seg_f1'][5] for (dd, s, g), (zo, zd) in ZA.items() if dd == d]))) for d in DIRS + EXTRA}
    counts = {d: dict(n_records=int(sum((zo['y'] != IGN).sum() for (dd, s, g), (zo, zd) in ZA.items() if dd == d and s == C['run_seeds'][d][0])),
                      n_patients=int(len(np.unique(np.concatenate([zo['patient'][zo['y'] != IGN] for (dd, s, g), (zo, zd) in ZA.items()
                                                                   if dd == d and s == C['run_seeds'][d][0]]))))) for d in DIRS + EXTRA}
    S = dict(tests=res, readings=rd, readings_ext=rx, choice_seg=choice_seg, pilot_lab=pilot_lab, seg_f1=segf1, counts=counts,
             part12_hash=h, manifest=manifest)
    tmp = summ + '.tmp'; json.dump(S, open(tmp, 'w'), indent=1, default=float); os.replace(tmp, summ)
    os.makedirs(out_dir, exist_ok=True); shutil.copy(summ, os.path.join(out_dir, 'part12_summary.json'))
    print(json.dumps({k: (v['T'], v['lo'], v['hi'], v['p'], v['tested'], v['rejected'], v['guard']) for k, v in res.items()}, default=float))


if __name__ == '__main__':
    main()
