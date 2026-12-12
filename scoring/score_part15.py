"""Part 15 scorer (frozen): consumer matching in ECG. Freeze gate; refuses unless every frozen (direction, seed, group) dev
and out file exists, carries the hash and has the expected keys; writes a one-read marker with a sha256 manifest; computes.

  python score_part15.py <ecg15_dir> <constants.json> <out_dir>

Grid: S and L in {0 src, 1 target 1/16, 2 target all}. Corners from the transferred state: findings re-annotated (0, 2),
boundaries re-annotated (2, 0), both (2, 2). Per-record contrasts averaged within each file; T = equal-weight mean of
file means within a direction, then over the two directions. Bootstrap (10,000): seeds and patients resampled within each
direction, crossed. Fixed sequence at one-sided 0.025 in the order of TESTS (QL, QH, E1, E2, E4, E3); guard: every tested direction on the
hypothesised side (above -margin for non-inferiority). E3 is tested from SVDB to MIT-BIH only (set from the rehearsal).
  QL  D* - C_own, findings, log-loss: ll(v01) - ll(v01r) at (0, 0) > -0.02 nats
  QH  C_perf - D*, findings, log-loss: ll(v01r_own) - ll(v00) at (0, 0) > -0.02 nats
  E1  matched training, accuracy: acc(v00) - acc(v01r_own) at (0, 0) > 0 (the matched consumer against the consumer fitted
      on annotated-finding presence, both on the deployed pipeline)
  E2  matched rule decides right: acc(corner of the matched choice) - acc(other corner) > 0 (choice on DEV at (0, 0):
      boundaries if acc(v10r) > acc(v01r), ties to findings)
  E3  matched minus textbook: acc(matched choice's corner) - acc(textbook choice's corner) > 0 (textbook: v10 vs v01)
  E4  pipeline with findings re-annotated minus the end-to-end model on the target's window labels: acc(v00 at (0, 2)) -
      acc(e2e) > 0
Pre-declared reading (from a post-hoc observation on Parts 12-13, where it held with r = 0.89 over 100 files): does the
over-credit gap measured on DEV, acc(v00) - acc(v01r_own) at (0, 0), predict the matched-training gain on OUT? Spearman
correlation over all (direction, seed, group) files with a 10,000-permutation one-sided p; and the rule "use the matched
consumer if its DEV gap exceeds 0.02, else the annotation-trained one" against always using the matched consumer.
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import hashlib
import json
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import part15_gate as GATE      # noqa: E402

B = 10000
ALPHA = 0.025
DIRS = ('mit2sv', 'sv2mit')
# (name, side, margin, directions); order set from the rehearsal; E3 is tested from SVDB to MIT-BIH only (in the rehearsal
# the textbook and matched rules always agreed from MIT-BIH to SVDB, where E3 is exactly 0), the other direction a reading
TESTS = (('QL', 'greater', 0.02, DIRS), ('QH', 'greater', 0.02, DIRS), ('E1', 'greater', 0.0, DIRS), ('E2', 'greater', 0.0, DIRS),
         ('E4', 'greater', 0.0, DIRS), ('E3', 'greater', 0.0, ('sv2mit',)))
KEYS = ('v00', 'v10', 'v01', 'v11', 'v01r', 'v10r', 'v01r_own', 'v10r_own')
PKEYS = ('v00', 'v10', 'v01', 'v01r', 'v10r', 'v01r_own', 'v10r_own')
READINGS = ('acc_src', 'acc_lab', 'acc_seg', 'acc_both', 'acc_e2e', 'gain_lab_full', 'gain_seg_full', 'credit_lab', 'credit_seg',
            'credit_lab_refit', 'credit_seg_refit', 'cperf_lab', 'BL', 'BH', 'realized_minus_fixed_lab', 'both_minus_e2e', 'src_minus_e2e',
            'abn_src', 'abn_lab', 'abn_e2e')


def boot_dir(rows, B, rng):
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


def T_stat(rows_by_dir, B, rng, side='greater', margin=0.0):
    Ts, bss = {}, []
    for d, rows in rows_by_dir.items():
        T, bs = boot_dir(rows, B, rng); Ts[d] = T; bss.append(bs)
    bs = np.mean(bss, 0); T = float(np.mean(list(Ts.values())))
    p = (1 + ((bs + margin <= 0) if side == 'greater' else (bs - margin >= 0)).sum()) / (B + 1)
    return dict(T=T, lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)), p=float(p), per_dir=Ts)


def acc(z, k, i, j):
    return float((z[k][i, j] == z['y']).mean())


def choice(zd, rule):
    a0 = acc(zd, 'v00', 0, 0)
    if rule == 'matched':
        cs, cl = acc(zd, 'v10r', 0, 0) - a0, acc(zd, 'v01r', 0, 0) - a0
    else:
        cs, cl = acc(zd, 'v10', 0, 0) - a0, acc(zd, 'v01', 0, 0) - a0
    return 'seg' if cs > cl else 'lab'


def corner(zo, step):
    return ((zo['v00'][2, 0] if step == 'seg' else zo['v00'][0, 2]) == zo['y']).astype(float)


def contrast(zo, zd, which):
    y = zo['y']
    c = lambda k, i, j: (zo[k][i, j] == y).astype(float)
    ll = lambda k: -np.log(np.maximum(zo['pr_' + k][np.arange(len(y)), y], 1e-6))
    other = lambda s: 'lab' if s == 'seg' else 'seg'
    e2e = (zo['e2e'] == y).astype(float)
    R = {'QL': lambda: ll('v01') - ll('v01r'), 'QH': lambda: ll('v01r_own') - ll('v00'),
         'E1': lambda: c('v00', 0, 0) - c('v01r_own', 0, 0),
         'E2': lambda: corner(zo, choice(zd, 'matched')) - corner(zo, other(choice(zd, 'matched'))),
         'E3': lambda: corner(zo, choice(zd, 'matched')) - corner(zo, choice(zd, 'textbook')),
         'E4': lambda: c('v00', 0, 2) - e2e,
         'acc_src': lambda: c('v00', 0, 0), 'acc_lab': lambda: c('v00', 0, 2), 'acc_seg': lambda: c('v00', 2, 0),
         'acc_both': lambda: c('v00', 2, 2), 'acc_e2e': lambda: e2e,
         'gain_lab_full': lambda: c('v00', 0, 2) - c('v00', 0, 0), 'gain_seg_full': lambda: c('v00', 2, 0) - c('v00', 0, 0),
         'credit_lab': lambda: c('v01', 0, 0) - c('v00', 0, 0), 'credit_seg': lambda: c('v10', 0, 0) - c('v00', 0, 0),
         'credit_lab_refit': lambda: c('v01r', 0, 0) - c('v00', 0, 0), 'credit_seg_refit': lambda: c('v10r', 0, 0) - c('v00', 0, 0),
         'cperf_lab': lambda: c('v01r', 0, 0) - c('v01r_own', 0, 0), 'BL': lambda: c('v01r', 0, 0) - c('v01', 0, 0),
         'BH': lambda: c('v00', 0, 0) - c('v01r_own', 0, 0),
         'realized_minus_fixed_lab': lambda: (c('v00', 0, 2) - c('v00', 0, 0)) - (c('v01', 0, 0) - c('v00', 0, 0)),
         'both_minus_e2e': lambda: c('v00', 2, 2) - e2e, 'src_minus_e2e': lambda: c('v00', 0, 0) - e2e}
    return R[which]()


def rows_for(Z, which, dirs=None):
    out = {d: [] for d in (dirs or DIRS)}
    for (d, s, g), (zo, zd) in Z.items():
        if d not in out:
            continue
        if which.startswith('abn'):
            sel = zo['y'] != 0
            v = {'abn_src': zo['v00'][0, 0], 'abn_lab': zo['v00'][0, 2], 'abn_e2e': zo['e2e']}[which]
            out[d].append((s, zo['patient'][sel], (v[sel] == zo['y'][sel]).astype(float)))
        else:
            out[d].append((s, zo['patient'], contrast(zo, zd, which)))
    return out


def run_tests(Z, B, rng):
    res, alive = {}, True
    for k, side, margin, dirs in TESTS:
        st = T_stat(rows_for(Z, k, dirs), B, rng, side, margin)
        st['tested'] = alive; st['margin'] = margin; st['dirs'] = list(dirs)
        st['rejected'] = bool(alive and st['p'] <= ALPHA)
        st['guard'] = bool(all(v > -margin for v in st['per_dir'].values()))
        st['passed'] = bool(st['rejected'] and st['guard'])
        alive = st['rejected']
        res[k] = st
    return res


def decisions(Z):
    out = {}
    for d in DIRS:
        for rule in ('matched', 'textbook'):
            lab, hit = [], []
            for (dd, s, g), (zo, zd) in Z.items():
                if dd != d:
                    continue
                ch = choice(zd, rule)
                best = 'seg' if corner(zo, 'seg').mean() > corner(zo, 'lab').mean() else 'lab'
                lab.append(ch == 'lab'); hit.append(ch == best)
            out['%s|%s' % (d, rule)] = dict(findings=float(np.mean(lab)), right=float(np.mean(hit)), n=len(lab))
    return out


def gap_reading(Z, n_perm=10000, seed=15):
    dev, out, rule_minus_matched = [], [], []
    for (d, s, g), (zo, zd) in sorted(Z.items()):
        gd = acc(zd, 'v00', 0, 0) - acc(zd, 'v01r_own', 0, 0); go = acc(zo, 'v00', 0, 0) - acc(zo, 'v01r_own', 0, 0)
        dev.append(gd); out.append(go)
        rule_minus_matched.append(0.0 if gd > 0.02 else -go)     # the rule uses the annotation-trained consumer when the gap is small
    dev, out = np.array(dev), np.array(out)
    rk = lambda v: np.argsort(np.argsort(v)).astype(float)
    ok = dev.std() > 0 and out.std() > 0
    r = float(np.corrcoef(rk(dev), rk(out))[0, 1]) if ok else 0.0
    rng = np.random.default_rng(seed)
    null = np.array([np.corrcoef(rk(dev), rk(rng.permutation(out)))[0, 1] for _ in range(n_perm)]) if ok else np.zeros(1)
    return dict(spearman=r, p=float((1 + (null >= r).sum()) / (len(null) + 1)), n_files=len(dev), dev_gap_mean=float(dev.mean()),
                out_gain_mean=float(out.mean()), rule_fires=int((dev > 0.02).sum()), rule_minus_matched=float(np.mean(rule_minus_matched)))


def main():
    ed, const_path, out_dir = sys.argv[1:4]
    C = GATE.freeze_gate(const_path, check_artifacts=False)
    h = GATE.part15_hash()
    cf = os.path.join(ed, 'cf'); mk = os.path.join(cf, 'SCORED.marker'); summ = os.path.join(cf, 'part15_summary.json')
    crashfix = os.environ.get('PV3_CRASHFIX') == '1'
    if os.path.exists(mk) and not (crashfix and not os.path.exists(summ)):
        raise SystemExit('refused: Part 15 was already scored (%s)' % mk)
    Z, manifest = {}, {}
    for d in DIRS:
        for s in C['run_seeds'][d]:
            for g in range(5):
                zz = []
                for part in ('out', 'dev'):
                    f = os.path.join(cf, 'ecg15_%s_s%d_g%d_%s.npz' % (d, s, g, part))
                    if not os.path.exists(f):
                        raise SystemExit('refused: missing %s' % f)
                    z = dict(np.load(f))
                    if str(z.get('part15_hash')) != h:
                        raise SystemExit('refused: %s carries hash %s, not %s' % (f, z.get('part15_hash'), h))
                    for k in KEYS:
                        if k not in z or z[k].shape != (3, 3, len(z['y'])):
                            raise SystemExit('refused: %s lacks %s or has the wrong shape' % (f, k))
                    for k in PKEYS:
                        if 'pr_' + k not in z:
                            raise SystemExit('refused: %s lacks pr_%s' % (f, k))
                    manifest[os.path.basename(f)] = hashlib.sha256(open(f, 'rb').read()).hexdigest()
                    zz.append(z)
                Z[d, s, g] = tuple(zz)
    open(mk, 'a').write(json.dumps(dict(part15_hash=h, manifest=manifest)) + '\n')    # every check passed: the single read
    rng = np.random.default_rng(1515)
    res = run_tests(Z, B, rng)
    rd = {k: T_stat(rows_for(Z, k), B, rng) for k in READINGS}
    for k, _, _, _ in TESTS:
        if not res[k]['tested']:
            rd[k.lower() + '_untested'] = T_stat(rows_for(Z, k), B, rng)
    rd['e3_both'] = T_stat(rows_for(Z, 'E3'), B, rng)               # both directions, as a reading
    counts = {d: dict(n_windows=int(sum(len(zo['y']) for (dd, s, g), (zo, zd) in Z.items() if dd == d and s == C['run_seeds'][d][0])),
                      n_patients=int(len(np.unique(np.concatenate([zo['patient'] for (dd, s, g), (zo, zd) in Z.items()
                                                                   if dd == d and s == C['run_seeds'][d][0]])))),
                      det_f1=[float(np.mean([zo['seg_f1'][i] for (dd, s, g), (zo, zd) in Z.items() if dd == d])) for i in range(3)],
                      beat_acc=[float(np.mean([zo['beat_acc'][i] for (dd, s, g), (zo, zd) in Z.items() if dd == d])) for i in range(3)])
              for d in DIRS}
    S = dict(tests=res, readings=rd, decisions=decisions(Z), counts=counts, gap=gap_reading(Z), part15_hash=h, manifest=manifest)
    json.dump(S, open(summ, 'w'), indent=1, default=float)
    os.makedirs(out_dir, exist_ok=True)
    shutil.copyfile(summ, os.path.join(out_dir, 'part15_summary.json'))
    print(json.dumps({k: (v['T'], v['lo'], v['hi'], v['p'], v['tested'], v['rejected'], v['guard']) for k, v in res.items()}, default=float))


if __name__ == '__main__':
    main()
