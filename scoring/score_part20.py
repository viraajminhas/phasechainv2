"""Part 20 scorer (frozen): a third ECG population. Freeze gate; refuses unless every frozen (direction, seed, group) dev
and out file exists, carries the hash and has the expected keys; writes a one-read marker with a sha256 manifest; computes.

  python score_part20.py <ecg20_dir> <constants.json> <out_dir>

Part 15's grid and statistic (score_part15.T_stat, the frozen crossed bootstrap): S and L in {0 src, 1 target 1/16, 2
target all}; per-window contrasts averaged within each file; T = equal-weight mean of file means within a direction, then
over the directions tested. Bootstrap (10,000): seeds and patients resampled within each direction, crossed. Fixed sequence
at one-sided 0.025 in the order of TESTS; guard: every tested direction on the hypothesised side (above -margin for the
non-inferiority tests QL, QH, S1). Directions: mit2inc, sv2inc, inc2mit, inc2sv (INCART as target and as source).
  QL  D* - C_own, findings, log-loss: ll(v01) - ll(v01r) at (0, 0) > -0.02 nats
  QH  C_perf - D*, findings, log-loss: ll(v01r_own) - ll(v00) at (0, 0) > -0.02 nats
  E1  matched training, accuracy: acc(v00) - acc(v01r_own) at (0, 0) > 0
  S1  safe training (Part 17's rule, pre-registered here in a natural setting): on DEV keep the matched consumer v00 if its
      accuracy is at least the status quo's (v01r_own, the consumer fitted on annotated-finding presence read on the
      deployed pipeline), else the status quo; the chosen consumer minus the status quo on OUT > -0.02 (non-inferiority)
  E2  matched rule decides right: acc(corner of the matched choice) - acc(other corner) > 0 (choice on DEV at (0, 0):
      boundaries if acc(v10r) > acc(v01r), ties to findings)
  E4  pipeline with findings re-annotated minus the end-to-end model on the target's window labels: acc(v00 at (0, 2)) -
      acc(e2e) > 0
Reading only: E3, matched minus textbook choice (acc(matched choice's corner) - acc(textbook choice's corner); textbook:
v10 vs v01), in every direction: in the rehearsal the two rules agreed in every file, so E3 was identically 0 and cannot
be a test.
Pre-declared reading (Part 15's): Spearman correlation over files between the over-credit gap on DEV and the
matched-training gain on OUT, with a 10,000-permutation one-sided p; and the 0.02 rule against always matched.
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import hashlib
import json
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import part20_gate as GATE      # noqa: E402
import score_part15 as S15      # noqa: E402  (frozen bootstrap, accuracy, choice and corner helpers)

B = 10000
ALPHA = 0.025
DIRS = ('mit2inc', 'sv2inc', 'inc2mit', 'inc2sv')
# (name, side, margin, directions); order set from the rehearsal before the freeze (strongest first). E3 is not a test: in the
# rehearsal the matched and the textbook rules named findings in every file of every direction, so E3 is identically 0;
# it is a reading in every direction (e3_all).
TESTS = (('QH', 'greater', 0.02, DIRS), ('QL', 'greater', 0.02, DIRS), ('S1', 'greater', 0.02, DIRS), ('E1', 'greater', 0.0, DIRS),
         ('E2', 'greater', 0.0, DIRS), ('E4', 'greater', 0.0, DIRS))
KEYS = S15.KEYS
PKEYS = S15.PKEYS
READINGS = S15.READINGS + ('safe_minus_sq', 'safe_minus_matched', 'safe_fires')


def safe(zo, zd):
    use_matched = S15.acc(zd, 'v00', 0, 0) >= S15.acc(zd, 'v01r_own', 0, 0)
    return ((zo['v00'][0, 0] if use_matched else zo['v01r_own'][0, 0]) == zo['y']).astype(float), use_matched


def contrast(zo, zd, which):
    y = zo['y']
    c = lambda k, i, j: (zo[k][i, j] == y).astype(float)
    if which in ('S1', 'safe_minus_sq'):
        return safe(zo, zd)[0] - c('v01r_own', 0, 0)
    if which == 'safe_minus_matched':
        return safe(zo, zd)[0] - c('v00', 0, 0)
    if which == 'safe_fires':
        return np.full(len(y), float(safe(zo, zd)[1]))
    return S15.contrast(zo, zd, which)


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
        st = S15.T_stat(rows_for(Z, k, dirs), B, rng, side, margin)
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
            lab, hit, agree = [], [], []
            for (dd, s, g), (zo, zd) in Z.items():
                if dd != d:
                    continue
                ch = S15.choice(zd, rule)
                best = 'seg' if S15.corner(zo, 'seg').mean() > S15.corner(zo, 'lab').mean() else 'lab'
                lab.append(ch == 'lab'); hit.append(ch == best); agree.append(S15.choice(zd, 'matched') == S15.choice(zd, 'textbook'))
            if lab:
                out['%s|%s' % (d, rule)] = dict(findings=float(np.mean(lab)), right=float(np.mean(hit)), agree=float(np.mean(agree)), n=len(lab))
    return out


def main():
    ed, const_path, out_dir = sys.argv[1:4]
    C = GATE.freeze_gate(const_path, check_artifacts=False)
    h = GATE.part20_hash()
    cf = os.path.join(ed, 'cf'); mk = os.path.join(cf, 'SCORED.marker'); summ = os.path.join(cf, 'part20_summary.json')
    crashfix = os.environ.get('PV3_CRASHFIX') == '1'
    if os.path.exists(mk) and not (crashfix and not os.path.exists(summ)):
        raise SystemExit('refused: Part 20 was already scored (%s)' % mk)
    Z, manifest = {}, {}
    for d in DIRS:
        for s in C['run_seeds'][d]:
            for g in range(5):
                zz = []
                for part in ('out', 'dev'):
                    f = os.path.join(cf, 'ecg20_%s_s%d_g%d_%s.npz' % (d, s, g, part))
                    if not os.path.exists(f):
                        raise SystemExit('refused: missing %s' % f)
                    z = dict(np.load(f))
                    if str(z.get('part20_hash')) != h:
                        raise SystemExit('refused: %s carries hash %s, not %s' % (f, z.get('part20_hash'), h))
                    for k in KEYS:
                        if k not in z or z[k].shape != (3, 3, len(z['y'])):
                            raise SystemExit('refused: %s lacks %s or has the wrong shape' % (f, k))
                    for k in PKEYS:
                        if 'pr_' + k not in z:
                            raise SystemExit('refused: %s lacks pr_%s' % (f, k))
                    manifest[os.path.basename(f)] = hashlib.sha256(open(f, 'rb').read()).hexdigest()
                    zz.append(z)
                Z[d, s, g] = tuple(zz)
    open(mk, 'a').write(json.dumps(dict(part20_hash=h, manifest=manifest)) + '\n')    # every check passed: the single read
    rng = np.random.default_rng(2020)
    res = run_tests(Z, B, rng)
    rd = {k: S15.T_stat(rows_for(Z, k), B, rng) for k in READINGS}
    for k, _, _, _ in TESTS:
        if not res[k]['tested']:
            rd[k.lower() + '_untested'] = S15.T_stat(rows_for(Z, k), B, rng)
    rd['e3_all'] = S15.T_stat(rows_for(Z, 'E3'), B, rng)               # every direction, as a reading
    counts = {d: dict(n_windows=int(sum(len(zo['y']) for (dd, s, g), (zo, zd) in Z.items() if dd == d and s == C['run_seeds'][d][0])),
                      n_patients=int(len(np.unique(np.concatenate([zo['patient'] for (dd, s, g), (zo, zd) in Z.items()
                                                                   if dd == d and s == C['run_seeds'][d][0]])))),
                      det_f1=[float(np.mean([zo['seg_f1'][i] for (dd, s, g), (zo, zd) in Z.items() if dd == d])) for i in range(3)],
                      beat_acc=[float(np.mean([zo['beat_acc'][i] for (dd, s, g), (zo, zd) in Z.items() if dd == d])) for i in range(3)])
              for d in DIRS}
    S = dict(tests=res, readings=rd, decisions=decisions(Z), counts=counts, gap=S15.gap_reading(Z), part20_hash=h, manifest=manifest)
    json.dump(S, open(summ, 'w'), indent=1, default=float)
    os.makedirs(out_dir, exist_ok=True)
    shutil.copyfile(summ, os.path.join(out_dir, 'part20_summary.json'))
    print(json.dumps({k: (v['T'], v['lo'], v['hi'], v['p'], v['tested'], v['rejected'], v['guard']) for k, v in res.items()}, default=float))


if __name__ == '__main__':
    main()
