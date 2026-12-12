"""Part 18 scorer (frozen): matching one link up. Freeze gate; refuses unless every frozen (direction, seed, group) dev and
out file exists, carries the hash, was run with the frozen keep rates and has the expected keys; writes a one-read marker
with a sha256 manifest; computes.

  python score_part18.py <ecg18_dir> <constants.json> <out_dir>

Arms at a weak state (source detector keeping KEEP% of its beats): src (source classifier), 1 (classifier trained on
annotated beats of the training patients), m (classifier trained on the weak detector's own beats with matched classes),
1nr (as 1 with RR features zeroed). Per-window contrasts averaged within each file; T = equal-weight mean of file means
within a direction, then over the two directions. Bootstrap (10,000): seeds and patients resampled within each direction,
crossed (Part 15's statistic). Fixed sequence at one-sided 0.025 in the order of TESTS; a margin m means the contrast is
(difference - m), so the test is superiority by m; guard: every direction's point estimate above 0.
  M1  keep 20, accuracy: acc(m) - acc(1) - MARGIN_ACC > 0
  M2  keep 20, log-loss: nll(1) - nll(m) - MARGIN_LL > 0 (nats)
  M4  keep 20, accuracy: acc(m) - acc(1nr) > 0 (matching the link beats merely dropping the corrupted features)
  M3  keep 50, accuracy: acc(m) - acc(1) - MARGIN_ACC > 0 (the state where the matched credit named findings in Part 17)
Readings at both keep rates: accuracy and log-loss of every arm; the matched credit of findings D* = acc(v01r) - acc(src);
the realized gain of each arm over src and its share of D*; beat-level accuracy of every arm on the kept beats.
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import hashlib
import json
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import part18_gate as GATE      # noqa: E402
import score_part15 as S15      # noqa: E402  (frozen bootstrap)

B = 10000
ALPHA = 0.025
DIRS = ('mit2sv', 'sv2mit')
MARGIN_ACC = 0.02               # DRAFT: set from the rehearsal before the freeze
MARGIN_LL = 0.02
# (name, keep, directions); order set from the rehearsal before the freeze: strongest rehearsal effects first
TESTS = (('M3', 50, DIRS), ('M2', 20, DIRS), ('M1', 20, DIRS), ('M4', 20, DIRS))
KEYS = ('v00', 'pr_v00', 'v01r', 'pr_v01r', 'v01r_own', 'beat_acc', 'n_beats', 'keeps', 'arms')
ARMS = ('src', '1', 'm', '1nr')
READINGS = ('acc_src', 'acc_1', 'acc_m', 'acc_1nr', 'll_src', 'll_1', 'll_m', 'll_1nr', 'dstar', 'gain_1', 'gain_m', 'gain_1nr',
            'm_minus_1', 'm_minus_1nr', 'll_1_minus_m', 'nr_minus_1')


def ki(z, keep):
    return [int(k) for k in z['keeps']].index(int(keep))


def contrast(zo, which, keep):
    y = zo['y']; i = ki(zo, keep); a = {arm: j for j, arm in enumerate(ARMS)}
    c = lambda arm: (zo['v00'][i, a[arm]] == y).astype(float)
    nll = lambda arm: -np.log(np.maximum(zo['pr_v00'][i, a[arm]][np.arange(len(y)), y], 1e-6))
    d = (zo['v01r'][i] == y).astype(float)
    R = {'M1': lambda: c('m') - c('1') - MARGIN_ACC, 'M2': lambda: nll('1') - nll('m') - MARGIN_LL,
         'M4': lambda: c('m') - c('1nr'), 'M3': lambda: c('m') - c('1') - MARGIN_ACC,
         'acc_src': lambda: c('src'), 'acc_1': lambda: c('1'), 'acc_m': lambda: c('m'), 'acc_1nr': lambda: c('1nr'),
         'll_src': lambda: nll('src'), 'll_1': lambda: nll('1'), 'll_m': lambda: nll('m'), 'll_1nr': lambda: nll('1nr'),
         'dstar': lambda: d - c('src'), 'gain_1': lambda: c('1') - c('src'), 'gain_m': lambda: c('m') - c('src'),
         'gain_1nr': lambda: c('1nr') - c('src'), 'm_minus_1': lambda: c('m') - c('1'), 'm_minus_1nr': lambda: c('m') - c('1nr'),
         'll_1_minus_m': lambda: nll('1') - nll('m'), 'nr_minus_1': lambda: c('1nr') - c('1')}
    return R[which]()


def rows_for(Z, which, keep, dirs=None):
    out = {d: [] for d in (dirs or DIRS)}
    for (d, s, g), (zo, zd) in Z.items():
        if d in out:
            out[d].append((s, zo['patient'], contrast(zo, which, keep)))
    return out


def run_tests(Z, B, rng):
    res, alive = {}, True
    for k, keep, dirs in TESTS:
        st = S15.T_stat(rows_for(Z, k, keep, dirs), B, rng, 'greater', 0.0)
        st['tested'] = alive; st['keep'] = keep; st['dirs'] = list(dirs)
        st['margin'] = MARGIN_LL if k == 'M2' else (MARGIN_ACC if k in ('M1', 'M3') else 0.0)
        st['rejected'] = bool(alive and st['p'] <= ALPHA)
        st['guard'] = bool(all(v > 0 for v in st['per_dir'].values()))
        st['passed'] = bool(st['rejected'] and st['guard'])
        alive = st['rejected']
        res[k] = st
    return res


def main():
    ed, const_path, out_dir = sys.argv[1:4]
    C = GATE.freeze_gate(const_path, check_artifacts=False)
    keeps = tuple(int(k) for k in C['keeps'])
    h = GATE.part18_hash()
    cf = os.path.join(ed, 'cf'); mk = os.path.join(cf, 'SCORED.marker'); summ = os.path.join(cf, 'part18_summary.json')
    crashfix = os.environ.get('PV3_CRASHFIX') == '1'
    if os.path.exists(mk) and not (crashfix and not os.path.exists(summ)):
        raise SystemExit('refused: Part 18 was already scored (%s)' % mk)
    Z, manifest = {}, {}
    for d in DIRS:
        for s in C['run_seeds'][d]:
            for g in range(5):
                zz = []
                for part in ('out', 'dev'):
                    f = os.path.join(cf, 'ecg18_%s_s%d_g%d_%s.npz' % (d, s, g, part))
                    if not os.path.exists(f):
                        raise SystemExit('refused: missing %s' % f)
                    z = dict(np.load(f))
                    if str(z.get('part18_hash')) != h:
                        raise SystemExit('refused: %s carries hash %s, not %s' % (f, z.get('part18_hash'), h))
                    if tuple(int(k) for k in z['keeps']) != keeps or tuple(str(a) for a in z['arms']) != ARMS:
                        raise SystemExit('refused: %s was run with keeps %s / arms %s' % (f, z['keeps'], z['arms']))
                    for k in KEYS:
                        if k not in z:
                            raise SystemExit('refused: %s lacks %s' % (f, k))
                    if z['v00'].shape != (len(keeps), len(ARMS), len(z['y'])):
                        raise SystemExit('refused: %s has the wrong v00 shape' % f)
                    manifest[os.path.basename(f)] = hashlib.sha256(open(f, 'rb').read()).hexdigest()
                    zz.append(z)
                Z[d, s, g] = tuple(zz)
    open(mk, 'a').write(json.dumps(dict(part18_hash=h, manifest=manifest)) + '\n')    # every check passed: the single read
    rng = np.random.default_rng(1818)
    res = run_tests(Z, B, rng)
    per_keep = {str(k): {r: S15.T_stat(rows_for(Z, r, k), B, rng) for r in READINGS} for k in keeps}
    for k, keep, _ in TESTS:
        if not res[k]['tested']:
            per_keep[str(keep)][k.lower() + '_untested'] = res[k]
    counts = {d: dict(n_windows=int(sum(len(zo['y']) for (dd, s, g), (zo, zd) in Z.items() if dd == d and s == C['run_seeds'][d][0])),
                      n_patients=int(len(np.unique(np.concatenate([zo['patient'] for (dd, s, g), (zo, zd) in Z.items()
                                                                   if dd == d and s == C['run_seeds'][d][0]])))),
                      beat_acc={str(k): [float(np.mean([zo['beat_acc'][ki(zo, k), j] for (dd, s, g), (zo, zd) in Z.items() if dd == d])) for j in range(len(ARMS))] for k in keeps},
                      beats={str(k): float(np.mean([zo['n_beats'][ki(zo, k)] for (dd, s, g), (zo, zd) in Z.items() if dd == d])) for k in keeps})
              for d in DIRS}
    S = dict(tests=res, per_keep=per_keep, counts=counts, keeps=list(keeps), margins=dict(acc=MARGIN_ACC, ll=MARGIN_LL), part18_hash=h, manifest=manifest)
    json.dump(S, open(summ, 'w'), indent=1, default=float)
    os.makedirs(out_dir, exist_ok=True)
    shutil.copyfile(summ, os.path.join(out_dir, 'part18_summary.json'))
    print(json.dumps({k: (v['T'], v['lo'], v['hi'], v['p'], v['tested'], v['rejected'], v['guard']) for k, v in res.items()}, default=float))


if __name__ == '__main__':
    main()
