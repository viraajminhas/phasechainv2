"""Part 17 scorer (frozen): a dose-response positive control for the matched credit in ECG. Freeze gate; refuses unless
every frozen (direction, seed, group) dev and out file exists, carries the hash, was run with the frozen keep rates and has
the expected keys; writes a one-read marker with a sha256 manifest; computes.

  python score_part17.py <ecg17_dir> <constants.json> <out_dir>

Weak states: the source detector keeping KEEP% of its detected beats, for every frozen keep rate (all are run; the tests
use the primary rate KEEP, the others are pre-declared readings). At a weak state (S weak, L src) the detection corner is
(S 1, L src): the weak detector replaced by the target-trained one; the findings corner is (S weak, L 1). Per-record
contrasts averaged within each file; T = equal-weight mean of file means within a direction, then over the tested
directions. Bootstrap (10,000): seeds and patients resampled within each direction, crossed (Part 15's statistic). Fixed
sequence at one-sided 0.025 in the order of TESTS; guard: every tested direction on the hypothesised side (above -margin for
non-inferiority).
  KL  detection step, D* - C_own, log-loss at the primary weak state: nll(v10) - nll(v10r) > -0.02 nats
  KH  detection step, C_perf - D*, log-loss at the primary weak state: nll(v10r_own) - nll(v00) > -0.02 nats
  U1  use-time correction: correcting the step the matched credit names on DEV (detection if acc(v10r) > acc(v01r), ties to
      findings), read with the matched consumer, minus always correcting findings: acc(v10r or v01r) - acc(v01r) > 0
  K1  annotation: acc(corner of the matched choice) - acc(findings corner) > 0 (re-annotating the step the matched credit
      names, by real retraining, against always re-annotating findings)
  S1  safe training: on DEV keep the matched consumer f0 if its accuracy is at least the status-quo consumer's (fitted on
      annotated beats with the classifier's probabilities, read on the pipeline's own output: v10r_own), else the status
      quo; minus the status quo, pooled over every frozen weak state: > -0.02 (non-inferiority)
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import hashlib
import json
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import part17_gate as GATE      # noqa: E402
import score_part15 as S15      # noqa: E402  (frozen bootstrap)

B = 10000
ALPHA = 0.025
DIRS = ('mit2sv', 'sv2mit')
KEEP = None                       # primary keep rate (constants)
KEEPS = ()                        # all frozen keep rates (constants)
# (name, side, margin, directions); order set from the rehearsal
TESTS = (('KL', 'greater', 0.02, DIRS), ('KH', 'greater', 0.02, DIRS), ('K1', 'greater', 0.0, DIRS), ('S1', 'greater', 0.02, DIRS),
         ('U1', 'greater', 0.0, DIRS))
KEYS = ('v00', 'v10', 'v01', 'v11', 'v01r', 'v10r', 'v01r_own', 'v10r_own')
PKEYS = ('v00', 'v10', 'v01', 'v01r', 'v10r', 'v01r_own', 'v10r_own')
PER_KEEP = ('acc_weak', 'gain_seg', 'gain_lab', 'credit_seg', 'credit_lab', 'dstar_seg', 'dstar_lab', 'cperf_seg', 'U1', 'K1', 'K2',
            'textbook_minus_findings', 'matched_train_gain', 'safe_minus_sq', 'safe_minus_matched', 'KL', 'KH')
READINGS = ('acc_src', 'abn_weak', 'abn_seg', 'abn_lab')


def idx(z, keep):
    OS = [str(s) for s in z['opts_s']]; OL = [str(s) for s in z['opts_l']]
    return OS.index('weak%d' % keep), OS.index('1'), OS.index('src'), OL.index('1')


def acc(z, k, i, j):
    return float((z[k][i, j] == z['y']).mean())


def choice(zd, rule, keep):
    iw = idx(zd, keep)[0]
    a0 = acc(zd, 'v00', iw, 0)
    if rule == 'matched':
        cs, cl = acc(zd, 'v10r', iw, 0) - a0, acc(zd, 'v01r', iw, 0) - a0
    else:
        cs, cl = acc(zd, 'v10', iw, 0) - a0, acc(zd, 'v01', iw, 0) - a0
    return 'seg' if cs > cl else 'lab'


def corner(zo, step, keep):
    iw, i1, _, j1 = idx(zo, keep)
    return ((zo['v00'][i1, 0] if step == 'seg' else zo['v00'][iw, j1]) == zo['y']).astype(float)


def corrected(zo, step, keep):
    iw = idx(zo, keep)[0]
    return ((zo['v10r'][iw, 0] if step == 'seg' else zo['v01r'][iw, 0]) == zo['y']).astype(float)


def safe(zo, zd, keep):
    iw = idx(zo, keep)[0]
    use_matched = acc(zd, 'v00', iw, 0) >= acc(zd, 'v10r_own', iw, 0)
    return ((zo['v00'][iw, 0] if use_matched else zo['v10r_own'][iw, 0]) == zo['y']).astype(float)


def contrast(zo, zd, which, keep):
    y = zo['y']; iw, i1, i0, j1 = idx(zo, keep)
    c = lambda k, i, j: (zo[k][i, j] == y).astype(float)
    nll = lambda k: -np.log(np.maximum(zo['pr_' + k][iw][np.arange(len(y)), y], 1e-6))
    m = lambda: choice(zd, 'matched', keep)
    R = {'KL': lambda: nll('v10') - nll('v10r'), 'KH': lambda: nll('v10r_own') - nll('v00'),
         'U1': lambda: corrected(zo, m(), keep) - corrected(zo, 'lab', keep),
         'K1': lambda: corner(zo, m(), keep) - corner(zo, 'lab', keep),
         'K2': lambda: corner(zo, m(), keep) - corner(zo, choice(zd, 'textbook', keep), keep),
         'S1': lambda: safe(zo, zd, keep) - c('v10r_own', iw, 0),
         'safe_minus_sq': lambda: safe(zo, zd, keep) - c('v10r_own', iw, 0),
         'safe_minus_matched': lambda: safe(zo, zd, keep) - c('v00', iw, 0),
         'textbook_minus_findings': lambda: corner(zo, choice(zd, 'textbook', keep), keep) - corner(zo, 'lab', keep),
         'acc_weak': lambda: c('v00', iw, 0), 'acc_src': lambda: c('v00', i0, 0),
         'gain_seg': lambda: c('v00', i1, 0) - c('v00', iw, 0), 'gain_lab': lambda: c('v00', iw, j1) - c('v00', iw, 0),
         'credit_seg': lambda: c('v10', iw, 0) - c('v00', iw, 0), 'credit_lab': lambda: c('v01', iw, 0) - c('v00', iw, 0),
         'dstar_seg': lambda: c('v10r', iw, 0) - c('v00', iw, 0), 'dstar_lab': lambda: c('v01r', iw, 0) - c('v00', iw, 0),
         'cperf_seg': lambda: c('v10r', iw, 0) - c('v10r_own', iw, 0),
         'matched_train_gain': lambda: c('v00', iw, 0) - c('v10r_own', iw, 0)}
    return R[which]()


def rows_for(Z, which, keep, dirs=None):
    out = {d: [] for d in (dirs or DIRS)}
    for (d, s, g), (zo, zd) in Z.items():
        if d not in out:
            continue
        if which.startswith('abn'):
            iw, i1, _, j1 = idx(zo, keep); sel = zo['y'] != 0
            v = {'abn_weak': zo['v00'][iw, 0], 'abn_seg': zo['v00'][i1, 0], 'abn_lab': zo['v00'][iw, j1]}[which]
            out[d].append((s, zo['patient'][sel], (v[sel] == zo['y'][sel]).astype(float)))
        else:
            out[d].append((s, zo['patient'], contrast(zo, zd, which, keep)))
    return out


def rows_pooled(Z, which, keeps, dirs=None):
    """S1: per file, the mean over the frozen weak states of the per-window contrast"""
    out = {d: [] for d in (dirs or DIRS)}
    for (d, s, g), (zo, zd) in Z.items():
        if d in out:
            out[d].append((s, zo['patient'], np.mean([contrast(zo, zd, which, k) for k in keeps], 0)))
    return out


def run_tests(Z, B, rng):
    res, alive = {}, True
    for k, side, margin, dirs in TESTS:
        rows = rows_pooled(Z, k, KEEPS, dirs) if k == 'S1' else rows_for(Z, k, KEEP, dirs)
        st = S15.T_stat(rows, B, rng, side, margin)
        st['tested'] = alive; st['margin'] = margin; st['dirs'] = list(dirs)
        st['rejected'] = bool(alive and st['p'] <= ALPHA)
        st['guard'] = bool(all(v > -margin for v in st['per_dir'].values()))
        st['passed'] = bool(st['rejected'] and st['guard'])
        alive = st['rejected']
        res[k] = st
    return res


def decisions(Z, keep):
    out = {}
    for d in DIRS:
        for rule in ('matched', 'textbook'):
            seg, hit, hit_c = [], [], []
            for (dd, s, g), (zo, zd) in Z.items():
                if dd != d:
                    continue
                ch = choice(zd, rule, keep)
                best = 'seg' if corner(zo, 'seg', keep).mean() > corner(zo, 'lab', keep).mean() else 'lab'
                best_c = 'seg' if corrected(zo, 'seg', keep).mean() > corrected(zo, 'lab', keep).mean() else 'lab'
                seg.append(ch == 'seg'); hit.append(ch == best); hit_c.append(ch == best_c)
            out['%s|%s' % (d, rule)] = dict(detection=float(np.mean(seg)), right_annotation=float(np.mean(hit)),
                                            right_correction=float(np.mean(hit_c)), n=len(seg))
    return out


def main():
    global KEEP, KEEPS
    ed, const_path, out_dir = sys.argv[1:4]
    C = GATE.freeze_gate(const_path, check_artifacts=False)
    KEEP, KEEPS = int(C['keep']), tuple(int(k) for k in C['keeps'])
    h = GATE.part17_hash()
    cf = os.path.join(ed, 'cf'); mk = os.path.join(cf, 'SCORED.marker'); summ = os.path.join(cf, 'part17_summary.json')
    crashfix = os.environ.get('PV3_CRASHFIX') == '1'
    if os.path.exists(mk) and not (crashfix and not os.path.exists(summ)):
        raise SystemExit('refused: Part 17 was already scored (%s)' % mk)
    Z, manifest = {}, {}
    nS = 2 + len(KEEPS)
    for d in DIRS:
        for s in C['run_seeds'][d]:
            for g in range(5):
                zz = []
                for part in ('out', 'dev'):
                    f = os.path.join(cf, 'ecg17_%s_s%d_g%d_%s.npz' % (d, s, g, part))
                    if not os.path.exists(f):
                        raise SystemExit('refused: missing %s' % f)
                    z = dict(np.load(f))
                    if str(z.get('part17_hash')) != h:
                        raise SystemExit('refused: %s carries hash %s, not %s' % (f, z.get('part17_hash'), h))
                    if tuple(int(k) for k in z['keeps']) != KEEPS:
                        raise SystemExit('refused: %s was run with keeps %s, not %s' % (f, z['keeps'], KEEPS))
                    for k in KEYS:
                        if k not in z or z[k].shape != (nS, 2, len(z['y'])):
                            raise SystemExit('refused: %s lacks %s or has the wrong shape' % (f, k))
                    for k in PKEYS:
                        if 'pr_' + k not in z:
                            raise SystemExit('refused: %s lacks pr_%s' % (f, k))
                    manifest[os.path.basename(f)] = hashlib.sha256(open(f, 'rb').read()).hexdigest()
                    zz.append(z)
                Z[d, s, g] = tuple(zz)
    open(mk, 'a').write(json.dumps(dict(part17_hash=h, manifest=manifest)) + '\n')    # every check passed: the single read
    rng = np.random.default_rng(1717)
    res = run_tests(Z, B, rng)
    per_keep = {str(k): {r: S15.T_stat(rows_for(Z, r, k), B, rng) for r in PER_KEEP} for k in KEEPS}
    rd = {r: S15.T_stat(rows_for(Z, r, KEEP), B, rng) for r in READINGS}
    for k, _, _, _ in TESTS:
        if not res[k]['tested']:
            rd[k.lower() + '_untested'] = res[k]
    dec = {str(k): decisions(Z, k) for k in KEEPS}
    counts = {d: dict(n_windows=int(sum(len(zo['y']) for (dd, s, g), (zo, zd) in Z.items() if dd == d and s == C['run_seeds'][d][0])),
                      n_patients=int(len(np.unique(np.concatenate([zo['patient'] for (dd, s, g), (zo, zd) in Z.items()
                                                                   if dd == d and s == C['run_seeds'][d][0]])))),
                      det_f1=[float(np.mean([zo['seg_f1'][i] for (dd, s, g), (zo, zd) in Z.items() if dd == d])) for i in range(nS)],
                      beats=[float(np.mean([zo['n_beats'][i] for (dd, s, g), (zo, zd) in Z.items() if dd == d])) for i in range(nS)])
              for d in DIRS}
    S = dict(tests=res, per_keep=per_keep, readings=rd, decisions=dec, counts=counts, keep=KEEP, keeps=list(KEEPS), part17_hash=h,
             manifest=manifest)
    json.dump(S, open(summ, 'w'), indent=1, default=float)
    os.makedirs(out_dir, exist_ok=True)
    shutil.copyfile(summ, os.path.join(out_dir, 'part17_summary.json'))
    print(json.dumps({k: (v['T'], v['lo'], v['hi'], v['p'], v['tested'], v['rejected'], v['guard']) for k, v in res.items()}, default=float))


if __name__ == '__main__':
    main()
