"""Part 13 scorer (frozen). Freeze gate; refuses unless every frozen (direction, seed, group) dev and out file exists,
carries the hash and has the expected keys and shapes; only then writes <mca>/cf/SCORED.marker (with a sha256 manifest)
and computes. Summary next to the marker and copied to <out_dir>.

  python score_part13.py <mca_dir> <constants.json> <out_dir>

Grid: segmenter rows 0 src, 1 srcw (weak source segmenter, positive control), 2..6 target fractions 1/16 .. 1; labeller
columns 0 src, 1..5 target fractions 1/16 .. 1. From state i in {0 transferred, 1 weak}: re-annotating boundaries on all
target patients moves to (6, 0), re-annotating findings to (i, 5).
Decision rules, each deciding per (direction, seed, group) file on DEV_g at state (i, 0) (ties go to findings):
  fixed     textbook ceiling analysis: credit = acc(v10) - acc(v00) for boundaries, acc(v01) - acc(v00) for findings
            (label model held fixed; it was fitted on the pair's own output, so this is C_own);
  matched   matched-consumer ceiling analysis: acc(v10r) - acc(v00), acc(v01r) - acc(v00) (label model refit on the
            substituted input of all FIT_g patients; D*);
  pilot-matched  the same with the label model refit only on the 1/16 annotation pilot of that step (v10r_p, v01r_p);
  perf      consumer trained on annotated input: acc(v10r) - acc(v10r_own), acc(v01r) - acc(v01r_own) (C_perf);
  retrain-pilot  the step whose 1/16 retraining gained more on DEV: acc(v00 at (2, 0)) vs acc(v00 at (i, 1)).
Per-record statistics on OUT_g, averaged within each file; T = equal-weight mean of file means within a direction, then
the equal-weight mean of the two directions. Bootstrap (10,000): seeds and patients resampled within each direction,
crossed; one-sided p = (1 + replicates on the null side) / (B + 1). Fixed sequence at one-sided 0.025 in the order of
TESTS (each tested only if the previous rejected); guard: both directions' point estimates on the hypothesised side
(above the margin for the non-inferiority tests). Contrasts:
  M1 stakes:                acc(0, 5) - acc(6, 0)
  M2 matched decides right: acc(matched choice) - acc(other step)               at the transferred state
  M3 pilot-matched decides right: acc(pilot-matched choice) - acc(other step)   at the transferred state
  M4 pilot-matched vs retrain-pilot: acc(pilot-matched choice) - acc(retrain-pilot choice)   (same annotation pilot)
  M5 matched vs textbook:   acc(matched choice) - acc(fixed choice)
  M6 positive control:      acc(matched choice) - acc(other step)               at the weak-segmenter state
  BL bracket, lower side:   D* - C_own = acc(v01r) - acc(v01) at (0, 0); non-inferiority, margin 0.01
  BH bracket, upper side:   C_perf - D* = acc(v00) - acc(v01r_own) at (0, 0); non-inferiority, margin 0.01
  G2, GL, GH: M2, BL and BH with the second consumer family (gradient-boosted trees, keys g_*): its own credits, choices
     and corners.
  QL, QH (and GQL, GQH for the second family): the bracket in LOG-LOSS, the loss both consumer families minimise (the
     lemma's optimality premise holds for the trained loss, not for accuracy): per record, with ll = -log max(p_y, 1e-6)
     of the saved class probabilities at (0, 0): QL = D* - C_own = ll(v01) - ll(v01r); QH = C_perf - D* = ll(v01r_own) -
     ll(v00); non-inferiority, margin QMARGIN nats.
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import hashlib
import json
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import part13_gate as GATE      # noqa: E402

B = 10000
ALPHA = 0.025
MARGIN = 0.01
QMARGIN = 0.02                       # nats, for the log-loss bracket
IGN = -100
NS, NL = 7, 6
DIRS = ('hf2icbhi', 'spr2icbhi')
# (name, side, margin); the order is the fixed sequence (set from the rehearsal before the freeze)
TESTS = (('QL', 'greater', QMARGIN), ('QH', 'greater', QMARGIN), ('GQL', 'greater', QMARGIN), ('GQH', 'greater', QMARGIN),
         ('M6', 'greater', 0.0), ('M2', 'greater', 0.0), ('M3', 'greater', 0.0), ('M1', 'greater', 0.0),
         ('M5', 'greater', 0.0), ('M4', 'greater', 0.0))
KEYS = ('v00', 'v10', 'v01', 'v01r', 'v11', 'v10r', 'v10r_own', 'v01r_own', 'v01r_p', 'v10r_p', 'v01r_own_p', 'v10r_own_p')
KEYS_G = tuple('g_' + k for k in KEYS)
RULES = ('fixed', 'matched', 'pilot-matched', 'perf', 'retrain-pilot')
FAMILY_TESTS = {'G2': 'M2', 'GL': 'BL', 'GH': 'BH', 'GQL': 'QL', 'GQH': 'QH'}       # second-family versions
PKEYS = ('v00', 'v10', 'v01', 'v01r', 'v10r', 'v01r_own', 'v10r_own', 'v01r_p', 'v10r_p')
QREADINGS = ('q_credit_lab', 'q_dstar_lab', 'q_cperf_lab', 'q_credit_seg', 'q_dstar_seg', 'q_cperf_seg', 'q_bl_seg', 'q_bh_seg',
             'q_dstar_lab_pilot', 'q_dstar_seg_pilot')


def boot_dir(rows, B, rng):
    """rows: [(seed, patients, per-record values)]; returns (T, bootstrap replicates). As score_part12.boot_dir."""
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
    """one-sided test of T > -margin (side greater) or T < margin (side less)."""
    Ts, bss = {}, []
    for d, rows in rows_by_dir.items():
        T, bs = boot_dir(rows, B, rng); Ts[d] = T; bss.append(bs)
    bs = np.mean(bss, 0); T = float(np.mean(list(Ts.values())))
    p = (1 + ((bs + margin <= 0) if side == 'greater' else (bs - margin >= 0)).sum()) / (B + 1)
    return dict(T=T, lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)), p=float(p), per_dir=Ts)


def acc(z, k, i, j):
    ok = z['y'] != IGN
    return float((z[k][i, j][ok] == z['y'][ok]).mean())


def credits(zd, i, rule, pre=''):
    """(boundaries, findings) credits of a rule on the DEV file at state (i, 0), consumer family pre ('' or 'g_')."""
    a = lambda k, ii, jj: acc(zd, pre + k, ii, jj)
    a0 = a('v00', i, 0)
    if rule == 'fixed':
        return a('v10', i, 0) - a0, a('v01', i, 0) - a0
    if rule == 'matched':
        return a('v10r', i, 0) - a0, a('v01r', i, 0) - a0
    if rule == 'pilot-matched':
        return a('v10r_p', i, 0) - a0, a('v01r_p', i, 0) - a0
    if rule == 'perf':
        return a('v10r', i, 0) - a('v10r_own', i, 0), a('v01r', i, 0) - a('v01r_own', i, 0)
    if rule == 'retrain-pilot':
        return a('v00', 2, 0) - a0, a('v00', i, 1) - a0
    raise ValueError(rule)


def choice(zd, i, rule, pre=''):
    cs, cl = credits(zd, i, rule, pre)
    return 'seg' if cs > cl else 'lab'


def corner(zo, i, step, pre=''):
    return (zo[pre + 'v00'][6, 0] if step == 'seg' else zo[pre + 'v00'][i, 5]) == zo['y']


def contrast(zo, zd, which):
    pre = ''
    if which in FAMILY_TESTS:
        which, pre = FAMILY_TESTS[which], 'g_'
    elif which.endswith('_g'):
        which, pre = which[:-2], 'g_'
    c = lambda k, i, j: (zo[pre + k][i, j] == zo['y']).astype(float)
    other = lambda s: 'lab' if s == 'seg' else 'seg'
    if which.startswith('q') or which in ('QL', 'QH'):
        yy = np.where(zo['y'] == IGN, 0, zo['y'])
        ll = lambda k, i=0: -np.log(np.maximum(zo[pre + 'pr_' + k][i][np.arange(len(yy)), yy], 1e-6))
        Q = {'QL': lambda: ll('v01') - ll('v01r'), 'QH': lambda: ll('v01r_own') - ll('v00'),
             'q_credit_lab': lambda: ll('v00') - ll('v01'), 'q_dstar_lab': lambda: ll('v00') - ll('v01r'),
             'q_cperf_lab': lambda: ll('v01r_own') - ll('v01r'), 'q_credit_seg': lambda: ll('v00') - ll('v10'),
             'q_dstar_seg': lambda: ll('v00') - ll('v10r'), 'q_cperf_seg': lambda: ll('v10r_own') - ll('v10r'),
             'q_bl_seg': lambda: ll('v10') - ll('v10r'), 'q_bh_seg': lambda: ll('v10r_own') - ll('v00'),
             'q_dstar_lab_pilot': lambda: ll('v00') - ll('v01r_p'), 'q_dstar_seg_pilot': lambda: ll('v00') - ll('v10r_p')}
        return Q[which]()
    if which == 'M1':
        return c('v00', 0, 5) - c('v00', 6, 0)
    if which in ('M2', 'M3', 'M6'):
        i = 1 if which == 'M6' else 0
        ch = choice(zd, i, 'pilot-matched' if which == 'M3' else 'matched', pre)
        return corner(zo, i, ch, pre).astype(float) - corner(zo, i, other(ch), pre).astype(float)
    if which == 'M4':
        return corner(zo, 0, choice(zd, 0, 'pilot-matched', pre), pre).astype(float) - corner(zo, 0, choice(zd, 0, 'retrain-pilot', pre), pre).astype(float)
    if which == 'M5':
        return corner(zo, 0, choice(zd, 0, 'matched', pre), pre).astype(float) - corner(zo, 0, choice(zd, 0, 'fixed', pre), pre).astype(float)
    if which == 'BL':
        return c('v01r', 0, 0) - c('v01', 0, 0)
    if which == 'BH':
        return c('v00', 0, 0) - c('v01r_own', 0, 0)
    R = {'acc_src': lambda: c('v00', 0, 0), 'acc_weak': lambda: c('v00', 1, 0), 'acc_lab': lambda: c('v00', 0, 5),
         'acc_seg': lambda: c('v00', 6, 0), 'acc_both': lambda: c('v00', 6, 5), 'acc_weak_lab': lambda: c('v00', 1, 5),
         'gain_lab_full': lambda: c('v00', 0, 5) - c('v00', 0, 0), 'gain_seg_full': lambda: c('v00', 6, 0) - c('v00', 0, 0),
         'gain_lab_full_weak': lambda: c('v00', 1, 5) - c('v00', 1, 0), 'gain_seg_full_weak': lambda: c('v00', 6, 0) - c('v00', 1, 0),
         'credit_seg': lambda: c('v10', 0, 0) - c('v00', 0, 0), 'credit_lab': lambda: c('v01', 0, 0) - c('v00', 0, 0),
         'credit_seg_refit': lambda: c('v10r', 0, 0) - c('v00', 0, 0), 'credit_lab_refit': lambda: c('v01r', 0, 0) - c('v00', 0, 0),
         'credit_seg_pilot': lambda: c('v10r_p', 0, 0) - c('v00', 0, 0), 'credit_lab_pilot': lambda: c('v01r_p', 0, 0) - c('v00', 0, 0),
         'credit_seg_weak': lambda: c('v10', 1, 0) - c('v00', 1, 0), 'credit_lab_weak': lambda: c('v01', 1, 0) - c('v00', 1, 0),
         'credit_seg_refit_weak': lambda: c('v10r', 1, 0) - c('v00', 1, 0), 'credit_lab_refit_weak': lambda: c('v01r', 1, 0) - c('v00', 1, 0),
         'cperf_lab': lambda: c('v01r', 0, 0) - c('v01r_own', 0, 0), 'cperf_seg': lambda: c('v10r', 0, 0) - c('v10r_own', 0, 0),
         'bracket_lo_seg': lambda: c('v10r', 0, 0) - c('v10', 0, 0), 'bracket_hi_seg': lambda: c('v00', 0, 0) - c('v10r_own', 0, 0),
         'refit_minus_realized': lambda: c('v01r', 0, 0) - c('v00', 0, 5),
         'interaction': lambda: c('v11', 0, 0) - c('v10', 0, 0) - c('v01', 0, 0) + c('v00', 0, 0),
         'src_vs_seg1_given_lab1': lambda: c('v00', 0, 5) - c('v00', 6, 5)}
    return R[which]()


READINGS = ('acc_src', 'acc_weak', 'acc_lab', 'acc_seg', 'acc_both', 'acc_weak_lab', 'gain_lab_full', 'gain_seg_full', 'gain_lab_full_weak',
            'gain_seg_full_weak', 'credit_seg', 'credit_lab', 'credit_seg_refit', 'credit_lab_refit', 'credit_seg_pilot', 'credit_lab_pilot',
            'credit_seg_weak', 'credit_lab_weak', 'credit_seg_refit_weak', 'credit_lab_refit_weak', 'cperf_lab', 'cperf_seg',
            'bracket_lo_seg', 'bracket_hi_seg', 'refit_minus_realized', 'interaction', 'src_vs_seg1_given_lab1')
READINGS_Q = QREADINGS + tuple(k + '_g' for k in QREADINGS) + ('BL', 'BH', 'GL', 'GH', 'G2')
READINGS_G = tuple(k + '_g' for k in ('acc_src', 'acc_lab', 'acc_seg', 'gain_lab_full', 'gain_seg_full', 'credit_seg', 'credit_lab',
                                      'credit_seg_refit', 'credit_lab_refit', 'credit_seg_pilot', 'credit_lab_pilot', 'cperf_lab',
                                      'cperf_seg', 'refit_minus_realized', 'credit_seg_refit_weak', 'credit_lab_refit_weak',
                                      'gain_seg_full_weak', 'gain_lab_full_weak'))


def rows_for(Z, which, dirs=None):
    out = {d: [] for d in (dirs or DIRS)}
    for (d, s, g), (zo, zd) in Z.items():
        if d not in out:
            continue
        ok = zo['y'] != IGN
        out[d].append((s, zo['patient'][ok], contrast(zo, zd, which)[ok]))
    return out


def rows_abn(Z, i, j, dirs=None):
    out = {d: [] for d in (dirs or DIRS)}
    for (d, s, g), (zo, zd) in Z.items():
        if d not in out:
            continue
        y = zo['y']; sel = (y != IGN) & (y != 0)
        out[d].append((s, zo['patient'][sel], (zo['v00'][i, j][sel] == y[sel]).astype(float)))
    return out


def decision_table(Z):
    """per direction, state, rule and consumer family: share of files choosing findings and share whose choice was the
    better corner on OUT_g (corners read with the same family's consumer)."""
    out = {}
    for d in DIRS:
        for i, state in ((0, 'transferred'), (1, 'weak')):
            for pre, suf in (('', ''), ('g_', '-g')):
                for rule in RULES:
                    lab, hit = [], []
                    for (dd, s, g), (zo, zd) in Z.items():
                        if dd != d:
                            continue
                        ch = choice(zd, i, rule, pre)
                        ok = zo['y'] != IGN
                        gs, gl = corner(zo, i, 'seg', pre)[ok].mean(), corner(zo, i, 'lab', pre)[ok].mean()
                        best = 'seg' if gs > gl else 'lab'
                        lab.append(ch == 'lab'); hit.append(ch == best)
                    out['%s|%s|%s%s' % (d, state, rule, suf)] = dict(findings=float(np.mean(lab)), right=float(np.mean(hit)), n=len(lab))
    return out


def run_tests(Z, B, rng):
    res, alive = {}, True
    for k, side, margin in TESTS:
        st = T_stat(rows_for(Z, k), B, rng, side, margin)
        st['tested'] = alive; st['margin'] = margin
        st['rejected'] = bool(alive and st['p'] <= ALPHA)
        st['guard'] = bool(all((v > -margin) if side == 'greater' else (v < margin) for v in st['per_dir'].values()))
        st['passed'] = bool(st['rejected'] and st['guard'])
        alive = st['rejected']
        res[k] = st
    return res


def main():
    mca, const_path, out_dir = sys.argv[1], sys.argv[2], sys.argv[3]
    C = GATE.freeze_gate(const_path, check_artifacts=False)     # the runner checked the artifacts on the GPU box (as Parts 11-12)
    h = GATE.part13_hash()
    cf = os.path.join(mca, 'cf')
    mk = os.path.join(cf, 'SCORED.marker')
    summ = os.path.join(cf, 'part13_summary.json')
    crashfix = os.environ.get('PV3_CRASHFIX') == '1'
    if os.path.exists(mk) and not (crashfix and not os.path.exists(summ)):
        raise SystemExit('refused: Part 13 was already scored (%s)' % mk)
    keys = [(d, s, g) for d in DIRS for s in C['run_seeds'][d] for g in range(5)]
    Z, manifest = {}, {}
    for d, s, g in keys:
        zz = []
        for part in ('out', 'dev'):
            f = os.path.join(cf, 'mca_%s_s%d_g%d_%s.npz' % (d, s, g, part))
            if not os.path.exists(f):
                raise SystemExit('refused: missing %s' % f)
            z = dict(np.load(f))
            if str(z.get('part13_hash')) != h:
                raise SystemExit('refused: %s carries hash %s, not %s' % (f, z.get('part13_hash'), h))
            for k in KEYS + KEYS_G:
                if k not in z or z[k].shape[:2] != (NS, NL) or z[k].shape[2] != len(z['y']):
                    raise SystemExit('refused: %s lacks %s or has the wrong shape' % (f, k))
            for k in [pre + 'pr_' + q for pre in ('', 'g_') for q in PKEYS]:
                if k not in z or z[k].shape[:2] != (2, len(z['y'])):
                    raise SystemExit('refused: %s lacks %s or has the wrong shape' % (f, k))
            manifest[os.path.basename(f)] = hashlib.sha256(open(f, 'rb').read()).hexdigest()
            zz.append(z)
        Z[d, s, g] = tuple(zz)
    for d in DIRS:                                   # the same outcome records for every seed within a direction
        for g in range(5):
            ref = Z[d, C['run_seeds'][d][0], g][0]['idx']
            for s in C['run_seeds'][d][1:]:
                assert np.array_equal(Z[d, s, g][0]['idx'], ref), 'outcome rows differ across seeds'
    open(mk, 'a').write(json.dumps(dict(part13_hash=h, manifest=manifest)) + '\n')   # every check passed: the single read
    rng = np.random.default_rng(1313)
    res = run_tests(Z, B, rng)
    rd = {k: T_stat(rows_for(Z, k), B, rng) for k in READINGS + READINGS_G + READINGS_Q}
    for k in ('M1', 'M2', 'M3', 'M4', 'M5', 'M6', 'QL', 'QH', 'GQL', 'GQH'):
        if not res[k]['tested']:
            rd[k.lower() + '_untested'] = T_stat(rows_for(Z, k), B, rng)
    for name, (i, j) in (('abn_src', (0, 0)), ('abn_lab', (0, 5)), ('abn_seg', (6, 0)), ('abn_both', (6, 5))):
        rd[name] = T_stat(rows_abn(Z, i, j), B, rng)
    dec = decision_table(Z)
    segf1 = {d: dict(src=float(np.mean([zo['seg_f1'][0] for (dd, s, g), (zo, zd) in Z.items() if dd == d])),
                     weak=float(np.mean([zo['seg_f1'][1] for (dd, s, g), (zo, zd) in Z.items() if dd == d])),
                     full=float(np.mean([zo['seg_f1'][6] for (dd, s, g), (zo, zd) in Z.items() if dd == d]))) for d in DIRS}
    counts = {d: dict(n_records=int(sum((zo['y'] != IGN).sum() for (dd, s, g), (zo, zd) in Z.items() if dd == d and s == C['run_seeds'][d][0])),
                      n_patients=int(len(np.unique(np.concatenate([zo['patient'][zo['y'] != IGN] for (dd, s, g), (zo, zd) in Z.items()
                                                                   if dd == d and s == C['run_seeds'][d][0]])))),
                      n_pilot=[int(np.mean([zo['n_pilot'][k] for (dd, s, g), (zo, zd) in Z.items() if dd == d])) for k in (0, 1)],
                      n_const_pilot_refits=int(sum(int(zo['n_const_p']) for (dd, s, g), (zo, zd) in Z.items() if dd == d))) for d in DIRS}
    S = dict(tests=res, readings=rd, decisions=dec, seg_f1=segf1, counts=counts, part13_hash=h, manifest=manifest)
    json.dump(S, open(summ, 'w'), indent=1, default=float)
    os.makedirs(out_dir, exist_ok=True)
    shutil.copyfile(summ, os.path.join(out_dir, 'part13_summary.json'))
    print(json.dumps({k: (v['T'], v['lo'], v['hi'], v['p'], v['tested'], v['rejected'], v['guard']) for k, v in res.items()}, default=float))


if __name__ == '__main__':
    main()
