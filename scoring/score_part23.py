"""Part 23 (frozen): the training half in a clinical currency. The paper's training result (the matched consumer beats the
status-quo consumer trained on annotation; a safe rule chosen on development patients never loses) is stated in record
accuracy and log-loss. Part 23 restates it in net benefit (Vickers and Elkin 2006), the decision-analytic currency a
clinician would use to decide whether to act on a flagged 30-s ECG window: NB(t) = TP/N - FP/N * t / (1 - t) at a
threshold probability t, against the treat-all and treat-none references. Because net benefit rewards calibration as
well as discrimination, the status quo is given its best case: a two-parameter logistic recalibration of its P(abnormal)
fitted on the development patients (the apparatus null); if the matched consumer's advantage vanishes against that, the
paper's training prescription is recalibration, which is cheaper, and the paper will say so.

Data: the saved class probabilities of the transferred state (source-trained steps, no target annotation) in the frozen
run files of Parts 15 and 20 (six natural ECG directions: MIT-BIH <-> SVDB, MIT-BIH/SVDB <-> INCART; 25 files per
direction, 5 seeds x 5 outer groups; each file's sha256 is checked against the one-read manifests of those parts).
P(abnormal) = 1 - P(class 0); the binary target is "any ectopic beat in the window" (y != 0). Per file: the matched
consumer pr_v00, the status quo pr_v01r_own (annotation-trained consumer reading the pipeline's real output), its
recalibration (fitted on the file's development rows, applied to its outcome rows), the recalibrated matched consumer
(reading), the safe choice (on the development rows, keep the matched consumer if its NB at the primary threshold is at
least the recalibrated status quo's), treat-all, the end-to-end CNN's hard decision (reading), and the two annotation
inputs pr_v01 and pr_v01r (the three credits in net benefit, readings).

  PV3_TEST=1 python score_part23.py <constants.json> <out_dir>      OUTCOME (single read; refused unless frozen)

Statistic: per file the mean over outcome rows of the per-row score 1[flag, abnormal] - w_t 1[flag, normal]; equal-weight
mean over the 25 files of a direction; equal-weight mean over the six directions. Bootstrap (10,000): patients and seeds
resampled within each direction, crossed, every functional recomputed per replicate; one-sided p = share of replicates
at or below 0. Fixed sequence at one-sided 0.025 in the order of TESTS (N3, N1, N2, set from the rehearsal); guard: every direction's
point estimate above 0; a test passes only if it is rejected AND its guard holds.
  N1  matched minus recalibrated status quo, net benefit at the primary threshold T_PRIMARY > 0
  N2  the same at the secondary threshold T_SECOND > 0
  N3  safe choice non-inferior to the recalibrated status quo at the primary threshold: difference + MARGIN_N3 > 0
Rehearsal (make_part23_rehearsal.py): the same analysis on the development rows only, the recalibration and the safe
choice fitted on one hash-half of the development patients and evaluated on the other half (both ways), so no outcome
row is read before the freeze. The thresholds, margin and order were set from it and are disclosed in docs/prereg_part23.txt.
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import hashlib
import json
import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import part23_gate as GATE      # noqa: E402

B = 10000
ALPHA = 0.025
DIRS = (('part15', 'ecg15', 'mit2sv'), ('part15', 'ecg15', 'sv2mit'), ('part20', 'ecg20', 'mit2inc'), ('part20', 'ecg20', 'sv2inc'),
        ('part20', 'ecg20', 'inc2mit'), ('part20', 'ecg20', 'inc2sv'))
SEEDS = (42, 123, 456, 789, 1234)
GROUPS = (0, 1, 2, 3, 4)
THRESH = (0.25, 0.5, 0.75)
T_PRIMARY = 0.5                  # set from the rehearsal (development rows) before the freeze; docs/prereg_part23.txt
T_SECOND = 0.25
MARGIN_N3 = 0.01
TESTS = ('N3', 'N1', 'N2')          # order set from the rehearsal: the supported test first (docs/prereg_part23.txt, disclosure 4)
MARGINS = {'N1': 0.0, 'N2': 0.0, 'N3': MARGIN_N3}
METHODS = ('matched', 'sq', 'sqr', 'matr', 'safe', 'all', 'e2e', 'own', 'perf')
EPS = 1e-9


def pab(pr):
    return 1.0 - pr[:, 0].astype(np.float64)


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def recal(p_fit, y_fit, p_apply):
    """two-parameter logistic recalibration of P(abnormal), fitted on (p_fit, y_fit), applied to p_apply"""
    if len(np.unique(y_fit)) < 2:
        return p_apply.copy()
    m = LogisticRegression(C=1e6, max_iter=1000).fit(logit(p_fit)[:, None], y_fit.astype(int))
    return m.predict_proba(logit(p_apply)[:, None])[:, list(m.classes_).index(1)]


def nb_rows(pred, yb, t):
    w = t / (1.0 - t)
    return (pred & yb).astype(np.float64) - w * (pred & ~yb).astype(np.float64)


def half_mask(patient):
    return np.array([int(hashlib.md5(('part23half_' + str(p)).encode()).hexdigest(), 16) % 2 == 1 for p in patient])


def scores_block(P_fit, yb_fit, P_ev, yb_ev, e2e_ev):
    """per-row scores [len(METHODS) * len(THRESH), n_ev] for one (fit rows, evaluation rows) pair; returns also the safe flag"""
    p_sqr_fit = recal(P_fit['sq'], yb_fit, P_fit['sq'])
    p_sqr = recal(P_fit['sq'], yb_fit, P_ev['sq'])
    p_matr = recal(P_fit['matched'], yb_fit, P_ev['matched'])
    use_matched = nb_rows(P_fit['matched'] >= T_PRIMARY, yb_fit, T_PRIMARY).mean() >= nb_rows(p_sqr_fit >= T_PRIMARY, yb_fit, T_PRIMARY).mean()
    probs = dict(matched=P_ev['matched'], sq=P_ev['sq'], sqr=p_sqr, matr=p_matr, own=P_ev['own'], perf=P_ev['perf'],
                 safe=P_ev['matched'] if use_matched else p_sqr)
    S = np.zeros((len(METHODS) * len(THRESH), len(yb_ev)))
    for i, m in enumerate(METHODS):
        for j, t in enumerate(THRESH):
            if m == 'all':
                pred = np.ones(len(yb_ev), bool)
            elif m == 'e2e':
                pred = e2e_ev != 0
            else:
                pred = probs[m] >= t
            S[i * len(THRESH) + j] = nb_rows(pred, yb_ev, t)
    return S, bool(use_matched)


def file_scores(zo, zd, rehearsal):
    """-> (S [K, n], patient [n], yb [n], safe_flag). Outcome: fit on all development rows, evaluate on the outcome rows.
    Rehearsal: zo is None; development rows evaluated out-of-half (fit on the other hash-half of the development patients)."""
    def P_of(z):
        return dict(matched=pab(z['pr_v00']), sq=pab(z['pr_v01r_own']), own=pab(z['pr_v01']), perf=pab(z['pr_v01r']))
    Pd, ybd = P_of(zd), zd['y'] != 0
    if not rehearsal:
        Po, ybo = P_of(zo), zo['y'] != 0
        S, flag = scores_block(Pd, ybd, Po, ybo, zo['e2e'])
        return S, zo['patient'], ybo, flag
    h = half_mask(zd['patient'])
    parts, pats, ybs, flags = [], [], [], []
    for side in (True, False):
        fit, ev = h != side, h == side
        if ev.sum() == 0 or fit.sum() == 0:
            continue
        S, flag = scores_block({k: v[fit] for k, v in Pd.items()}, ybd[fit], {k: v[ev] for k, v in Pd.items()}, ybd[ev], zd['e2e'][ev])
        parts.append(S); pats.append(zd['patient'][ev]); ybs.append(ybd[ev]); flags.append(flag)
    return np.concatenate(parts, 1), np.concatenate(pats), np.concatenate(ybs), float(np.mean(flags))


def tables(files):
    """files: [(seed, S, patient)] of one direction -> per-patient sums A [K, F, P], counts N [F, P], seed index per file"""
    pats = sorted(set(np.concatenate([p for _, _, p in files]).tolist()))
    pid = {p: i for i, p in enumerate(pats)}
    seeds = sorted({s for s, _, _ in files})
    K, F, P = files[0][1].shape[0], len(files), len(pats)
    A = np.zeros((K, F, P)); N = np.zeros((F, P))
    for f, (s, S, pat) in enumerate(files):
        ix = np.array([pid[p] for p in pat])
        np.add.at(N[f], ix, 1)
        for k in range(K):
            np.add.at(A[k, f], ix, S[k])
    return dict(A=A, N=N, cs=np.array([seeds.index(s) for s, _, _ in files]), n_seeds=len(seeds), n_pat=P)


def means(T, wp, ws):
    den = T['N'] @ wp
    m = (T['A'] @ wp) / np.maximum(den, EPS)[None, :]
    w = ws[T['cs']] * (den > 0)
    return (m * w[None, :]).sum(1) / max(w.sum(), EPS)


def functionals(m):
    NB = {meth: {t: float(m[i * len(THRESH) + j]) for j, t in enumerate(THRESH)} for i, meth in enumerate(METHODS)}
    C = {'N1': NB['matched'][T_PRIMARY] - NB['sqr'][T_PRIMARY], 'N2': NB['matched'][T_SECOND] - NB['sqr'][T_SECOND],
         'N3': NB['safe'][T_PRIMARY] - NB['sqr'][T_PRIMARY] + MARGIN_N3}
    R = dict(nb=NB)
    for t in THRESH:
        R['recal_gain_%g' % t] = NB['sqr'][t] - NB['sq'][t]
        R['matched_minus_sq_%g' % t] = NB['matched'][t] - NB['sq'][t]
        R['matr_minus_sqr_%g' % t] = NB['matr'][t] - NB['sqr'][t]
        R['e2e_minus_matched_%g' % t] = NB['e2e'][t] - NB['matched'][t]
        R['credit_textbook_%g' % t] = NB['own'][t] - NB['matched'][t]
        R['credit_matched_%g' % t] = NB['perf'][t] - NB['matched'][t]
        R['credit_annotrained_%g' % t] = NB['perf'][t] - NB['sq'][t]
    return C, R


def flat(R):
    out = {}
    for k, v in R.items():
        if k == 'nb':
            for meth, d in v.items():
                for t, x in d.items():
                    out['nb_%s_%g' % (meth, t)] = x
        else:
            out[k] = v
    return out


def boot_dir(T, B, rng):
    P, ns = T['n_pat'], T['n_seeds']
    C0, R0 = functionals(means(T, np.ones(P), np.ones(ns)))
    F0 = flat(R0)
    names, rnames = list(C0), list(F0)
    bs = np.empty((B, len(names))); rs = np.empty((B, len(rnames)))
    for b in range(B):
        wp = np.bincount(rng.integers(P, size=P), minlength=P).astype(float)
        ws = np.bincount(rng.integers(ns, size=ns), minlength=ns).astype(float)
        C, R = functionals(means(T, wp, ws))
        Fb = flat(R)
        bs[b] = [C[n] for n in names]; rs[b] = [Fb[n] for n in rnames]
    return names, C0, bs, rnames, F0, rs


def ci(point, draws):
    return dict(T=float(point), lo=float(np.percentile(draws, 2.5)), hi=float(np.percentile(draws, 97.5)))


def analyze(Z, B, rng):
    """Z: {direction: [(seed, S, patient, yb, safe_flag)]} -> tests, readings, counts"""
    per = {}
    for d in Z:
        T = tables([(s, S, p) for s, S, p, _, _ in Z[d]])
        names, C0, bs, rnames, F0, rs = boot_dir(T, B, rng)
        per[d] = dict(names=names, C0=C0, bs=bs, rnames=rnames, F0=F0, rs=rs, n_pat=T['n_pat'],
                      prevalence=float(np.mean(np.concatenate([yb for _, _, _, yb, _ in Z[d]]))),
                      safe_fires=float(np.mean([fl for _, _, _, _, fl in Z[d]])), n_rows=int(sum(len(yb) for _, _, _, yb, _ in Z[d]) / len(Z[d])))
    dirs = list(per)
    names = per[dirs[0]]['names']
    bs = np.mean([per[d]['bs'] for d in dirs], 0)
    res, alive = {}, True
    for k in TESTS:
        j = names.index(k)
        point = float(np.mean([per[d]['C0'][k] for d in dirs]))
        p = (1 + (bs[:, j] <= 0).sum()) / (B + 1)
        st = dict(ci(point, bs[:, j]), p=float(p), per_dir={d: float(per[d]['C0'][k]) for d in dirs}, margin=MARGINS[k],
                  tested=alive, rejected=bool(alive and p <= ALPHA), guard=bool(all(per[d]['C0'][k] > 0 for d in dirs)))
        st['passed'] = bool(st['rejected'] and st['guard'])
        alive = st['rejected']
        res[k] = st
    readings = {}
    rnames = per[dirs[0]]['rnames']
    rs = np.mean([per[d]['rs'] for d in dirs], 0)
    for j, n in enumerate(rnames):
        point = float(np.mean([per[d]['F0'][n] for d in dirs]))
        readings[n] = dict(ci(point, rs[:, j]), per_dir={d: float(per[d]['F0'][n]) for d in dirs})
    counts = {d: dict(n_patients=per[d]['n_pat'], prevalence=per[d]['prevalence'], safe_fires=per[d]['safe_fires'], n_rows_per_file=per[d]['n_rows']) for d in dirs}
    return res, readings, counts


def load_dir(part, sub, direction, manifest, need_out):
    files = []
    base = os.path.join(HERE, 'artifacts', part, sub, 'cf')
    for s in SEEDS:
        for g in GROUPS:
            fd = os.path.join(base, '%s_%s_s%d_g%d_dev.npz' % (sub, direction, s, g))
            fo = fd.replace('_dev.npz', '_out.npz')
            for f in ((fd, fo) if need_out else (fd,)):
                if not os.path.exists(f):
                    raise SystemExit('refused: missing %s' % f)
                h = hashlib.sha256(open(f, 'rb').read()).hexdigest()
                if manifest.get(os.path.basename(f)) != h:
                    raise SystemExit('refused: %s does not match the one-read manifest of %s' % (f, part))
            zd = dict(np.load(fd, allow_pickle=False))
            zo = dict(np.load(fo, allow_pickle=False)) if need_out else None
            files.append((s, zd, zo))
    return files


def main():
    const_path, out_dir = sys.argv[1:3]
    if os.environ.get('PV3_TEST') != '1':
        raise SystemExit('the outcome read requires PV3_TEST=1 (and the Part-23 freeze)')
    C = GATE.freeze_gate(const_path)
    assert tuple(float(t) for t in C['thresholds']) == THRESH and float(C['t_primary']) == T_PRIMARY and float(C['t_second']) == T_SECOND
    assert float(C['margin_n3']) == MARGIN_N3 and list(C['order']) == list(TESTS)
    h = GATE.part23_hash()
    os.makedirs(out_dir, exist_ok=True)
    mk = os.path.join(out_dir, 'SCORED.marker'); summ = os.path.join(out_dir, 'part23_summary.json')
    if os.path.exists(mk):
        raise SystemExit('refused: Part 23 was already scored (%s)' % mk)
    manifest = GATE.manifests()
    Z, used = {}, {}
    for part, sub, d in DIRS:
        files = load_dir(part, sub, d, manifest, need_out=True)
        Z[d] = []
        for s, zd, zo in files:
            S, pat, yb, flag = file_scores(zo, zd, rehearsal=False)
            Z[d].append((s, S, pat, yb, flag))
        used[d] = len(files)
    open(mk, 'a').write(json.dumps(dict(part23_hash=h, files=used, manifest_fingerprint=GATE.artifact_fingerprint())) + '\n')   # the single read
    rng = np.random.default_rng(2323)
    res, readings, counts = analyze(Z, B, rng)
    S = dict(tests=res, order=list(TESTS), readings=readings, counts=counts, thresholds=list(THRESH), t_primary=T_PRIMARY, t_second=T_SECOND,
             margin_n3=MARGIN_N3, methods=list(METHODS), part23_hash=h)
    json.dump(S, open(summ, 'w'), indent=1, default=float)
    print(json.dumps({k: (v['T'], v['lo'], v['hi'], v['p'], v['tested'], v['rejected'], v['guard']) for k, v in res.items()}, default=float))


if __name__ == '__main__':
    main()
