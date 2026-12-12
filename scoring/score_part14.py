"""Part 14 scorer (frozen). Freeze gate; refuses unless every frozen (dataset, seed, group) file exists, carries the hash
and has the expected keys; only then writes <heads14>/cf/SCORED.marker (sha256 manifest) and computes.

  python score_part14.py <heads14_dir> <constants.json> <out_dir>

Per-record contrasts on OUT_g, averaged within each (dataset, seed, group) file; T = equal-weight mean of the file means
within a dataset, then the equal-weight mean of the two datasets. Bootstrap (10,000): seeds and patients (HF_Lung
clusters) resampled within each dataset, crossed; one-sided p = (1 + replicates on the null side) / (B + 1). Fixed sequence
at one-sided 0.025 in the order of TESTS; guard: both datasets' point estimates on the hypothesised side.
  H1 matched training, weakest segmenter: acc(lrn on S_1/16 cycles) - acc(sq on S_1/16 cycles) > 0
     (the lemma's part (a): the matched consumer beats the annotation-trained one on the deployed pipeline)
  H2 matched training, strongest segmenter: acc(lrn1 on S_1 cycles) - acc(sq on S_1 cycles) > 0
  H3 bracket, lower side: D* - C_own = acc(sq on annotated) - acc(lrn on annotated) > -0.01 (non-inferiority)
Readings: every accuracy, C_own = acc(lrn on annotated) - acc(lrn on S_1/16), C_perf = acc(sq on annotated) - acc(sq on
S_1/16), D* = acc(sq on annotated) - acc(lrn on S_1/16), the realized gain of the segmenter learning curve for the matched
consumer (acc(lrn1 on S_1) - acc(lrn on S_1/16)) and for the status quo (acc(sq on S_1) - acc(sq on S_1/16)), lrn on S_1
minus lrn1 on S_1, and abnormal-record recall of sq and lrn on S_1/16.
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import hashlib
import json
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import part14_gate as GATE      # noqa: E402

B = 10000
ALPHA = 0.025
IGN = -100
DS = ('hflung', 'icbhi_rec')
TESTS = (('H1', 'greater', 0.0), ('H2', 'greater', 0.0), ('H3', 'greater', 0.01))
KEYS = ('sq_seg', 'lrn_seg_lo', 'lrn_seg_hi', 'lrn1_seg_hi', 'sq_orc', 'lrn_orc', 'lrn1_orc')
READINGS = ('acc_sq_lo', 'acc_sq_hi', 'acc_sq_orc', 'acc_lrn_lo', 'acc_lrn_hi', 'acc_lrn_orc', 'acc_lrn1_hi', 'acc_lrn1_orc',
            'c_own', 'c_perf', 'd_star', 'real_matched', 'real_sq', 'lrn_hi_minus_lrn1_hi', 'abn_sq_lo', 'abn_lrn_lo')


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


def T_stat(rows_by_ds, B, rng, side='greater', margin=0.0):
    Ts, bss = {}, []
    for d, rows in rows_by_ds.items():
        T, bs = boot_dir(rows, B, rng); Ts[d] = T; bss.append(bs)
    bs = np.mean(bss, 0); T = float(np.mean(list(Ts.values())))
    p = (1 + ((bs + margin <= 0) if side == 'greater' else (bs - margin >= 0)).sum()) / (B + 1)
    return dict(T=T, lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)), p=float(p), per_dir=Ts)


def contrast(z, which):
    y = z['y']
    c = lambda k, i=None: ((z[k] if i is None else z[k][i]) == y).astype(float)
    R = {'H1': lambda: c('lrn_seg_lo') - c('sq_seg', 0), 'H2': lambda: c('lrn1_seg_hi') - c('sq_seg', 1),
         'H3': lambda: c('sq_orc') - c('lrn_orc'),
         'acc_sq_lo': lambda: c('sq_seg', 0), 'acc_sq_hi': lambda: c('sq_seg', 1), 'acc_sq_orc': lambda: c('sq_orc'),
         'acc_lrn_lo': lambda: c('lrn_seg_lo'), 'acc_lrn_hi': lambda: c('lrn_seg_hi'), 'acc_lrn_orc': lambda: c('lrn_orc'),
         'acc_lrn1_hi': lambda: c('lrn1_seg_hi'), 'acc_lrn1_orc': lambda: c('lrn1_orc'),
         'c_own': lambda: c('lrn_orc') - c('lrn_seg_lo'), 'c_perf': lambda: c('sq_orc') - c('sq_seg', 0),
         'd_star': lambda: c('sq_orc') - c('lrn_seg_lo'), 'real_matched': lambda: c('lrn1_seg_hi') - c('lrn_seg_lo'),
         'real_sq': lambda: c('sq_seg', 1) - c('sq_seg', 0), 'lrn_hi_minus_lrn1_hi': lambda: c('lrn_seg_hi') - c('lrn1_seg_hi')}
    return R[which]()


def rows_for(Z, which):
    out = {d: [] for d in DS}
    for (d, s, g), z in Z.items():
        if which.startswith('abn'):
            sel = (z['y'] != IGN) & (z['y'] != 0)
            v = ((z['sq_seg'][0] if which == 'abn_sq_lo' else z['lrn_seg_lo']) == z['y']).astype(float)
            out[d].append((s, z['patient'][sel], v[sel]))
        else:
            ok = z['y'] != IGN
            out[d].append((s, z['patient'][ok], contrast(z, which)[ok]))
    return out


def run_tests(Z, B, rng):
    res, alive = {}, True
    for k, side, margin in TESTS:
        st = T_stat(rows_for(Z, k), B, rng, side, margin)
        st['tested'] = alive; st['margin'] = margin
        st['rejected'] = bool(alive and st['p'] <= ALPHA)
        st['guard'] = bool(all((v > -margin) for v in st['per_dir'].values()))
        st['passed'] = bool(st['rejected'] and st['guard'])
        alive = st['rejected']
        res[k] = st
    return res


def main():
    hd, const_path, out_dir = sys.argv[1], sys.argv[2], sys.argv[3]
    C = GATE.freeze_gate(const_path, check_artifacts=False)     # the runner checked the artifacts on the GPU box
    h = GATE.part14_hash()
    cf = os.path.join(hd, 'cf')
    mk = os.path.join(cf, 'SCORED.marker'); summ = os.path.join(cf, 'part14_summary.json')
    crashfix = os.environ.get('PV3_CRASHFIX') == '1'
    if os.path.exists(mk) and not (crashfix and not os.path.exists(summ)):
        raise SystemExit('refused: Part 14 was already scored (%s)' % mk)
    Z, manifest = {}, {}
    for d in DS:
        for s in C['run_seeds'][d]:
            for g in range(5):
                f = os.path.join(cf, 'heads14_%s_s%d_g%d.npz' % (d, s, g))
                if not os.path.exists(f):
                    raise SystemExit('refused: missing %s' % f)
                z = dict(np.load(f))
                if str(z.get('part14_hash')) != h:
                    raise SystemExit('refused: %s carries hash %s, not %s' % (f, z.get('part14_hash'), h))
                for k in KEYS:
                    if k not in z or z[k].shape[-1] != len(z['y']):
                        raise SystemExit('refused: %s lacks %s or has the wrong shape' % (f, k))
                manifest[os.path.basename(f)] = hashlib.sha256(open(f, 'rb').read()).hexdigest()
                Z[d, s, g] = z
    for d in DS:
        for g in range(5):
            ref = Z[d, C['run_seeds'][d][0], g]['idx']
            for s in C['run_seeds'][d][1:]:
                assert np.array_equal(Z[d, s, g]['idx'], ref), 'outcome rows differ across seeds'
    open(mk, 'a').write(json.dumps(dict(part14_hash=h, manifest=manifest)) + '\n')   # every check passed: the single read
    rng = np.random.default_rng(1414)
    res = run_tests(Z, B, rng)
    rd = {k: T_stat(rows_for(Z, k), B, rng) for k in READINGS}
    for k in ('H2', 'H3'):
        if not res[k]['tested']:
            rd[k.lower() + '_untested'] = T_stat(rows_for(Z, k), B, rng)
    counts = {d: dict(n_records=int(sum((z['y'] != IGN).sum() for (dd, s, g), z in Z.items() if dd == d and s == C['run_seeds'][d][0])),
                      n_patients=int(len(np.unique(np.concatenate([z['patient'][z['y'] != IGN] for (dd, s, g), z in Z.items()
                                                                   if dd == d and s == C['run_seeds'][d][0]])))),
                      seg_f1=[float(np.mean([z['seg_f1'][i] for (dd, s, g), z in Z.items() if dd == d])) for i in (0, 1)],
                      estar=[int(x) for x in next(z for (dd, s, g), z in Z.items() if dd == d)['estar']]) for d in DS}
    S = dict(tests=res, readings=rd, counts=counts, part14_hash=h, manifest=manifest)
    json.dump(S, open(summ, 'w'), indent=1, default=float)
    os.makedirs(out_dir, exist_ok=True)
    shutil.copyfile(summ, os.path.join(out_dir, 'part14_summary.json'))
    print(json.dumps({k: (v['T'], v['lo'], v['hi'], v['p'], v['tested'], v['rejected'], v['guard']) for k, v in res.items()}, default=float))


if __name__ == '__main__':
    main()
