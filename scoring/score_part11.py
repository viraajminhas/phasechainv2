"""Part 11 scorer (frozen). Freeze gate; refuses unless every frozen (seed, group) file exists, carries the hash and has
every expected key, shape and no validation row; only then writes <misled>/cf/SCORED.marker (with the sha256 of every
outcome file) and computes. The summary is written next to the marker (<misled>/cf/part11_summary.json, with the same
manifest) and copied to <out_dir>. A logged crash fix (PV3_CRASHFIX=1) may re-run only while that summary does not exist.

  python score_part11.py <misled_dir> <constants.json> <out_dir>

Statistic: for each (seed, outer group) file, the mean over its labelled outcome recordings of a per-recording contrast;
T = the equal-weight mean of those 25 file means. Two-level bootstrap (10,000: seeds, then patients, one patient draw
shared by every seed and arm). Fixed sequence at one-sided 0.025 (each test is tested only if the previous one rejected):
  M1 the ceiling is real: sq on annotated cycles minus sq on S_1 cycles > 0.
  M2 the ceiling depends on how the consumer was trained (matched consumers, same segmenter S_1/16):
     [sq on annotated - sq on S_1/16] - [lrn on annotated - lrn on S_1/16] > 0.
  M3 the learning curve attains less than half of the ceiling for sq:
     [sq on S_1 - sq on S_1/16] - 0.5 x [sq on annotated - sq on S_1] < 0.
  M4 retraining the consumer beats the larger segmenter: lrn on S_1/16 minus sq on S_1 > 0.
Guard (required for a pass): the intra-patient records alone (the BioCAS-2022 intra test set, first read in Part 10 for
other pipelines) give a point estimate in the same direction. Pass = rejected and guard.
Readings with intervals: the sq jump at S_1/16 and at S_1, the learning-curve change Y for sq, the lrn jump at S_1/16,
lrn's and lrn1's learning-curve changes, the lrn1 jump at S_1, the geometry-only classifier on annotated units minus
the refitted one on detector units and minus the majority class, and the accuracies of every arm.
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import hashlib
import json
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import part11_gate as GATE      # noqa: E402

B = 10000
ALPHA = 0.025
IGN = -100
FR = 5
RATIO = 0.5
CONTRASTS = ('sq_jump_lo', 'sq_jump_hi', 'sq_curve', 'lrn_jump_lo', 'lrn_curve', 'lrn1_vs_lrn', 'lrn1_jump_hi', 'geo_vs_det',
             'geo_vs_const')
KEYS1 = ('sq_orc', 'sq_det', 'lrn_seg_lo', 'lrn_seg_hi', 'lrn_orc', 'lrn1_seg_hi', 'lrn1_orc', 'geo_orc', 'geo_det',
         'patient', 'split', 'idx')


def T_stat(rows, B, rng, side='greater'):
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
    p = (1 + ((bs <= 0) if side == 'greater' else (bs >= 0)).sum()) / (B + 1)
    return dict(T=T, lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)), p=float(p), n=len(rows))


def correct(z, key, i=None):
    p = z[key] if i is None else z[key][i]
    return (p == z['y']).astype(float)


def contrast(z, which):
    c = lambda k, i=None: correct(z, k, i)
    if which == 'M1':
        return c('sq_orc') - c('sq_seg', -1)
    if which == 'M2':
        return (c('sq_orc') - c('sq_seg', 0)) - (c('lrn_orc') - c('lrn_seg_lo'))
    if which == 'M3':
        return (c('sq_seg', -1) - c('sq_seg', 0)) - RATIO * (c('sq_orc') - c('sq_seg', -1))
    if which == 'M4':
        return c('lrn_seg_lo') - c('sq_seg', -1)
    R = {'sq_jump_lo': lambda: c('sq_orc') - c('sq_seg', 0), 'sq_jump_hi': lambda: c('sq_orc') - c('sq_seg', -1),
         'sq_curve': lambda: c('sq_seg', -1) - c('sq_seg', 0), 'lrn_jump_lo': lambda: c('lrn_orc') - c('lrn_seg_lo'),
         'lrn_curve': lambda: c('lrn_seg_hi') - c('lrn_seg_lo'), 'lrn1_vs_lrn': lambda: c('lrn1_seg_hi') - c('lrn_seg_lo'),
         'lrn1_jump_hi': lambda: c('lrn1_orc') - c('lrn1_seg_hi'), 'geo_vs_det': lambda: c('geo_orc') - c('geo_det'),
         'geo_vs_const': lambda: c('geo_orc') - (z['y'] == z['const']).astype(float)}
    return R[which]()


def rows_for(Z, which, intra=False):
    out = []
    for (s, g), z in Z.items():
        ok = z['y'] != IGN
        if intra:
            ok = ok & (z['split'] == 2)
            if not ok.any():
                continue
        out.append((s, z['patient'][ok], contrast(z, which)[ok]))
    return out


def load_checked(path, h):
    z = dict(np.load(path))
    assert str(z.get('part11_hash')) == h, '%s carries hash %s, frozen %s' % (path, z.get('part11_hash'), h)
    n = len(z['y'])
    assert z['sq_seg'].shape == (FR, n), (path, z['sq_seg'].shape)
    for k in KEYS1:
        assert k in z and z[k].shape == (n,), (path, k)
    assert z['seg_f1'].shape == (FR,) and np.ndim(z['const']) == 0, path
    assert (z['split'] != 1).all(), '%s holds VALIDATION rows' % path
    return z


def sha256(path):
    return hashlib.sha256(open(path, 'rb').read()).hexdigest()


def main():
    mdir, const_path, out_dir = sys.argv[1:4]
    C = GATE.freeze_gate(const_path, check_artifacts=False)
    h = GATE.part11_hash()
    cf = os.path.join(mdir, 'cf'); mk = os.path.join(cf, 'SCORED.marker'); summ = os.path.join(cf, 'part11_summary.json')
    if os.path.exists(mk) and not (os.environ.get('PV3_CRASHFIX') == '1' and not os.path.exists(summ)):
        raise SystemExit('refused: outcomes were already scored (%s)' % mk)
    pairs = [(s, g) for s in C['run_seeds']['cf'] for g in range(5)]
    files = {p: os.path.join(cf, 'misled_cf_s%d_g%d.npz' % p) for p in pairs}
    missing = [p for p in pairs if not os.path.exists(files[p])]
    if missing:
        raise SystemExit('refused: outcome files missing for %s' % missing[:5])
    Z = {p: load_checked(files[p], h) for p in pairs}
    s0 = C['run_seeds']['cf'][0]
    for s in C['run_seeds']['cf']:                                    # same outcome records for every seed
        assert sorted(np.concatenate([Z[s, g]['idx'] for g in range(5)]).tolist()) == \
            sorted(np.concatenate([Z[s0, g]['idx'] for g in range(5)]).tolist())
    manifest = {os.path.basename(f): sha256(f) for f in files.values()}
    open(mk, 'a').write(json.dumps(dict(part11_hash=h, manifest=manifest)) + '\n')   # every check passed: the single read
    rng = np.random.default_rng(1111)
    res, alive = {}, True
    for k, side in (('M1', 'greater'), ('M2', 'greater'), ('M3', 'less'), ('M4', 'greater')):
        st = T_stat(rows_for(Z, k), B, rng, side)
        si = T_stat(rows_for(Z, k, intra=True), 2000, rng, side)
        st['intra_point'] = si['T']
        st['tested'] = alive
        st['rejected'] = bool(alive and st['p'] <= ALPHA)
        st['guard'] = bool((si['T'] > 0) if side == 'greater' else (si['T'] < 0))
        st['passed'] = bool(st['rejected'] and st['guard'])
        alive = st['rejected']
        res[k] = st
    rd = {k: T_stat(rows_for(Z, k), B, rng) for k in CONTRASTS}
    acc = lambda key, i=None: float(np.mean([correct(z, key, i)[z['y'] != IGN].mean() for z in Z.values()]))
    R = dict(sq_curve=[acc('sq_seg', i) for i in range(FR)], sq_orc=acc('sq_orc'), sq_det=acc('sq_det'),
             lrn_lo=acc('lrn_seg_lo'), lrn_hi=acc('lrn_seg_hi'), lrn_orc=acc('lrn_orc'), lrn1_hi=acc('lrn1_seg_hi'),
             lrn1_orc=acc('lrn1_orc'), geo_orc=acc('geo_orc'), geo_det=acc('geo_det'),
             const=float(np.mean([(z['y'][z['y'] != IGN] == z['const']).mean() for z in Z.values()])),
             seg_f1=np.mean([z['seg_f1'] for z in Z.values()], 0).tolist(),
             n_records=int(sum((z['y'] != IGN).sum() for (s, g), z in Z.items() if s == s0)),
             n_intra=int(sum(((z['y'] != IGN) & (z['split'] == 2)).sum() for (s, g), z in Z.items() if s == s0)),
             n_patients=int(len(np.unique(np.concatenate([z['patient'][z['y'] != IGN] for (s, g), z in Z.items() if s == s0])))))
    S = dict(tests=res, contrasts=rd, readings=R, part11_hash=h, manifest=manifest)
    tmp = summ + '.tmp'; json.dump(S, open(tmp, 'w'), indent=1, default=float); os.replace(tmp, summ)
    os.makedirs(out_dir, exist_ok=True); shutil.copy(summ, os.path.join(out_dir, 'part11_summary.json'))
    print(json.dumps({k: (v['T'], v['lo'], v['hi'], v['p'], v['tested'], v['rejected'], v['guard']) for k, v in res.items()}, default=float))


if __name__ == '__main__':
    main()
