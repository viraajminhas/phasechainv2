"""Part 16 scorer (frozen): the ported pipeline of Parts 12-13 against an end-to-end model trained on the target's record
labels, on the same held-out recordings, per (direction, seed, group). Freeze gate; refuses unless every Part-16 file
exists with the hash and its outcome rows equal the matching Part-12/13 file's; writes a one-read marker with a sha256
manifest of the Part-16 files (the Part-12/13 files are covered by their own markers) and computes.

  python score_part16.py <e2e16_dir> <part12_cf_dir> <part13_cf_dir> <constants.json> <out_dir>

Directions: hf2spr, spr2hf (Part 12; grid 6 x 6: transferred (0,0), findings re-annotated (0,5), both (5,5)) and
hf2icbhi, spr2icbhi (Part 13; grid 7 x 6: (0,0), (0,5), (6,5)); the end-to-end file of the direction's target and seed.
Per-record contrasts averaged within each file; T = equal-weight mean over files within a direction, then over the four
directions. Bootstrap (10,000): seeds and patients (clusters) resampled within each direction, crossed. Fixed sequence at
one-sided 0.025 in the order of TESTS (non-inferiority, margin 0.02); guard: every direction's point estimate above -0.02.
  W3 fully re-annotated pipeline minus end-to-end (target record labels only) > -0.02
  W2 pipeline with findings re-annotated on all target patients (source segmenter kept) minus end-to-end > -0.02
Reading (no test): W1 transferred pipeline (source annotation + target record labels) minus end-to-end.
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import hashlib
import json
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import part16_gate as GATE      # noqa: E402

B = 10000
ALPHA = 0.025
IGN = -100
DIRS = {'hf2spr': ('sprsound', 12), 'spr2hf': ('hflung', 12), 'hf2icbhi': ('icbhi_rec', 13), 'spr2icbhi': ('icbhi_rec', 13)}
TESTS = (('W3', 'greater', 0.02), ('W2', 'greater', 0.02))
READINGS = ('acc_e2e', 'acc_pipe_src', 'acc_pipe_lab', 'acc_pipe_full', 'W1')


def corners(zp, part):
    full = (5, 5) if part == 12 else (6, 5)
    return {'src': zp['v00'][0, 0], 'lab': zp['v00'][0, 5], 'full': zp['v00'][full]}


def contrast(zp, ze, part, which):
    y = zp['y']; c = corners(zp, part)
    a = lambda v: (v == y).astype(float)
    e = a(ze['e2e'])
    R = {'W1': lambda: a(c['src']) - e, 'W2': lambda: a(c['lab']) - e, 'W3': lambda: a(c['full']) - e,
         'acc_e2e': lambda: e, 'acc_pipe_src': lambda: a(c['src']), 'acc_pipe_lab': lambda: a(c['lab']), 'acc_pipe_full': lambda: a(c['full'])}
    return R[which]()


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


def rows_for(Z, which):
    out = {d: [] for d in DIRS}
    for (d, s, g), (zp, ze) in Z.items():
        ok = zp['y'] != IGN
        out[d].append((s, zp['patient'][ok], contrast(zp, ze, DIRS[d][1], which)[ok]))
    return out


def run_tests(Z, B, rng):
    res, alive = {}, True
    for k, side, margin in TESTS:
        st = T_stat(rows_for(Z, k), B, rng, side, margin)
        st['tested'] = alive; st['margin'] = margin
        st['rejected'] = bool(alive and st['p'] <= ALPHA)
        st['guard'] = bool(all(v > -margin for v in st['per_dir'].values()))
        st['passed'] = bool(st['rejected'] and st['guard'])
        alive = st['rejected']
        res[k] = st
    return res


def main():
    ed, p12, p13, const_path, out_dir = sys.argv[1:6]
    C = GATE.freeze_gate(const_path, check_artifacts=False)
    h = GATE.part16_hash()
    cf = os.path.join(ed, 'cf'); mk = os.path.join(cf, 'SCORED.marker'); summ = os.path.join(cf, 'part16_summary.json')
    crashfix = os.environ.get('PV3_CRASHFIX') == '1'
    if os.path.exists(mk) and not (crashfix and not os.path.exists(summ)):
        raise SystemExit('refused: Part 16 was already scored (%s)' % mk)
    Z, manifest = {}, {}
    for d, (t, part) in DIRS.items():
        for s in C['run_seeds'][t]:
            for g in range(5):
                fe = os.path.join(cf, 'e2e16_%s_s%d_g%d.npz' % (t, s, g))
                fp = (os.path.join(p12, 'crosspop_%s_s%d_g%d_out.npz' % (d, s, g)) if part == 12 else
                      os.path.join(p13, 'mca_%s_s%d_g%d_out.npz' % (d, s, g)))
                for f in (fe, fp):
                    if not os.path.exists(f):
                        raise SystemExit('refused: missing %s' % f)
                ze, zp = dict(np.load(fe)), dict(np.load(fp))
                if str(ze.get('part16_hash')) != h:
                    raise SystemExit('refused: %s carries hash %s, not %s' % (fe, ze.get('part16_hash'), h))
                if not np.array_equal(ze['idx'], zp['idx']):
                    raise SystemExit('refused: outcome rows of %s differ from %s' % (fe, fp))
                manifest[os.path.basename(fe)] = hashlib.sha256(open(fe, 'rb').read()).hexdigest()
                Z[d, s, g] = (zp, ze)
    open(mk, 'a').write(json.dumps(dict(part16_hash=h, manifest=manifest)) + '\n')    # every check passed: the single read
    rng = np.random.default_rng(1616)
    res = run_tests(Z, B, rng)
    rd = {k: T_stat(rows_for(Z, k), B, rng) for k in READINGS}
    for k, _, _ in TESTS:
        if not res[k]['tested']:
            rd[k.lower() + '_untested'] = T_stat(rows_for(Z, k), B, rng)
    S = dict(tests=res, readings=rd, part16_hash=h, manifest=manifest)
    json.dump(S, open(summ, 'w'), indent=1, default=float)
    os.makedirs(out_dir, exist_ok=True)
    shutil.copyfile(summ, os.path.join(out_dir, 'part16_summary.json'))
    print(json.dumps({k: (v['T'], v['lo'], v['hi'], v['p'], v['tested'], v['rejected'], v['guard']) for k, v in res.items()}, default=float))


if __name__ == '__main__':
    main()
