"""Part 21 scorer (frozen): the ported pipeline of Parts 12-13 against a FINE-TUNED end-to-end model (run_e2e21.py) on
the same held-out recordings, per (direction, seed, group); Part 16's design with the stronger baseline. Freeze gate;
refuses unless every Part-21 file exists with the hash and its outcome rows equal the matching Part-12/13 file's (and the
matching Part-16 file's, for the reading); writes a one-read marker with a sha256 manifest of the Part-21 files and computes.

  python score_part21.py <e2e21_dir> <part12_cf_dir> <part13_cf_dir> <part16_cf_dir> <constants.json> <out_dir>

Directions, grids, statistic and bootstrap as score_part16 (imported, frozen). Fixed sequence at one-sided 0.025 in the
order of TESTS (non-inferiority, margin 0.02); guard: every direction's point estimate above -0.02.
  F3  fully re-annotated pipeline minus fine-tuned end-to-end > -0.02
  F2  pipeline with findings re-annotated on all target patients (source segmenter kept) minus fine-tuned end-to-end > -0.02
Readings (no test): F1 transferred pipeline minus fine-tuned end-to-end; the fine-tuned minus Part 16's frozen-feature
end-to-end model (same rows); accuracies; the epochs the early stopping kept.
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import hashlib
import json
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import part21_gate as GATE      # noqa: E402
import score_part16 as S16      # noqa: E402  (frozen: directions, corners, bootstrap)

B = 10000
ALPHA = 0.025
IGN = S16.IGN
DIRS = S16.DIRS
TESTS = (('F3', 'greater', 0.02), ('F2', 'greater', 0.02))      # order set from the rehearsal before the freeze
READINGS = ('acc_ft', 'acc_frozen', 'acc_pipe_src', 'acc_pipe_lab', 'acc_pipe_full', 'F1', 'ft_minus_frozen', 'full_minus_frozen', 'lab_minus_frozen')


def contrast(zp, ze, z16, part, which):
    y = zp['y']; c = S16.corners(zp, part)
    a = lambda v: (v == y).astype(float)
    e = a(ze['e2e']); e16 = a(z16['e2e']) if z16 is not None else np.full(len(y), np.nan)
    R = {'F1': lambda: a(c['src']) - e, 'F2': lambda: a(c['lab']) - e, 'F3': lambda: a(c['full']) - e,
         'acc_ft': lambda: e, 'acc_frozen': lambda: e16, 'acc_pipe_src': lambda: a(c['src']), 'acc_pipe_lab': lambda: a(c['lab']),
         'acc_pipe_full': lambda: a(c['full']), 'ft_minus_frozen': lambda: e - e16, 'full_minus_frozen': lambda: a(c['full']) - e16,
         'lab_minus_frozen': lambda: a(c['lab']) - e16}
    return R[which]()


def rows_for(Z, which):
    out = {d: [] for d in DIRS}
    for (d, s, g), (zp, ze, z16) in Z.items():
        ok = zp['y'] != IGN
        out[d].append((s, zp['patient'][ok], contrast(zp, ze, z16, DIRS[d][1], which)[ok]))
    return out


def run_tests(Z, B, rng):
    res, alive = {}, True
    for k, side, margin in TESTS:
        st = S16.T_stat(rows_for(Z, k), B, rng, side, margin)
        st['tested'] = alive; st['margin'] = margin
        st['rejected'] = bool(alive and st['p'] <= ALPHA)
        st['guard'] = bool(all(v > -margin for v in st['per_dir'].values()))
        st['passed'] = bool(st['rejected'] and st['guard'])
        alive = st['rejected']
        res[k] = st
    return res


def main():
    ed, p12, p13, p16, const_path, out_dir = sys.argv[1:7]
    C = GATE.freeze_gate(const_path, check_artifacts=False)
    h = GATE.part21_hash()
    cf = os.path.join(ed, 'cf'); mk = os.path.join(cf, 'SCORED.marker'); summ = os.path.join(cf, 'part21_summary.json')
    crashfix = os.environ.get('PV3_CRASHFIX') == '1'
    if os.path.exists(mk) and not (crashfix and not os.path.exists(summ)):
        raise SystemExit('refused: Part 21 was already scored (%s)' % mk)
    Z, manifest, epochs = {}, {}, {}
    for d, (t, part) in DIRS.items():
        for s in C['run_seeds'][t]:
            for g in range(5):
                fe = os.path.join(cf, 'e2e21_%s_s%d_g%d.npz' % (t, s, g))
                fp = (os.path.join(p12, 'crosspop_%s_s%d_g%d_out.npz' % (d, s, g)) if part == 12 else
                      os.path.join(p13, 'mca_%s_s%d_g%d_out.npz' % (d, s, g)))
                f16 = os.path.join(p16, 'e2e16_%s_s%d_g%d.npz' % (t, s, g))
                for f in (fe, fp, f16):
                    if not os.path.exists(f):
                        raise SystemExit('refused: missing %s' % f)
                ze, zp, z16 = dict(np.load(fe)), dict(np.load(fp)), dict(np.load(f16))
                if str(ze.get('part21_hash')) != h:
                    raise SystemExit('refused: %s carries hash %s, not %s' % (fe, ze.get('part21_hash'), h))
                if not np.array_equal(ze['idx'], zp['idx']) or not np.array_equal(ze['idx'], z16['idx']):
                    raise SystemExit('refused: outcome rows of %s differ from %s or %s' % (fe, fp, f16))
                manifest[os.path.basename(fe)] = hashlib.sha256(open(fe, 'rb').read()).hexdigest()
                Z[d, s, g] = (zp, ze, z16)
                epochs.setdefault(t, []).append(int(ze['epochs']))
    open(mk, 'a').write(json.dumps(dict(part21_hash=h, manifest=manifest)) + '\n')    # every check passed: the single read
    rng = np.random.default_rng(2121)
    res = run_tests(Z, B, rng)
    rd = {k: S16.T_stat(rows_for(Z, k), B, rng) for k in READINGS}
    for k, _, _ in TESTS:
        if not res[k]['tested']:
            rd[k.lower() + '_untested'] = S16.T_stat(rows_for(Z, k), B, rng)
    S = dict(tests=res, readings=rd, epochs={t: dict(mean=float(np.mean(v)), min=int(min(v)), max=int(max(v))) for t, v in epochs.items()},
             hp=C['hp'], part21_hash=h, manifest=manifest)
    json.dump(S, open(summ, 'w'), indent=1, default=float)
    os.makedirs(out_dir, exist_ok=True)
    shutil.copyfile(summ, os.path.join(out_dir, 'part21_summary.json'))
    print(json.dumps({k: (v['T'], v['lo'], v['hi'], v['p'], v['tested'], v['rejected'], v['guard']) for k, v in res.items()}, default=float))


if __name__ == '__main__':
    main()
