"""Score pre-registered E8 (encoder replication, PREREGISTRATION.md Part 4): SPRSound with the SAM encoder,
detector+edt minus detector+sq diagnosis accuracy, point >= +0.05 and 95% patient-cluster CI > 0 (per-seed
signs reported, not scored). Reads <root>/<sub>/method_sprsound_sam-{sq,edt}_seed*.npz.

usage: python score_e8.py <out_dir> [test|dev]
writes: <out_dir>/e8_summary.json, <out_dir>/numbers_e8.tex, <out_dir>/prereg_e8_rows.tex
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pv3.metrics import patient_groups, cluster_boot, ci   # noqa: E402

ROOT = os.environ.get('PV3_ROOT', r'C:\Projects\PhaseChainV3')
TEST_SEEDS = (42, 123, 456, 789, 1234)


def load(sub, variant):
    files = sorted(glob.glob(os.path.join(ROOT, sub, f'method_sprsound_sam-{variant}_seed*.npz')),
                   key=lambda f: int(f.rsplit('seed', 1)[1][:-4]))
    seeds = [int(f.rsplit('seed', 1)[1][:-4]) for f in files]
    Z = []
    for f in files:
        with np.load(f) as z:
            Z.append({k: z[k] for k in ('idx', 'patient', 'has_diag', 'detector_diag_none', 'oracle_diag_none')})
    return Z, seeds


def main():
    out = sys.argv[1]
    sub = sys.argv[2] if len(sys.argv) > 2 else 'test'
    os.makedirs(out, exist_ok=True)
    Zs, ss = load(sub, 'sq')
    Ze, se = load(sub, 'edt')
    if ss != se or not ss:
        raise SystemExit('seed sets differ or are empty: sq %s edt %s' % (ss, se))
    if sub == 'test' and sorted(ss) != sorted(TEST_SEEDS):
        raise SystemExit('refusing to score E8 on the test split: seeds %s, need %s' % (ss, TEST_SEEDS))
    for a, b in zip(Zs, Ze):
        assert (a['idx'] == b['idx']).all() and (a['idx'] == Zs[0]['idx']).all(), 'recording order differs'
    hd = Zs[0]['has_diag'].astype(bool)
    groups = patient_groups(Zs[0]['patient'][hd])
    XE = [z['detector_diag_none'][hd].astype(float) for z in Ze]
    XS = [z['detector_diag_none'][hd].astype(float) for z in Zs]

    def fn(ix):
        return float(np.mean([(xe[ix] - xs[ix]).mean() for xe, xs in zip(XE, XS)]))
    d = fn(np.arange(hd.sum()))
    lo, hi = ci(cluster_boot(groups, fn, n_boot=2000, seed=1))
    per_seed = [float((xe - xs).mean()) for xe, xs in zip(XE, XS)]
    ok = d >= 0.05 and lo > 0
    acc = dict(sq_det=float(np.mean([x.mean() for x in XS])), edt_det=float(np.mean([x.mean() for x in XE])),
               sq_orc=float(np.mean([z['oracle_diag_none'][hd].mean() for z in Zs])),
               edt_orc=float(np.mean([z['oracle_diag_none'][hd].mean() for z in Ze])))
    obs = '%+.3f [%+.3f, %+.3f], seeds %d/%d $>0$' % (d, lo, hi, sum(x > 0 for x in per_seed), len(per_seed))
    print('E8 %s | %s | %s' % ('PASS' if ok else 'FAIL', obs, json.dumps({k: round(v, 3) for k, v in acc.items()})))
    json.dump(dict(mode=sub, d=d, lo=lo, hi=hi, per_seed=per_seed, ok=bool(ok), seeds=ss, n=int(hd.sum()),
                   patients=len(groups), **acc), open(os.path.join(out, 'e8_summary.json'), 'w'), indent=1)
    open(os.path.join(out, 'prereg_e8_rows.tex'), 'w').write(
        '%% mode=%s\nE8 & SAM encoder, SPRSound diag.: search-trained$-$status-quo heads $\\ge+0.05$, CI$>0$ & %s & %s \\\\\n'
        % (sub, obs, r'\checkmark' if ok else r'$\times$'))
    lines = ['\\newcommand{\\EeightD}{%+.3f}' % d, '\\newcommand{\\EeightLo}{%+.3f}' % lo, '\\newcommand{\\EeightHi}{%+.3f}' % hi,
             '\\newcommand{\\EeightSeeds}{%s}' % ', '.join('%+.3f' % x for x in per_seed),
             '\\newcommand{\\EeightSqDet}{%.3f}' % acc['sq_det'], '\\newcommand{\\EeightEdtDet}{%.3f}' % acc['edt_det'],
             '\\newcommand{\\EeightSqOrc}{%.3f}' % acc['sq_orc'], '\\newcommand{\\EeightEdtOrc}{%.3f}' % acc['edt_orc']]
    open(os.path.join(out, 'numbers_e8.tex'), 'w').write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
