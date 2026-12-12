"""Post-hoc robustness readings for Part 8 (HF_Lung test outputs; nothing is re-run or re-scored; labelled post hoc):
(1) joint bootstrap resampling clusters AND seeds (seed variance inside the interval) for P2, P3, P5, P6, P7;
(2) Littmann-only (steth_) P2 and P3 with cluster-bootstrap intervals;
(3) effective number of clusters (Kish: (sum n)^2 / sum n^2) and the largest cluster's share.
usage: python make_hf_robust.py <hf_test_dir> <out_dir>   -> numbers_hf_robust.tex, hf_robust.json"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import json
import os
import sys

import numpy as np

SEEDS = [42, 123, 456, 789, 1234]
DIG = dict(zip('0123456789', ['Zero', 'One', 'Two', 'Three', 'Four', 'Five', 'Six', 'Seven', 'Eight', 'Nine']))


def mname(*p):
    s = 'Hr' + ''.join(x[:1].upper() + x[1:] for x in p)
    return ''.join(c for c in ''.join(DIG.get(ch, ch) for ch in s) if c.isalpha())


def main():
    src, out = sys.argv[1], sys.argv[2]
    Z = [dict(np.load(os.path.join(src, f'hf_seed{s}.npz'), allow_pickle=True)) for s in SEEDS]
    y = Z[0]['y']; pat = Z[0]['patient']; hf = Z[0]['has_find'].astype(bool)
    acc = lambda k: np.stack([(z[k] == y).astype(float) for z in Z])                   # [seeds, n]
    const = np.stack([(np.full(len(y), int(z['const'])) == y).astype(float) for z in Z])
    D = {'PTwo': acc('cc_diag') - acc('det_diag'), 'PThree': acc('cc_diag') - const, 'PFive': acc('cc_diag') - acc('geo_diag'),
         'PSeven': acc('cc_diag') - acc('lrn_diag'),
         'PSix': np.stack([z['cc_f1'].astype(float) - z['det_f1'].astype(float) for z in Z])}
    groups = [np.flatnonzero(pat == p) for p in np.unique(pat)]
    rng = np.random.default_rng(7); res = {}; mac = []
    for k, M in D.items():
        mask = hf if k == 'PSix' else np.ones(len(y), bool)
        reps = []
        for _ in range(4000):
            ix = np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])
            ix = ix[mask[ix]]
            sd = rng.integers(0, len(SEEDS), len(SEEDS))
            reps.append(M[sd][:, ix].mean())
        lo, hi = np.percentile(reps, [2.5, 97.5]); d = M[:, mask].mean()
        res[k] = dict(d=float(d), lo=float(lo), hi=float(hi))
        mac += [(mname(k, 'joint'), '%+.3f' % d), (mname(k, 'jointLo'), '%+.3f' % lo), (mname(k, 'jointHi'), '%+.3f' % hi)]
    st = np.array([str(r).startswith('hf_steth') for r in Z[0]['rid']])
    sg = [np.flatnonzero(pat[st] == p) for p in np.unique(pat[st])]
    for k in ('PTwo', 'PThree'):
        M = D[k][:, st].mean(0); reps = []
        for _ in range(4000):
            ix = np.concatenate([sg[g] for g in rng.integers(0, len(sg), len(sg))]); reps.append(M[ix].mean())
        lo, hi = np.percentile(reps, [2.5, 97.5])
        res['steth_' + k] = dict(d=float(M.mean()), lo=float(lo), hi=float(hi), n=int(st.sum()), clusters=len(sg))
        mac += [(mname('steth', k), '%+.3f' % M.mean()), (mname('steth', k, 'Lo'), '%+.3f' % lo), (mname('steth', k, 'Hi'), '%+.3f' % hi)]
    sizes = np.array([len(g) for g in groups])
    keff = sizes.sum() ** 2 / (sizes ** 2).sum()
    res['clusters'] = dict(k=len(groups), k_eff=float(keff), largest_share=float(sizes.max() / sizes.sum()), steth_n=int(st.sum()), steth_clusters=len(sg))
    mac += [(mname('clusters'), str(len(groups))), (mname('clustersEff'), '%.0f' % keff), (mname('largestPct'), '%.0f' % (100 * sizes.max() / sizes.sum())),
            (mname('stethN'), str(int(st.sum()))), (mname('stethClusters'), str(len(sg)))]
    os.makedirs(out, exist_ok=True)
    json.dump(res, open(os.path.join(out, 'hf_robust.json'), 'w'), indent=1)
    open(os.path.join(out, 'numbers_hf_robust.tex'), 'w').write(''.join(chr(92) + 'newcommand{' + chr(92) + '%s}{%s}\n' % m for m in mac))
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
