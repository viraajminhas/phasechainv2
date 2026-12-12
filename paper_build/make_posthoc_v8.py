"""Post-hoc readings for the final paper (labelled post hoc; nothing re-run or re-scored):
(1) leave-one-cluster-out jackknife intervals for HF_Lung P2 and P3 (small-cluster sensitivity; 41 clusters, ~12 effective);
(2) cluster-bootstrap intervals for the executed blame shares (segmentation / labelling / rule) of PhaseChain errors on
    SPRSound (Part 6 test) and HF_Lung (Part 8 test), seeds pooled as in the papers' point estimates.
usage: python make_posthoc_v8.py <final_dir> <out_dir>   -> numbers_posthoc.tex, posthoc.json"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import json
import os
import sys

import numpy as np

SEEDS = [42, 123, 456, 789, 1234]
IGN = -100
DIG = dict(zip('0123456789', ['Zero', 'One', 'Two', 'Three', 'Four', 'Five', 'Six', 'Seven', 'Eight', 'Nine']))


def mname(*p):
    s = 'Ph' + ''.join(x[:1].upper() + x[1:] for x in p)
    return ''.join(c for c in ''.join(DIG.get(ch, ch) for ch in s) if c.isalpha())


def jackknife(D, pat):
    """D [n] per-recording seed-averaged difference; leave-one-cluster-out jackknife 95% interval (t, k-1 df)."""
    from scipy import stats
    cl = np.unique(pat); k = len(cl)
    est = np.array([D[pat != c].mean() for c in cl])
    se = np.sqrt((k - 1) / k * ((est - est.mean()) ** 2).sum())
    t = stats.t.ppf(0.975, k - 1)
    return float(D.mean()), float(D.mean() - t * se), float(D.mean() + t * se)


def blame_ci(Zs, ykey, keys, pat, rng, n_boot=2000):
    """shares of composed errors fixed by segmentation, then labels, else the rule; cluster bootstrap over recordings."""
    y = Zs[0][ykey]; hd = y != IGN
    cc, gs, an = keys
    W = np.stack([hd & (z[cc] != y) for z in Zs]); G = np.stack([z[gs] == y for z in Zs]); N = np.stack([z[an] == y for z in Zs])

    def shares(ix):
        w = W[:, ix]; g = G[:, ix]; n = N[:, ix]
        e = w.sum(); s = (w & g).sum(); l = (w & ~g & n).sum()
        return np.array([s, l, e - s - l]) / max(e, 1)
    groups = [np.flatnonzero(pat == p) for p in np.unique(pat)]
    point = shares(np.arange(len(y)))
    reps = np.array([shares(np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])) for _ in range(n_boot)])
    lo, hi = np.percentile(reps, [2.5, 97.5], axis=0)
    return point, lo, hi


def main():
    src, out = sys.argv[1], sys.argv[2]
    res, mac = {}, []
    H = [dict(np.load(os.path.join(src, 'hf_test', f'hf_seed{s}.npz'), allow_pickle=True)) for s in SEEDS]
    y = H[0]['y']; pat = H[0]['patient']
    acc = lambda k: np.mean([(z[k] == y).astype(float) for z in H], 0)
    const = np.mean([(np.full(len(y), int(z['const'])) == y).astype(float) for z in H], 0)
    for name, D in (('PTwo', acc('cc_diag') - acc('det_diag')), ('PThree', acc('cc_diag') - const)):
        d, lo, hi = jackknife(D, pat)
        res['hf_' + name + '_jackknife'] = dict(d=d, lo=lo, hi=hi)
        mac += [(mname('hf', name, 'jk'), '%+.3f' % d), (mname('hf', name, 'jkLo'), '%+.3f' % lo), (mname('hf', name, 'jkHi'), '%+.3f' % hi)]
    rng = np.random.default_rng(3)
    p, lo, hi = blame_ci(H, 'y', ('cc_diag', 'cc_diag_goldseg', 'cc_diag_annot'), pat, rng)
    S = [dict(np.load(os.path.join(src, 'compose_test', f'compose_sprsound_seed{s}.npz'), allow_pickle=True)) for s in SEEDS]
    p2, lo2, hi2 = blame_ci(S, 'y', ('cc_diag', 'cc_diag_goldseg', 'cc_diag_annot'), S[0]['patient'], rng)
    for ds, (pp, ll, hh) in (('hf', (p, lo, hi)), ('spr', (p2, lo2, hi2))):
        for k, nm in enumerate(('seg', 'lab', 'rule')):
            res[f'{ds}_blame_{nm}'] = dict(share=float(pp[k]), lo=float(ll[k]), hi=float(hh[k]))
            mac += [(mname(ds, 'blame', nm), '%.0f' % (100 * pp[k])), (mname(ds, 'blame', nm, 'Lo'), '%.0f' % (100 * ll[k])),
                    (mname(ds, 'blame', nm, 'Hi'), '%.0f' % (100 * hh[k]))]
    os.makedirs(out, exist_ok=True)
    json.dump(res, open(os.path.join(out, 'posthoc.json'), 'w'), indent=1)
    open(os.path.join(out, 'numbers_posthoc.tex'), 'w').write(''.join(chr(92) + 'newcommand{' + chr(92) + '%s}{%s}\n' % m for m in mac))
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
