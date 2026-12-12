"""Part 10 post-hoc readings requested by the final review panel (computed AFTER the single read, from the saved decision
and outcome files; no test, no threshold; labelled post hoc in the paper):
  * the majority-class floor on the outcome sets (training-pool majority of each fold, scored on that fold's outcomes)
    and the full-data (1, 1) decoupled pipeline's accuracy on the same records;
  * numbers of outcome patients / clusters;
  * a 95% interval for the accuracy-currency P1 effect per arena (same cells, same two-level bootstrap as the scorer);
  * a 95% interval for the never-read intra-patient guard (Brier, same cells);
  * 95% patient-bootstrap intervals for each triage policy's accuracy.

  python make_part10_posthoc.py <part10_out_dir> <alloc_dir> <triage_dir> <out_tex>
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import part10_rules as PR       # noqa: E402
from score_part10 import T_stat, gains    # noqa: E402

B = 2000


def f3(x):
    return '%+.3f' % x if (x is not None and x == x) else 'n/a'


def main():
    od, alloc, tdir, out = sys.argv[1:5]
    D = json.load(open(os.path.join(od, 'decisions.json')))
    rng = np.random.default_rng(77)
    M, J = [], {}
    add = lambda k, v: M.append((k, v))
    names = {'A1': 'Spr', 'A2': 'Hf'}
    for a, A in D['arenas'].items():
        n = names[a]
        Z = {}
        for key, f in A['files'].items():
            s, g = map(int, key.split('_'))
            Z[s, g] = dict(np.load(os.path.join(alloc, 'cf', f['out'])))
        s0 = sorted({k[0] for k in Z})[0]
        const_acc, full_acc, pats = [], [], set()
        for (s, g), z in Z.items():
            ok = PR.scored(z)
            if s == s0:
                const_acc.append(((z['y'][ok] == int(z['const'])).sum(), ok.sum()))
                pats |= set(z['patient'][ok].tolist())
            full_acc.append((z['v00'][-1, -1][ok] == z['y'][ok]).mean())
        add('Pq%sConstAcc' % n, '%.3f' % (sum(c for c, _ in const_acc) / sum(t for _, t in const_acc)))
        add('Pq%sFullAcc' % n, '%.3f' % np.mean(full_acc))
        add('Pq%sPatients' % n, str(len(pats)))
        rows_acc, rows_intra = [], []
        for c in A['cells']:
            if not (c['blame'] != c[A['rstar']] and c['confident']):
                continue
            zo = Z[c['seed'], c['g']]
            (gs, gl), ok = gains(zo, 'acc', c['ia'], c['ib'])
            pick = lambda r: gs if c[r] == 'seg' else gl
            rows_acc.append((c['seed'], zo['patient'][ok], pick('blame') - pick(A['rstar'])))
            if A['ds'] == 'sprsound':
                (bs_, bl_), _ = gains(zo, A['currency'], c['ia'], c['ib'])
                pk = lambda r: bs_ if c[r] == 'seg' else bl_
                it = zo['split'][ok] == 2
                if it.any():
                    rows_intra.append((c['seed'], zo['patient'][ok][it], (pk('blame') - pk(A['rstar']))[it]))
        st = T_stat(rows_acc, B, rng)
        add('Pq%sAccT' % n, f3(st['T'])); add('Pq%sAccLo' % n, f3(st['lo'])); add('Pq%sAccHi' % n, f3(st['hi']))
        J[a] = dict(acc={k: v for k, v in st.items() if k != 'boot'})
        if rows_intra:
            si = T_stat(rows_intra, B, rng)
            add('PqIntraT', f3(si['T'])); add('PqIntraLo', f3(si['lo'])); add('PqIntraHi', f3(si['hi']))
            add('PqIntraPatients', str(len(np.unique(np.concatenate([r[1] for r in rows_intra])))))
            J['intra'] = {k: v for k, v in si.items() if k != 'boot'}
    # triage intervals (patient bootstrap of seed-averaged per-record correctness)
    fs = sorted(glob.glob(os.path.join(tdir, 'triage_cf_sprsound_s*_g*.npz')))
    by = {}
    for f in fs:
        seed = int(os.path.basename(f).split('_s')[-1].split('_')[0])
        by.setdefault(seed, []).append(dict(np.load(f)))
    pol = ('none', 'rand', 'sal', 'conf', 'abn', 'evsi', 'oracle')
    seeds = sorted(by)
    order = None
    C = {}
    for p in pol:
        per_seed = []
        for s in seeds:
            zs = sorted(by[s], key=lambda z: int(z['idx'][0]))
            rid = np.concatenate([z['rid'][z['y'] != PR.IGN] for z in zs])
            o = np.argsort(rid)
            per_seed.append(np.concatenate([(z['pred_' + p] == z['y'])[z['y'] != PR.IGN] for z in zs])[o])
            order = np.concatenate([z['patient'][z['y'] != PR.IGN] for z in zs])[o]
        C[p] = np.mean(per_seed, 0)
    up = np.unique(order); idx = [np.flatnonzero(order == u) for u in up]
    boots = [np.concatenate([idx[i] for i in rng.integers(len(up), size=len(up))]) for _ in range(B)]
    J['triage'] = {}
    for p in pol:
        bs = np.array([C[p][i].mean() for i in boots])
        lo, hi = np.percentile(bs, [2.5, 97.5])
        J['triage'][p] = dict(acc=float(C[p].mean()), lo=float(lo), hi=float(hi))
        lab = {'none': 'None', 'rand': 'Rand', 'sal': 'Sal', 'conf': 'Conf', 'abn': 'Abn', 'evsi': 'Evsi', 'oracle': 'Oracle'}[p]
        add('PqTri%sLo' % lab, '%.3f' % lo); add('PqTri%sHi' % lab, '%.3f' % hi)
    add('PqTriPatients', str(len(up)))
    for k, _ in M:
        assert k.isalpha(), k
    open(out, 'w').write('% post hoc readings from the saved Part-10 outputs (make_part10_posthoc.py)\n'
                         + '\n'.join('\\newcommand{\\%s}{%s}' % kv for kv in M) + '\n')
    json.dump(J, open(os.path.join(od, 'part10_posthoc.json'), 'w'), indent=1)
    print('\n'.join('%s = %s' % kv for kv in M))


if __name__ == '__main__':
    main()
