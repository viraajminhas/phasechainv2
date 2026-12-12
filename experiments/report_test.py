"""Report on the saved test evaluation (test/test_{ds}_{backbone}_seed*.npz): per-seed AUROCs,
seed means, paired patient-cluster bootstrap CIs for seed-averaged differences, the executed
substitution census, and the pre-registered checks.

usage: python report_test.py <dataset> <backbone> [seeds...]
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pv3.data import ROOT, IGN                                   # noqa: E402
from pv3.metrics import auroc, patient_groups, cluster_boot, ci  # noqa: E402

STEPS = ['quality', 'segment', 'finding', 'diagnosis', 'per-cycle']
NAMES = ['conf', 'mcd', 'ens', 'rarity', 'blind', 'Z', 'geom', 'ZW', 'placebo', 'sites', 'period']
COMMON = [('Z', 'conf', 'repair'), ('ZW', 'Z', 'new evidence'), ('placebo', 'Z', 'placebo'),
          ('ZW', 'placebo', 'evidence vs placebo'), ('conf', 'blind', 'confidence above floor'),
          ('ZW', 'blind', 'ZW above floor'), ('ens', 'conf', 'ensemble vs confidence'), ('rarity', 'conf', 'rarity vs confidence')]
PAIRS = {
    'quality': COMMON,
    'segment': COMMON + [('period', 'conf', 'periodicity vs regularity'), ('ZW', 'period', 'ZW vs periodicity'),
                         ('geom', 'Z', 'geometry beyond stats'), ('ZW', 'geom', 'audio beyond geometry'),
                         ('placebo', 'geom', 'placebo vs geometry')],
    'finding': COMMON + [('ens', 'blind', 'ensemble above floor'), ('mcd', 'blind', 'MC-dropout above floor')],
    'diagnosis': COMMON + [('sites', 'conf', 'sites vs confidence'), ('ZW', 'ens', 'ZW vs ensemble')],
    'per-cycle': COMMON + [('ens', 'blind', 'ensemble above floor'), ('mcd', 'blind', 'MC-dropout above floor')],
}


PREFIX = 'dry_' if os.environ.get('PV3_DRYRUN') == '1' else 'test_'


def load(ds, backbone, seeds):
    files = sorted(glob.glob(os.path.join(ROOT, 'test', f'{PREFIX}{ds}_{backbone}_seed*.npz')))
    if seeds:
        files = [f for f in files if int(f.rsplit('seed', 1)[1][:-4]) in seeds]
    return [np.load(f) for f in files], [int(f.rsplit('seed', 1)[1][:-4]) for f in files]


def step_auroc(z, st, nm, ix):
    if st == 'per-cycle':
        if 'C_' + nm not in z:
            return float('nan')
        cv = z['cv'][ix]
        return auroc(z['cok'][ix][cv], z['C_' + nm][ix][cv])
    k = STEPS.index(st)
    if 'S_' + nm not in z:
        return float('nan')
    m = z['dfd'][ix, k]
    return auroc(z['y'][ix][m, k], z['S_' + nm][ix][m, k])


def census(z):
    """Executed oracle substitution: classifier on detector cycles (cascade) vs annotated cycles (oracle)."""
    diag = z['diag']
    use = (diag != IGN) & z['y2_def']
    dg, dsg = z['d'].argmax(-1), z['d_seg'].argmax(-1)
    okg, oks = (dg == diag)[use], (dsg == diag)[use]
    changed = (dg != dsg)[use]
    G = z['gt_m'].shape[1]
    ss, se, sm = z['seg_s'][:, :G], z['seg_e'][:, :G], z['seg_m'][:, :G]
    if ss.shape[1] < G:
        pad = G - ss.shape[1]
        ss = np.pad(ss, ((0, 0), (0, pad)), constant_values=-1.0)
        se = np.pad(se, ((0, 0), (0, pad)), constant_values=-1.0)
        sm = np.pad(sm, ((0, 0), (0, pad)), constant_values=False)
    gs, ge, gm = z['gt_s'], z['gt_e'], z['gt_m']
    inter = np.clip(np.minimum(ge[:, None, :], se[:, :, None]) - np.maximum(gs[:, None, :], ss[:, :, None]), 0, None)
    union = (ge[:, None, :] - gs[:, None, :]) + (se[:, :, None] - ss[:, :, None]) - inter
    iou = np.where(gm[:, None, :] & sm[:, :, None], inter / np.clip(union, 1e-6, None), 0.0)   # [n, seg, gt]
    fv, find = z['find_valid'], z['find']
    fseg, fgold = z['f_seg'].argmax(-1), z['f'].argmax(-1)
    best_gt, best_iou = iou.argmax(-1), iou.max(-1)
    matched = (best_iou >= 0.5) & sm
    lab_m = np.take_along_axis(find, best_gt, 1)
    valid_m = matched & np.take_along_axis(fv, best_gt, 1)
    deliv = np.zeros_like(fv)
    for i in range(fv.shape[0]):
        ok = (fseg[i] == lab_m[i]) & valid_m[i]
        deliv[i, best_gt[i][ok]] = True
    nv = fv.sum(1)
    has = nv > 0
    rec_seg = (deliv & fv).sum(1) / np.clip(nv, 1, None)
    rec_gold = ((fgold == find) & fv).sum(1) / np.clip(nv, 1, None)
    covered = ((iou.max(1) >= 0.5) & fv).sum() / max(fv.sum(), 1)
    y2u = z['y2'][use]
    zero = (z['seg_m'].sum(1) == 0)[use]
    return dict(n=int(use.sum()), zero_cycles=int(zero.sum()), zero_cycles_frac=zero.mean(),
                acc_oracle=okg.mean(), acc_cascade=oks.mean(), changed=changed.mean(),
                p_changed_given_segerr=changed[~y2u].mean() if (~y2u).any() else float('nan'),
                p_changed_given_segok=changed[y2u].mean() if y2u.any() else float('nan'),
                covered=covered, deliv_oracle=rec_gold[has].mean(), deliv_cascade=rec_seg[has].mean(),
                deliv_loss=(rec_gold - rec_seg)[has].mean())


def main():
    ds, backbone = sys.argv[1], sys.argv[2]
    seeds = [int(s) for s in sys.argv[3:]]
    Z, seeds = load(ds, backbone, seeds)
    n = len(Z[0]['test'])
    groups = patient_groups(Z[0]['patient'])
    allix = np.arange(n)
    out = {'dataset': ds, 'backbone': backbone, 'seeds': seeds, 'n_test': int(n), 'n_patients': len(groups),
           'auroc': {}, 'diff': {}, 'subst': {}}
    print('%s/%s %s | %d recordings, %d patients | seeds %s' % (ds, backbone, 'DRY RUN (validation)' if PREFIX == 'dry_' else 'TEST', n, len(groups), seeds))
    print('\nAUROC, mean over seeds (sd):')
    print('step        n   err | ' + ' '.join('%13s' % nm for nm in NAMES))
    for st in STEPS:
        if st == 'per-cycle':
            cnt, err = int(Z[0]['cv'].sum()), int((~Z[0]['cok'][Z[0]['cv']]).sum())
        else:
            k = STEPS.index(st)
            m = Z[0]['dfd'][:, k]
            cnt, err = int(m.sum()), int((~Z[0]['y'][m, k]).sum())
        row = []
        for nm in NAMES:
            a = np.array([step_auroc(z, st, nm, allix) for z in Z])
            out['auroc'][f'{st}/{nm}'] = {'per_seed': a.tolist(), 'mean': float(np.nanmean(a)) if not np.isnan(a).all() else None,
                                          'sd': float(np.nanstd(a)) if not np.isnan(a).all() else None}
            row.append('      -      ' if np.isnan(a).all() else '%.3f (%.3f)' % (np.nanmean(a), np.nanstd(a)))
        print('%-9s %5d %5d | %s' % (st, cnt, err, ' '.join(row)))
    print('  (counts from seed %d; the classifiers of other seeds differ slightly)' % seeds[0])

    print('\npaired differences of seed-averaged AUROC (patient-cluster bootstrap, 2000 reps, 95% CI):')
    for st, pairs in PAIRS.items():
        for a, b, lab in pairs:
            if any(np.isnan(step_auroc(z, st, x, allix)) for z in Z for x in (a, b)):
                continue

            def fn(ix, a=a, b=b, st=st):
                return float(np.mean([step_auroc(z, st, a, ix) - step_auroc(z, st, b, ix) for z in Z]))
            d = fn(allix)
            lo, hi = ci(cluster_boot(groups, fn, n_boot=2000, seed=1))
            out['diff'][f'{st}/{a}-{b}'] = {'label': lab, 'd': d, 'lo': lo, 'hi': hi}
            print('  %-9s %-24s %-7s - %-7s %+.3f [%+.3f, %+.3f]%s'
                  % (st, lab, a, b, d, lo, hi, ' *' if (lo > 0 or hi < 0) else ''))

    print('\nexecuted oracle substitution on test (mean over seeds, sd):')
    rows = [census(z) for z in Z]
    for key in rows[0]:
        v = np.array([r[key] for r in rows], float)
        out['subst'][key] = {'mean': float(v.mean()), 'sd': float(v.std())}
        print('  %-24s %.3f (%.3f)' % (key, v.mean(), v.std()))
    json.dump(out, open(os.path.join(ROOT, 'test', f'{PREFIX}report_{ds}_{backbone}.json'.replace('test_report', 'report')), 'w'), indent=1)


if __name__ == '__main__':
    main()
