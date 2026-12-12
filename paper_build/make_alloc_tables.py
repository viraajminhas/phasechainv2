"""Part 10 (DRAFT) analysis: blame-guided versus local-error-guided step upgrades.

  python make_alloc_tables.py dev <alloc_dev_dir> [ds ...]
      DEV REHEARSAL: the validation clusters are split in two halves (cluster hash); decisions use blame and
      local error from one half, realized gains are read on the other half, and the roles are swapped.
  (test mode, after the freeze: decisions from the dev files, outcomes from the clean test files)

Definitions (per dataset, seed, state (a, b) of the grid; accuracy over recordings with a record label):
  A_xy(a, b)  accuracy of the composed label with segmentation (x) and labelling (y) annotated (1) or not (0)
  blame       phi_seg = ((A10 - A00) + (A11 - A01)) / 2 ; phi_lab = ((A01 - A00) + (A11 - A10)) / 2
  local error e_seg(a) = 1 - unit F1 (one-to-one, IoU >= 0.5); e_lab(b) = 1 - accuracy of L on annotated units
  decision states: a, b <= 1/2; upgrade = double one step's annotated clusters (real retraining)
  realized gains G_seg = A00(2a, b) - A00(a, b); G_lab = A00(a, 2b) - A00(a, b)
  rules: blame -> argmax phi; local -> argmax e; both compared by the realized gain of the chosen upgrade
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import glob
import hashlib
import json
import os
import sys

import numpy as np

IGN = -100


def load(d, ds):
    fs = sorted(glob.glob(os.path.join(d, 'alloc_%s_seed*.npz' % ds)))
    return {int(f.split('seed')[-1][:-4]): dict(np.load(f, allow_pickle=False)) for f in fs}


def half_of(patients, salt='part10'):
    return np.array([int(hashlib.md5(('%s_%d' % (salt, p)).encode()).hexdigest(), 16) % 2 for p in patients])


def acc_grid(z, key, sel):
    y = z['y']; ok = sel & (y != IGN)
    return (z[key][..., ok] == y[ok]).mean(-1)


def local_errors(z, sel):
    f1 = 2 * z['seg_hits'][:, sel].sum(1) / np.maximum(1, z['seg_npred'][:, sel].sum(1) + z['seg_nann'][:, sel].sum(1))
    la = z['lab_correct'][:, sel].sum(1) / np.maximum(1, z['lab_valid'][:, sel].sum(1))
    return 1 - f1, 1 - la


def blame(z, sel, prefix='v'):
    A = {k: acc_grid(z, prefix + k, sel) for k in ('00', '10', '01', '11')}
    ps = ((A['10'] - A['00']) + (A['11'] - A['01'])) / 2
    pl = ((A['01'] - A['00']) + (A['11'] - A['10'])) / 2
    return ps, pl, A


def decisions(z, sel_dec, sel_out):
    """one row per decision state: blame/local choice from sel_dec, realized gains on sel_out."""
    fr = list(z['fracs'])
    ps, pl, _ = blame(z, sel_dec)
    es, el = local_errors(z, sel_dec)
    A = acc_grid(z, 'v00', sel_out)
    es_o, el_o = local_errors(z, sel_out)
    rows = []
    for i in range(len(fr) - 1):
        for j in range(len(fr) - 1):
            gs, gl = A[i + 1, j] - A[i, j], A[i, j + 1] - A[i, j]
            b_ch = 'lab' if pl[i, j] > ps[i, j] else 'seg'
            l_ch = 'lab' if el[j] > es[i] else 'seg'
            rows.append(dict(a=fr[i], b=fr[j], phi_seg=ps[i, j], phi_lab=pl[i, j], e_seg=es[i], e_lab=el[j],
                             G_seg=gs, G_lab=gl, blame=b_ch, local=l_ch,
                             G_blame=gl if b_ch == 'lab' else gs, G_local=gl if l_ch == 'lab' else gs,
                             best=max(gs, gl),
                             c_seg=(es_o[i] - es_o[i + 1]) / max(es_o[i], 1e-9), c_lab=(el_o[j] - el_o[j + 1]) / max(el_o[j], 1e-9)))
    return rows


def main():
    mode, d = sys.argv[1], sys.argv[2]
    dss = sys.argv[3:] or ['sprsound', 'hflung']
    out = {}
    for ds in dss:
        Z = load(d, ds)
        if not Z:
            continue
        print('=== %s: seeds %s' % (ds, sorted(Z)))
        allrows = []
        for seed, z in sorted(Z.items()):
            hd = z['y'] != IGN
            full = np.ones(len(z['y']), bool)
            A = acc_grid(z, 'v00', full)
            ps, pl, AA = blame(z, full)
            es, el = local_errors(z, full)
            print('seed %d  accuracy grid (rows seg frac, cols lab frac); const %.3f' % (seed, (z['y'][hd] == z['const']).mean()))
            for i, a in enumerate(z['fracs']):
                print('  a=%.3f acc %s | phi_seg %s | phi_lab %s | e_seg %.3f e_lab(b=a) %.3f' % (
                    a, ' '.join('%.3f' % v for v in A[i]), ' '.join('%+.3f' % v for v in ps[i]),
                    ' '.join('%+.3f' % v for v in pl[i]), es[i], el[i]))
            h = half_of(z['patient'])
            for k in (0, 1):
                for r in decisions(z, h == k, h != k):
                    r.update(seed=seed, half=k); allrows.append(r)
        if not allrows:
            continue
        R = allrows
        dis = [r for r in R if r['blame'] != r['local']]
        mean = lambda xs: float(np.mean(xs)) if xs else float('nan')
        print('decisions %d (states x seeds x halves); blame and local disagree in %d' % (len(R), len(dis)))
        print('  mean realized gain: blame-chosen %+.4f | local-chosen %+.4f | best %+.4f | seg %+.4f | lab %+.4f'
              % (mean([r['G_blame'] for r in R]), mean([r['G_local'] for r in R]), mean([r['best'] for r in R]),
                 mean([r['G_seg'] for r in R]), mean([r['G_lab'] for r in R])))
        print('  where they disagree: blame %+.4f vs local %+.4f (diff %+.4f)' % (
            mean([r['G_blame'] for r in dis]), mean([r['G_local'] for r in dis]),
            mean([r['G_blame'] - r['G_local'] for r in dis])))
        right = [r for r in R if abs(r['G_lab'] - r['G_seg']) > 0]
        print('  sign accuracy (which upgrade gains more): blame %.2f | local %.2f | always-lab %.2f | always-seg %.2f (n=%d)' % (
            mean([(r['blame'] == 'lab') == (r['G_lab'] > r['G_seg']) for r in right]),
            mean([(r['local'] == 'lab') == (r['G_lab'] > r['G_seg']) for r in right]),
            mean([r['G_lab'] > r['G_seg'] for r in right]), mean([r['G_seg'] > r['G_lab'] for r in right]), len(right)))
        pf = np.array([[r['phi_seg'] * r['c_seg'], r['phi_lab'] * r['c_lab']] for r in R]).ravel()
        gg = np.array([[r['G_seg'], r['G_lab']] for r in R]).ravel()
        if pf.std() > 0 and gg.std() > 0:
            print('  forecast phi*c vs realized gain: r %.3f, slope %.3f' % (np.corrcoef(pf, gg)[0, 1], np.polyfit(pf, gg, 1)[0]))
        out[ds] = dict(rows=[{k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()} for r in R])
    json.dump(out, open(os.path.join(d, 'alloc_dev_summary.json'), 'w'), indent=1, default=float)


if __name__ == '__main__':
    main()
