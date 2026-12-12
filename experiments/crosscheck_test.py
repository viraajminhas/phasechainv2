"""Independent re-computation of headline test numbers straight from the raw npz files (no shared scoring code).
usage: python crosscheck_test.py"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import glob
import os

import numpy as np

ROOT = r'C:\Projects\PhaseChainV3'


def files(ds, v, sub='test', bb='audioset'):
    fs = sorted(glob.glob(os.path.join(ROOT, sub, 'method_%s_%s-%s_seed*.npz' % (ds, bb, v))),
                key=lambda f: int(f.rsplit('seed', 1)[1][:-4]))
    out = []
    for f in fs:
        with np.load(f) as z:
            out.append({k: z[k] for k in z.files if k in ('idx', 'has_diag', 'diag_true', 'detector_diag_none',
                                                          'oracle_diag_none', 'SC_diag_none', 'cand_diag', 'cand_kind',
                                                          'const_diag', 'detector_dpred_none')})
    return out, [int(f.rsplit('seed', 1)[1][:-4]) for f in fs]


def acc(z, key):
    hd = z['has_diag'].astype(bool)
    return float(z[key][hd].mean())


for ds in ('sprsound', 'icbhi', 'circor'):
    Z = {v: files(ds, v) for v in ('sq', 'det', 'edt', 'jit', 'grid')}
    seeds = Z['sq'][1]
    print('=== %s seeds %s n=%d' % (ds, seeds, len(Z['sq'][0][0]['idx'])))
    for v in ('sq', 'det', 'edt', 'jit', 'grid'):
        zs = Z[v][0]
        print('  %-4s detector %.3f oracle %.3f SC %.3f | per-seed detector %s' % (
            v, np.mean([acc(z, 'detector_diag_none') for z in zs]), np.mean([acc(z, 'oracle_diag_none') for z in zs]),
            np.mean([acc(z, 'SC_diag_none') for z in zs]), ' '.join('%.3f' % acc(z, 'detector_diag_none') for z in zs)))
    d = [acc(e, 'detector_diag_none') - acc(s, 'detector_diag_none') for e, s in zip(Z['edt'][0], Z['sq'][0])]
    print('  E1-style edt-sq detector: mean %+.3f per seed %s' % (np.mean(d), ' '.join('%+.3f' % x for x in d)))
    z0 = Z['sq'][0][0]
    if 'const_diag' in z0:
        print('  majority-class floor %.3f' % acc(z0, 'const_diag'))
    # macro recall, detector cycles
    for v in ('sq', 'edt'):
        mr = []
        for z in Z[v][0]:
            hd = z['has_diag'].astype(bool)
            y, p = z['diag_true'][hd], z['detector_dpred_none'][hd]
            mr.append(np.mean([((p == c) & (y == c)).sum() / max((y == c).sum(), 1) for c in np.unique(y)]))
        print('  macro recall %s %.3f' % (v, np.mean(mr)))
