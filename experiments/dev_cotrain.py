"""DEV ONLY (fit -> validation; no test split): the co-trained cascade (learned step + heads trained on its
cross-fitted outputs) against status-quo (sq) and search-trained (edt) heads, on detector / learned / annotated cycles.
usage: python dev_cotrain.py <dataset> <seed> [<seed> ...]
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pv3.data import Data, ROOT, FIT, VAL, IGN, boundary_iou   # noqa: E402
from pv3 import repair as R                                    # noqa: E402
from pv3 import edt as E                                       # noqa: E402
from pv3 import cotrain as CT                                  # noqa: E402
from pv3.method import macro_recall                            # noqa: E402
from pv3.metrics import patient_groups, cluster_boot, ci       # noqa: E402


def evaluate(clf, data, it, s, e, m):
    rows = dict(f1=[], rec=[], prec=[], diag=[], dpred=[])
    for i in range(0, len(it), 64):
        sl = slice(i, i + 64)
        q, f, d, s2, e2, m2 = R.execute(clf, data, it[sl], s[sl], e[sl], m[sl])
        rc, pr, f1, _ = R.delivered_prf(data, it[sl], f, s2, e2, m2)
        rows['f1'] += f1.cpu().tolist(); rows['rec'] += rc.cpu().tolist(); rows['prec'] += pr.cpu().tolist()
        rows['diag'] += (d.argmax(-1) == data.diag[it[sl]]).float().cpu().tolist()
        rows['dpred'] += d.argmax(-1).cpu().tolist()
    return {k: np.array(v) for k, v in rows.items()}


def main():
    ds = sys.argv[1]
    seeds = [int(x) for x in sys.argv[2:]] or [42]
    data = Data(ds, 'audioset')
    val = data.idx(VAL); it = torch.as_tensor(val, device=data.dev)
    hd = (data.diag[it] != IGN).cpu().numpy(); hf = (data.find_valid[it].sum(1) > 0).cpu().numpy()
    y = data.diag[it].cpu().numpy()
    groups = patient_groups(data.patient[val])
    e_star = json.load(open(E.estar_path(ROOT, ds, 'audioset', 'edt')))['e_star']
    allres = []
    for seed in seeds:
        t0 = time.time()
        cyc, full = CT.crossfit_learned_cycles(data, seed)
        lsx = CT.train_cotrained_heads(data, data.idx(FIT), seed, e_star, cyc)
        sets = {'detector': (data.seg_s[it], data.seg_e[it], data.seg_m[it]),
                'learned': (cyc['s'][it], cyc['e'][it], cyc['m'][it]),
                'oracle': (data.gt_s[it], data.gt_e[it], data.gt_m[it])}
        heads = {'sq': E.load_variant(data, ROOT, seed, 'sq'), 'edt': E.load_variant(data, ROOT, seed, 'edt'), 'lsx': lsx}
        res = {(h, c): evaluate(clf, data, it, *sets[c]) for h, clf in heads.items() for c in sets}
        allres.append(res)
        iou_l = boundary_iou(*sets['learned'], data.gt_s[it], data.gt_e[it], data.gt_m[it]).mean().item()
        print('\n%s seed %d [%.0fs] | learned-step agreement %.3f (detector %.3f) | E* %d'
              % (ds, seed, time.time() - t0, iou_l, boundary_iou(*sets['detector'], data.gt_s[it], data.gt_e[it], data.gt_m[it]).mean().item(), e_star))
        print('%-4s %-9s %7s %7s %7s %9s %7s' % ('head', 'cycles', 'F1', 'recall', 'prec', 'diag acc', 'macroR'))
        for (h, c), r in res.items():
            print('%-4s %-9s %7.3f %7.3f %7.3f %9.3f %7.3f' % (h, c, r['f1'][hf].mean(), r['rec'][hf].mean(), r['prec'][hf].mean(),
                  r['diag'][hd].mean(), macro_recall(y[hd], r['dpred'][hd], IGN)))
    print('\n%s: mean over seeds %s' % (ds, seeds))
    for (h, c) in allres[0]:
        f1 = np.mean([r[(h, c)]['f1'][hf].mean() for r in allres]); dg = np.mean([r[(h, c)]['diag'][hd].mean() for r in allres])
        print('  %-4s %-9s F1 %.3f diag %.3f' % (h, c, f1, dg))
    for a, b, met, mask in ((('lsx', 'learned'), ('sq', 'detector'), 'f1', hf), (('lsx', 'learned'), ('sq', 'detector'), 'diag', hd),
                            (('lsx', 'learned'), ('edt', 'detector'), 'diag', hd), (('lsx', 'learned'), ('sq', 'learned'), 'f1', hf),
                            (('lsx', 'learned'), ('sq', 'learned'), 'diag', hd), (('lsx', 'oracle'), ('sq', 'oracle'), 'diag', hd)):
        A = [r[a][met] for r in allres]; B = [r[b][met] for r in allres]

        def fn(ix, A=A, B=B, mask=mask):
            return float(np.mean([(x[ix][mask[ix]] - z[ix][mask[ix]]).mean() for x, z in zip(A, B)]))
        dd = fn(np.arange(len(val))); lo, hi = ci(cluster_boot(groups, fn, n_boot=1000, seed=1))
        per = [float((x[mask] - z[mask]).mean()) for x, z in zip(A, B)]
        print('  %s - %s %-4s %+.3f [%+.3f, %+.3f] seeds %s' % ('+'.join(a), '+'.join(b), met, dd, lo, hi, ' '.join('%+.3f' % p for p in per)))
    print('DEV_COTRAIN_DONE')


if __name__ == '__main__':
    main()
