"""DEV ONLY (fit -> validation; no test split): does a learned segmentation step close the findings gap?
For each dataset: train the frame tagger on FIT (seed), decode VALIDATION, and execute the existing heads
(status quo 'sq' and search-trained 'edt', final models trained on FIT) on detector, learned and annotated cycles.
usage: python dev_lseg.py <dataset> [seed] [key=value ...]   (overrides pv3.lseg.LS)
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pv3.data import Data, ROOT, FIT, VAL, IGN, boundary_iou   # noqa: E402
from pv3 import repair as R                                    # noqa: E402
from pv3 import lseg as L                                      # noqa: E402
from pv3 import edt as E                                       # noqa: E402
from pv3.metrics import patient_groups, cluster_boot, ci       # noqa: E402


def main():
    ds = sys.argv[1]
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 42
    for kv in sys.argv[3:]:
        k, v = kv.split('='); L.LS[k] = type(L.LS[k])(float(v)) if isinstance(L.LS[k], (int, float)) else v
    t0 = time.time()
    data = Data(ds, 'audioset')
    fit, val = data.idx(FIT), data.idx(VAL)
    tagger = L.train_tagger(data, fit, seed)
    probs = L.predict_probs(tagger, data, val)
    ls_s, ls_e, ls_m = L.decode(probs, data)
    print('%s seed %d | tagger trained on %d FIT recordings, decoded %d VAL [%.0fs] | LS %s'
          % (ds, seed, len(fit), len(val), time.time() - t0, {k: L.LS[k] for k in ('d', 'epochs', 'thr_inside', 'thr_start', 'min_dur')}))
    it = torch.as_tensor(val, device=data.dev)
    sets = {'detector': (data.seg_s[it], data.seg_e[it], data.seg_m[it]),
            'learned': (ls_s, ls_e, ls_m),
            'oracle': (data.gt_s[it], data.gt_e[it], data.gt_m[it])}
    gs, ge, gm = data.gt_s[it], data.gt_e[it], data.gt_m[it]
    diag = data.diag[it]
    hd = (diag != IGN).cpu().numpy()
    hf = (data.find_valid[it].sum(1) > 0).cpu().numpy()
    groups = patient_groups(data.patient[val])
    res = {}
    for head in ('sq', 'edt'):
        clf = E.load_variant(data, ROOT, seed, head)
        for name, (s, e, m) in sets.items():
            rows = dict(iou=[], rec=[], prec=[], f1=[], diag=[], ncyc=[])
            for i in range(0, len(val), 64):
                sl = slice(i, i + 64)
                q, f, d, s2, e2, m2 = R.execute(clf, data, it[sl], s[sl], e[sl], m[sl])
                rc, pr, f1, _ = R.delivered_prf(data, it[sl], f, s2, e2, m2)
                rows['iou'] += boundary_iou(s[sl], e[sl], m[sl], gs[sl], ge[sl], gm[sl]).cpu().tolist()
                rows['rec'] += rc.cpu().tolist(); rows['prec'] += pr.cpu().tolist(); rows['f1'] += f1.cpu().tolist()
                rows['diag'] += (d.argmax(-1) == diag[sl]).float().cpu().tolist(); rows['ncyc'] += m[sl].sum(1).cpu().tolist()
            res[(head, name)] = {k: np.array(v) for k, v in rows.items()}
    ngt = gm.sum(1).cpu().numpy().clip(min=1)
    print('%-4s %-9s %8s %7s %7s %7s %9s %7s' % ('head', 'cycles', 'sym-IoU', 'recall', 'prec', 'F1', 'diag acc', 'cyc/gt'))
    for (head, name), r in res.items():
        print('%-4s %-9s %8.3f %7.3f %7.3f %7.3f %9.3f %7.2f' % (head, name, r['iou'].mean(), r['rec'][hf].mean(),
              r['prec'][hf].mean(), r['f1'][hf].mean(), r['diag'][hd].mean(), (r['ncyc'] / ngt).mean()))
    for head in ('sq', 'edt'):
        for met, mask in (('f1', hf), ('diag', hd)):
            a, b = res[(head, 'learned')][met], res[(head, 'detector')][met]

            def fn(ix, a=a, b=b, mask=mask):
                return float((a[ix][mask[ix]] - b[ix][mask[ix]]).mean())
            dd = fn(np.arange(len(val))); lo, hi = ci(cluster_boot(groups, fn, n_boot=1000, seed=1))
            print('  %s heads: learned - detector %-4s %+.3f [%+.3f, %+.3f]' % (head, met, dd, lo, hi))
    print('DEV_LSEG_DONE [%.0fs]' % (time.time() - t0))


if __name__ == '__main__':
    main()
