"""DEV ONLY (fit -> validation; no test split): a joint frame tagger that segments AND labels findings.
Compares findings F1 when the learned units are labelled by the joint tagger itself vs by the existing heads
(sq, edt) executed on the same units, and the joint tagger's labels on annotated units (labelling quality alone).
usage: python dev_joint.py <dataset> [seed]
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pv3.data import Data, ROOT, FIT, VAL, boundary_iou   # noqa: E402
from pv3 import repair as R                               # noqa: E402
from pv3 import lseg as L                                 # noqa: E402
from pv3 import edt as E                                  # noqa: E402
from pv3.metrics import patient_groups, cluster_boot, ci  # noqa: E402


def main():
    ds = sys.argv[1]
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 42
    t0 = time.time()
    data = Data(ds, 'audioset')
    K = data.cfg['n_find']
    fit, val = data.idx(FIT), data.idx(VAL)
    it = torch.as_tensor(val, device=data.dev)
    hf = (data.find_valid[it].sum(1) > 0).cpu().numpy()
    groups = patient_groups(data.patient[val])
    gs, ge, gm = data.gt_s[it], data.gt_e[it], data.gt_m[it]
    rows = {}
    for joint in (False, True):
        tag = L.train_tagger(data, fit, seed, joint=joint)
        probs = L.predict_probs(tag, data, val)
        s, e, m = L.decode(probs, data)
        iou = boundary_iou(s, e, m, gs, ge, gm).mean().item()
        print('%s seed %d joint=%s: learned-step agreement %.3f [%.0fs]' % (ds, seed, joint, iou, time.time() - t0))
        heads = {'sq': E.load_variant(data, ROOT, seed, 'sq'), 'edt': E.load_variant(data, ROOT, seed, 'edt')}
        for hname, clf in heads.items():
            f1 = []
            for i in range(0, len(val), 64):
                sl = slice(i, i + 64)
                q, f, d, s2, e2, m2 = R.execute(clf, data, it[sl], s[sl], e[sl], m[sl])
                f1 += R.delivered_prf(data, it[sl], f, s2, e2, m2)[2].cpu().tolist()
            rows[('joint' if joint else 'plain') + '-units/' + hname] = np.array(f1)
        if joint:
            for cname, (cs, ce, cm) in (('learned', (s, e, m)), ('oracle', (gs, ge, gm))):
                ul = L.unit_logits(probs, cs, ce, cm, K)
                rc, pr, f1, _ = R.delivered_prf(data, it, ul, cs, ce, cm)
                rows['joint-units/tagger' if cname == 'learned' else 'oracle-units/tagger'] = f1.cpu().numpy()
    print('%-26s %7s' % ('cycles/labeller', 'F1'))
    for k, v in rows.items():
        print('%-26s %7.3f' % (k, v[hf].mean()))
    for a, b in (('joint-units/tagger', 'joint-units/sq'), ('joint-units/tagger', 'joint-units/edt'),
                 ('joint-units/tagger', 'plain-units/sq'), ('joint-units/sq', 'plain-units/sq')):
        A, B = rows[a], rows[b]

        def fn(ix, A=A, B=B):
            return float((A[ix][hf[ix]] - B[ix][hf[ix]]).mean())
        dd = fn(np.arange(len(val))); lo, hi = ci(cluster_boot(groups, fn, n_boot=1000, seed=1))
        print('  %s - %s: %+.3f [%+.3f, %+.3f]' % (a, b, dd, lo, hi))
    print('DEV_JOINT_DONE [%.0fs]' % (time.time() - t0))


if __name__ == '__main__':
    main()
