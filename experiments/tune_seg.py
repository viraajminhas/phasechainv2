"""Training-pool-only tuning of the step-2 verifier (5-fold patient CV; test never read).
usage: python tune_seg.py <dataset> <backbone> <seed> key=val ...   (overrides pv3.verifier.HP)
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pv3.data import Data, FIT, VAL
from pv3.outputs import Outputs
from pv3.clf import patient_folds
from pv3 import verifier as V
from pv3.metrics import auroc, patient_groups, cluster_boot, ci

ds, backbone, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
for kv in sys.argv[4:]:
    k, v = kv.split('='); V.HP[k] = type(V.HP[k])(float(v)) if isinstance(V.HP[k], (int, float)) else v
print('HP', V.HP)
t0 = time.time()
data = Data(ds, backbone); o = Outputs(data, seed)
pool = np.concatenate([data.idx(FIT), data.idx(VAL)])
folds = patient_folds(data.patient[pool], 5, 7000 + seed)
pt = torch.as_tensor(pool, device=data.dev)
y = o.y[pt, 1].cpu().numpy(); m = o.defd[pt, 1].cpu().numpy()
S = {}
for arm in ['Z', 'ZW', 'placebo']:
    S[arm] = np.full(len(pool), np.nan)
    for k in range(5):
        tr, te = pool[folds != k], pool[folds == k]
        S[arm][folds == k] = V.fit_score_seg(data, o, arm, tr, te, seed * 100 + k)
    print('%-8s AUROC %.3f  [%.0fs]' % (arm, auroc(y[m], S[arm][m]), time.time() - t0), flush=True)
groups = patient_groups(data.patient[pool])
def d(a, b):
    fn = lambda ix: auroc(y[ix][m[ix]], S[a][ix][m[ix]]) - auroc(y[ix][m[ix]], S[b][ix][m[ix]])
    lo, hi = ci(cluster_boot(groups, fn, n_boot=500, seed=1)); return fn(np.arange(len(pool))), lo, hi
for a, b in [('ZW', 'Z'), ('placebo', 'Z')]:
    print('%s-%s %+.3f [%+.3f, %+.3f]' % ((a, b) + d(a, b)))
