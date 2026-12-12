"""Leak control for the learned arms: train the step-2 ZW verifier with training LABELS permuted
across recordings (patient-grouped folds, training pool only). A leak-free pipeline must score at
chance on the held-out fold. Also checks the annotation-scramble invariance of the ZW scorer: the
score of a recording must not change when OTHER recordings' annotations are scrambled, and must
not depend on this recording's annotation at all at scoring time.

usage: python shuffle_control.py <dataset> <backbone> <seed>
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pv3.data import Data, FIT, VAL          # noqa: E402
from pv3.outputs import Outputs              # noqa: E402
from pv3.clf import patient_folds            # noqa: E402
from pv3 import verifier as V                # noqa: E402
from pv3.metrics import auroc                # noqa: E402

ds, backbone, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
data = Data(ds, backbone)
o = Outputs(data, seed)
pool = np.concatenate([data.idx(FIT), data.idx(VAL)])
folds = patient_folds(data.patient[pool], 5, 7000 + seed)
pt = torch.as_tensor(pool, device=data.dev)
y_true = o.y[pt, 1].cpu().numpy(); m = o.defd[pt, 1].cpu().numpy()

# ---- 1. label permutation: permute y2 (and the annotations that generate synthetic labels) across recordings
rng = np.random.default_rng(seed)
perm = rng.permutation(len(pool))
keep = dict(y2=data.y2.clone(), gt_s=data.gt_s.clone(), gt_e=data.gt_e.clone(), gt_m=data.gt_m.clone())
pp = torch.as_tensor(pool[perm], device=data.dev)
data.y2[pt] = keep['y2'][pp]
data.gt_s[pt] = keep['gt_s'][pp]; data.gt_e[pt] = keep['gt_e'][pp]; data.gt_m[pt] = keep['gt_m'][pp]
k = 0
tr, te = pool[folds != k], pool[folds == k]
s_perm = V.fit_score_seg(data, o, 'ZW', tr, te, seed * 100 + k)
g_perm = V.fit_score_seg(data, o, 'geom', tr, te, seed * 100 + k)
z_perm = V.fit_score_seg(data, o, 'Z', tr, te, seed * 100 + k)
# restore
for kk, v in keep.items():
    getattr(data, kk).copy_(v)
y_te = y_true[folds == k]; m_te = m[folds == k]
print('label-permutation control (fold %d, %d recordings): AUROC vs TRUE labels  ZW %.3f | geom %.3f | Z %.3f'
      % (k, len(te), auroc(y_te[m_te], s_perm[m_te]), auroc(y_te[m_te], g_perm[m_te]), auroc(y_te[m_te], z_perm[m_te])))

# ---- 2. the real ZW scores for the same fold, then re-score with every test annotation scrambled
s_real = V.fit_score_seg(data, o, 'ZW', tr, te, seed * 100 + k)
tt = torch.as_tensor(te, device=data.dev)
gs, ge, gm = data.gt_s[tt].clone(), data.gt_e[tt].clone(), data.gt_m[tt].clone()
data.gt_s[tt] = torch.rand_like(gs) * data.cfg['window']; data.gt_e[tt] = data.gt_s[tt] + 0.5
s_scr = V.fit_score_seg(data, o, 'ZW', tr, te, seed * 100 + k)
data.gt_s[tt], data.gt_e[tt], data.gt_m[tt] = gs, ge, gm
print('real ZW AUROC on fold %d = %.3f; max |score change| after scrambling TEST annotations = %.2e (0 expected)'
      % (k, auroc(y_te[m_te], s_real[m_te]), np.abs(s_real - s_scr).max()))
