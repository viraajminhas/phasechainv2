"""DEV probe of the HF_Lung TRAIN data in the pv3 format (no test data exists on disk): split sizes, clusters, unit and
record label distributions, detector-vs-gold agreement and inhalation miss rate, units dropped by caps.
usage (desktop): python probe_hf_data.py"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import hf_common as H                                     # noqa: E402
from pv3.data import FIT, VAL, TEST, IGN, boundary_iou    # noqa: E402

d = H.load('hflung')
fit, val = d.idx(FIT), d.idx(VAL)
print('recordings: FIT %d VAL %d TEST %d | clusters FIT %d VAL %d' % (len(fit), len(val), len(d.idx(TEST)),
      len(np.unique(d.patient[fit])), len(np.unique(d.patient[val]))))
print('dropped units: outside window %d, by cap %d' % (d.dropped_out_of_window, d.dropped_by_cap))
find = d.find.cpu().numpy(); fv = d.find_valid.cpu().numpy(); diag = d.diag.cpu().numpy()
for nm, ix in (('FIT', fit), ('VAL', val)):
    u = np.concatenate([find[i][fv[i]] for i in ix])
    print('%s unit findings %s | record labels %s | majority share %.3f' % (
        nm, np.bincount(u, minlength=4).tolist(), np.bincount(diag[ix], minlength=4).tolist(),
        np.bincount(diag[ix]).max() / len(ix)))
it = torch.as_tensor(np.concatenate([fit, val]), device=d.dev)
iou = boundary_iou(d.seg_s[it], d.seg_e[it], d.seg_m[it], d.gt_s[it], d.gt_e[it], d.gt_m[it]).cpu().numpy()
ngt = d.gt_m[it].sum(1).cpu().numpy(); nseg = d.seg_m[it].sum(1).cpu().numpy()
gs, ge, gm = d.gt_s[it], d.gt_e[it], d.gt_m[it]
ss, se, sm = d.seg_s[it], d.seg_e[it], d.seg_m[it]
inter = (torch.minimum(ge[:, :, None], se[:, None, :]) - torch.maximum(gs[:, :, None], ss[:, None, :])).clamp(min=0)
union = (ge - gs)[:, :, None] + (se - ss)[:, None, :] - inter
best = torch.where(gm[:, :, None] & sm[:, None, :], inter / union.clamp(min=1e-6), torch.zeros_like(inter)).max(-1).values
missed = ((best < 0.5) & gm).sum().item() / gm.sum().item()
print('units per recording: gold median %d, detector median %d | detector sym-IoU mean %.3f | gold units reached by no detector cycle (IoU<0.5): %.3f'
      % (np.median(ngt), np.median(nseg), iou.mean(), missed))
print('gold unit duration median %.2f s' % float(np.median((ge - gs)[gm].cpu().numpy())))
