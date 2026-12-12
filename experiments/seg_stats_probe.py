"""Geometry of annotated vs detector cycles per dataset (FIT + VAL only): how many cycles, how long, how much of
the window they cover, gaps between them, overlap, and the detector's agreement. Informs a learned segmenter.
usage: python seg_stats_probe.py"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pv3.data import Data, FIT, VAL, FPS   # noqa: E402

for ds in ('icbhi', 'sprsound', 'circor'):
    d = Data(ds, 'audioset')
    idx = np.concatenate([d.idx(FIT), d.idx(VAL)])
    it = torch.as_tensor(idx, device=d.dev)
    gs, ge, gm = d.gt_s[it].cpu().numpy(), d.gt_e[it].cpu().numpy(), d.gt_m[it].cpu().numpy()
    ss, se, sm = d.seg_s[it].cpu().numpy(), d.seg_e[it].cpu().numpy(), d.seg_m[it].cpu().numpy()
    W = d.cfg['window']
    n_gt = gm.sum(1); n_seg = sm.sum(1)
    dur = (ge - gs)[gm]
    cover, gaps, overl = [], [], []
    for i in range(len(idx)):
        s_, e_ = gs[i][gm[i]], ge[i][gm[i]]
        if len(s_) == 0:
            continue
        o = np.argsort(s_); s_, e_ = s_[o], e_[o]
        cover.append((e_ - s_).sum() / W)
        g = s_[1:] - e_[:-1]
        gaps += list(g)
    gaps = np.array(gaps)
    print('=== %s  recordings %d  window %.0fs  frames/s %.2f' % (ds, len(idx), W, FPS))
    print('  annotated cycles/rec median %.0f (IQR %.0f-%.0f) | detector cycles/rec median %.0f'
          % (np.median(n_gt), np.percentile(n_gt, 25), np.percentile(n_gt, 75), np.median(n_seg)))
    print('  annotated duration s: median %.2f (5%% %.2f, 95%% %.2f) | coverage of window median %.2f'
          % (np.median(dur), np.percentile(dur, 5), np.percentile(dur, 95), np.median(cover)))
    print('  gaps between consecutive annotated cycles: share <0 (overlap) %.2f, |gap|<0.1s %.2f, >1s %.2f'
          % ((gaps < -0.05).mean(), (np.abs(gaps) <= 0.1).mean(), (gaps > 1.0).mean()))
    print('  recordings with 0 annotated cycles %d; step-2 positive (sym IoU>=0.5) %.3f'
          % ((n_gt == 0).sum(), d.y2[it][d.y2_def[it]].float().mean().item()))
