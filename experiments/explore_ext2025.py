"""EXPLORATORY (after the single Part-7 read; labelled as such in the paper): why the findings gain did not carry to
BioCAS 2025. Seed 42 only (the tagger is deterministic, so this is the Part-7 seed-42 model). Per external set:
annotated event-class shares, boundary agreement of the learned units and of the detector, and per-class recall of
the tagger's labels on ANNOTATED units (labelling alone).  usage (desktop): python explore_ext2025.py"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import run_external as RX                                  # noqa: E402
import run_compose as RC                                   # noqa: E402
from pv3.data import FIT, TEST, boundary_iou               # noqa: E402
from pv3 import lseg as L                                  # noqa: E402

CLS = ['Normal', 'Rhonchi', 'Wheeze', 'Stridor', 'Coarse Cr.', 'Fine Cr.', 'Wheeze+Cr.']
torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
data, ext_set = RX.load_ext_data()
K = data.cfg['n_find']
fit = data.idx(FIT)
tag = L.train_tagger(data, fit, 42, joint=True)
find = data.find.cpu().numpy(); fv = data.find_valid.cpu().numpy()
tr = np.concatenate([find[i][fv[i]] for i in fit])
MAC = [('ExpFitFineShare', '%.0f' % (100 * (tr == 5).mean()))]
YR = {'2023': 'TwentyThree', '2024': 'TwentyFour', '2025': 'TwentyFive'}
print('FIT event shares:', ' '.join('%s %.2f' % (c, (tr == k).mean()) for k, c in enumerate(CLS)))
for yr in ('2023', '2024', '2025'):
    ev = data.idx(TEST); ev = ev[ext_set[ev] == yr]
    it = torch.as_tensor(ev, device=data.dev)
    probs = L.predict_probs(tag, data, ev)
    s, e, m = L.decode(probs, data)
    gs, ge, gm = data.gt_s[it], data.gt_e[it], data.gt_m[it]
    iou_l = boundary_iou(s, e, m, gs, ge, gm).mean().item()
    iou_d = boundary_iou(data.seg_s[it], data.seg_e[it], data.seg_m[it], gs, ge, gm).mean().item()
    _, ul = RC.unit_presence(probs, gs, ge, gm, K)
    pred = ul.argmax(-1).cpu().numpy(); lab = find[ev]; ok = fv[ev]
    y = lab[ok]; p = pred[ok]
    dur = (ge - gs)[gm].cpu().numpy()
    print('BioCAS %s: units/rec learned %.1f detector %.1f annotated %.1f | boundary agreement learned %.3f detector %.3f | '
          'annotated event duration median %.2f s' % (yr, m.sum(1).float().mean().item(), data.seg_m[it].sum(1).float().mean().item(),
                                                     gm.sum(1).float().mean().item(), iou_l, iou_d, np.median(dur)))
    print('   event shares:', ' '.join('%s %.2f' % (c, (y == k).mean()) for k, c in enumerate(CLS)))
    print('   tagger label recall on annotated units:', ' '.join('%s %.2f' % (c, (p[y == k] == k).mean()) if (y == k).any() else '%s -' % c
                                                                 for k, c in enumerate(CLS)), '| overall %.3f' % (p == y).mean())
    w = YR[yr]
    MAC += [('Exp%sFineShare' % w, '%.0f' % (100 * (y == 5).mean())), ('Exp%sWcShare' % w, '%.0f' % (100 * (y == 6).mean())),
            ('Exp%sFineRecall' % w, '%.2f' % (p[y == 5] == 5).mean()), ('Exp%sLabelAcc' % w, '%.2f' % (p == y).mean()),
            ('Exp%sIouLearned' % w, '%.3f' % iou_l), ('Exp%sIouDetector' % w, '%.3f' % iou_d)]
open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'paper_out', 'numbers_explore.tex'), 'w').write(
    ''.join(chr(92) + 'newcommand{' + chr(92) + '%s}{%s}' % m + chr(10) for m in MAC))
print('EXPLORE_DONE')
