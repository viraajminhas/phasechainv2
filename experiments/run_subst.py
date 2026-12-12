"""Executed oracle substitution on the TRAINING POOL (fit out-of-fold + validation; test never read).

The classifier is run twice on every recording: once on the DETECTOR's cycles (the executed
cascade) and once on the ANNOTATED cycles (oracle segmentation). The difference is the
downstream cost of segmentation errors, recording by recording. We then ask:
  * which segmentation errors (IoU < 0.5) actually change the diagnosis (consequential)?
  * do the step-2 detectors flag the consequential ones?
  * if flagged recordings were re-segmented perfectly (gold substituted), how much diagnosis
    accuracy would be recovered at a given review budget, for each flagging rule?

usage: python run_subst.py <dataset> <backbone> <seed>
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pv3.data import Data, ROOT, FIT, VAL, IGN
from pv3.outputs import Outputs
from pv3.metrics import auroc, patient_groups, cluster_boot, ci

ds, backbone, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
data = Data(ds, backbone); o = Outputs(data, seed)
z = np.load(os.path.join(ROOT, 'out', f'{ds}_{backbone}_seed{seed}.npz'))
pool = np.concatenate([data.idx(FIT), data.idx(VAL)])
pt = torch.as_tensor(pool, device=data.dev)
diag = data.diag[pt].cpu().numpy()
d_gold = z['d'][pool].argmax(-1); d_seg = z['d_seg'][pool].argmax(-1)
q_gold = z['q'][pool].argmax(-1); q_seg = z['q_seg'][pool].argmax(-1)
y2 = data.y2[pt].cpu().numpy(); y2d = data.y2_def[pt].cpu().numpy()
nseg = data.seg_m[pt].sum(1).cpu().numpy()
use = (diag != IGN) & y2d
print('%s/%s seed %d | pool %d | diagnosis defined & step-2 defined: %d | detector found 0 cycles: %d'
      % (ds, backbone, seed, len(pool), use.sum(), int((nseg == 0).sum())))
ok_g, ok_s = (d_gold == diag)[use], (d_seg == diag)[use]
changed = (d_gold != d_seg)[use]; err2 = ~y2[use]
print('diagnosis accuracy  oracle segmentation %.3f | executed cascade %.3f | cost %.3f (%d recordings)'
      % (ok_g.mean(), ok_s.mean(), ok_g.mean() - ok_s.mean(), use.sum()))
print('quality accuracy    oracle %.3f | cascade %.3f' % ((q_gold == data.qual[pt].cpu().numpy()).mean(), (q_seg == data.qual[pt].cpu().numpy()).mean()))
print('\n2x2 census (recordings): segmentation error (IoU<0.5) x diagnosis changed by substitution')
for e in (True, False):
    for c in (True, False):
        m = (err2 == e) & (changed == c)
        print('  seg_err=%-5s changed=%-5s  n=%4d   cascade acc %.3f  oracle acc %.3f'
              % (e, c, m.sum(), ok_s[m].mean() if m.any() else float('nan'), ok_g[m].mean() if m.any() else float('nan')))
print('P(changed | seg error) = %.3f   P(changed | seg ok) = %.3f' % (changed[err2].mean(), changed[~err2].mean()))
harm = (ok_g & ~ok_s)[...]; helped = (~ok_g & ok_s)
print('substitution fixes %d recordings, breaks %d (detector cycles happened to be better)' % (harm.sum(), helped.sum()))
print('P(seg error | diagnosis harmed) = %.3f  vs base rate %.3f' % (err2[harm].mean(), err2.mean()))

# ---- do step-2 detectors find the consequential errors?
lp = os.path.join(ROOT, 'dev', f'ladder_{ds}_{backbone}_seed{seed}.npz')
if os.path.exists(lp):
    L = np.load(lp)
    assert (L['pool'] == pool).all()
    names = [n for n in ('conf', 'rarity', 'blind', 'Z', 'ZW', 'placebo', 'period') if 'S_' + n in L]
    S = {n: L['S_' + n][:, 1][use] for n in names}
    print('\nAUROC of step-2 detectors for:        ' + ' '.join('%7s' % n for n in names))
    print('  IoU-defined segmentation error        ' + ' '.join('%7.3f' % auroc(~err2, S[n]) for n in names))
    print('  consequential (diagnosis changed)     ' + ' '.join('%7.3f' % auroc(~changed, S[n]) for n in names))
    print('  harmful (oracle right, cascade wrong) ' + ' '.join('%7.3f' % auroc(~harm, S[n]) for n in names))
    # review-budget curve: flag the lowest-scored fraction b, substitute gold there
    print('\nrecovered diagnosis accuracy if the flagged fraction were re-segmented perfectly (cascade %.3f, oracle %.3f):' % (ok_s.mean(), ok_g.mean()))
    print('  budget   ' + ' '.join('%7s' % n for n in names) + '   random')
    rng = np.random.default_rng(0)
    for b in (0.1, 0.2, 0.3, 0.5):
        k = int(round(b * use.sum()))
        row = []
        for n in names:
            flag = np.zeros(use.sum(), bool); flag[np.argsort(S[n], kind='stable')[:k]] = True
            row.append(np.where(flag, ok_g, ok_s).mean())
        rnd = np.mean([np.where(np.isin(np.arange(use.sum()), rng.choice(use.sum(), k, replace=False)), ok_g, ok_s).mean() for _ in range(200)])
        print('  %4.0f%%    ' % (100 * b) + ' '.join('%7.3f' % v for v in row) + '   %.3f' % rnd)

# ---- consequence for the per-cycle FINDING step: match each detector cycle to the annotated cycle it
# overlaps most (IoU >= 0.5), compare the finding predicted on the detector cycle with the annotation,
# and count annotated cycles that no detector cycle covers (findings that cannot be delivered).
G = data.cfg['max_gt']
gs, ge, gm = data.gt_s[pt], data.gt_e[pt], data.gt_m[pt]
ss, se, sm = data.seg_s[pt][:, :G], data.seg_e[pt][:, :G], data.seg_mg[pt]
if ss.shape[1] < G:
    pad = G - ss.shape[1]
    ss = torch.nn.functional.pad(ss, (0, pad), value=-1.0); se = torch.nn.functional.pad(se, (0, pad), value=-1.0)
inter = (torch.minimum(ge[:, None, :], se[:, :, None]) - torch.maximum(gs[:, None, :], ss[:, :, None])).clamp(min=0)
union = (ge[:, None, :] - gs[:, None, :]) + (se[:, :, None] - ss[:, :, None]) - inter
iou = torch.where(gm[:, None, :] & sm[:, :, None], inter / union.clamp(min=1e-6), torch.zeros_like(inter))   # [n, G_seg, G_gt]
best_iou, best_gt = iou.max(-1)
matched = (best_iou >= 0.5) & sm
f_seg = torch.as_tensor(z['f_seg'][pool], device=data.dev).argmax(-1)                     # finding on detector cycles
f_gold = torch.as_tensor(z['f'][pool], device=data.dev).argmax(-1)                        # finding on annotated cycles
lab_m = torch.gather(data.find[pt], 1, best_gt)                                           # annotation of the matched cycle
valid_m = matched & torch.gather(data.find_valid[pt], 1, best_gt)
acc_seg = ((f_seg == lab_m) & valid_m).sum().item() / max(valid_m.sum().item(), 1)
gt_covered = (iou.amax(1) >= 0.5) & data.find_valid[pt]
acc_gold_same = ((f_gold == data.find[pt]) & gt_covered).sum().item() / max(gt_covered.sum().item(), 1)
acc_gold_all = ((f_gold == data.find[pt]) & data.find_valid[pt]).sum().item() / max(data.find_valid[pt].sum().item(), 1)
n_gt = data.find_valid[pt].sum().item()
print('\nFINDING step under the executed cascade: detector cycles %d, matched to an annotated cycle (IoU>=0.5) %d (%.1f%%)'
      % (sm.sum().item(), valid_m.sum().item(), 100 * valid_m.sum().item() / max(sm.sum().item(), 1)))
print('  annotated cycles %d; covered by a matched detector cycle %d (%.1f%%); UNCOVERED (finding never delivered) %d (%.1f%%)'
      % (n_gt, gt_covered.sum().item(), 100 * gt_covered.sum().item() / n_gt, n_gt - gt_covered.sum().item(), 100 * (1 - gt_covered.sum().item() / n_gt)))
print('  finding accuracy: on matched detector cycles %.3f | oracle cycles, same annotated cycles %.3f | oracle, all cycles %.3f'
      % (acc_seg, acc_gold_same, acc_gold_all))
# per-recording: fraction of annotated findings delivered correctly under the cascade vs under oracle cycles
_ok = (f_seg == lab_m) & valid_m                    # order-free (see pv3/repair.delivered, corrected 2026-10-06)
deliv = (_ok[:, :, None] & (best_gt[:, :, None] == torch.arange(data.gt_m.shape[1], device=_ok.device)[None, None, :])).any(1)
rec_seg = (deliv & data.find_valid[pt]).sum(1).float() / data.find_valid[pt].sum(1).clamp(min=1)
rec_gold = ((f_gold == data.find[pt]) & data.find_valid[pt]).sum(1).float() / data.find_valid[pt].sum(1).clamp(min=1)
nvm = (data.find_valid[pt].sum(1) > 0).cpu().numpy()
drop = (rec_gold - rec_seg).cpu().numpy()
print('  per-recording share of annotated findings delivered correctly: oracle %.3f | cascade %.3f | loss %.3f'
      % (rec_gold.cpu().numpy()[nvm].mean(), rec_seg.cpu().numpy()[nvm].mean(), drop[nvm].mean()))
e2 = (~y2).cpu().numpy() if hasattr(y2, 'cpu') else ~y2
print('  loss when step-2 label says error %.3f (n=%d) vs correct %.3f (n=%d)'
      % (drop[nvm & e2 & y2d].mean(), (nvm & e2 & y2d).sum(), drop[nvm & ~e2 & y2d].mean(), (nvm & ~e2 & y2d).sum()))
if os.path.exists(lp):
    tgt = drop[nvm & y2d] > 0.25
    print('  AUROC of step-2 detectors for a >25%% loss of delivered findings (n=%d of %d): ' % (tgt.sum(), tgt.size)
          + ' '.join('%s %.3f' % (n, auroc(~tgt, L['S_' + n][:, 1][nvm & y2d])) for n in names))
