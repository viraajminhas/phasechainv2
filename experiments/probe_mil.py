"""Development probe (SPRSound FIT -> VALIDATION only): does the annotation hierarchy collapse? Arms (decoupled
PhaseChain, label model cross-fitted on FIT, read on VAL):
  full      : segmenter on all FIT patients' boundaries; labeller on all patients' event-level findings (reference)
  mil_seg16 : one tagger whose boundary losses see only 1/16 of the patients and whose finding head is trained by
              multiple-instance learning from RECORDING-LEVEL finding presence (no boundaries, no per-event labels)
  mil_segall: the same with boundary losses on all patients (separates the boundary effect from the per-event effect)
  full_frames: the full labeller read with max-over-frames presence (control for the presence readout)
Each arm reports record accuracy / macro recall / abnormal recall on VAL with presence read over decoded units and over
all frames, the labeller's unit-label accuracy on annotated units, and the segmenter's event F1.
  python probe_mil.py <seed> [...]
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import math
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, r'C:\Projects\PhaseChainV3')
import run_alloc as RA                                  # noqa: E402
import run_compose as RC                                # noqa: E402
from pv3.data import Data, FIT, VAL, IGN                # noqa: E402
from pv3 import lseg as L                               # noqa: E402


def presence_targets(data, idx_t, K):
    find = data.find[idx_t]; fv = data.find_valid[idx_t]
    P = torch.zeros(len(idx_t), K, device=data.dev)
    P.scatter_(1, torch.where(fv, find, torch.zeros_like(find)).clamp(min=0), fv.float())
    return P.clamp(max=1)


def train_mil(data, train_idx, seg_idx, seed, K, hp=L.LS):
    """FrameTagger with boundary losses on seg_idx only and a MIL finding loss (max over frames) on recording-level presence."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    model = L.FrameTagger(hp=hp, n_find=K).to(data.dev)
    opt = torch.optim.AdamW(model.parameters(), lr=hp['lr'], weight_decay=hp['wd'])
    spe = math.ceil(len(train_idx) / hp['batch'])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=hp['lr'], total_steps=max(spe * hp['epochs'], 2), pct_start=0.1)
    tr = torch.as_tensor(train_idx, device=data.dev)
    seg_mask = torch.as_tensor(np.isin(train_idx, seg_idx), device=data.dev)
    inside_all, start_all = L.frame_targets(data, tr)
    sel = seg_mask
    pw_in = ((1 - inside_all[sel]).sum() / inside_all[sel].sum().clamp(min=1)).clamp(0.2, 20.0)
    pw_st = ((1 - start_all[sel]).sum() / start_all[sel].sum().clamp(min=1)).clamp(1.0, 50.0)
    pres_all = presence_targets(data, tr, K)
    model.train()
    for _ in range(hp['epochs']):
        perm = rng.permutation(len(train_idx))
        for i in range(0, len(perm), hp['batch']):
            b = torch.as_tensor(perm[i:i + hp['batch']], device=data.dev)
            logit = model(data.F[tr[b]])
            sm = seg_mask[b]
            loss = 0.0
            if sm.any():
                loss = loss + F.binary_cross_entropy_with_logits(logit[sm][..., 0], inside_all[b][sm], pos_weight=pw_in)
                loss = loss + F.binary_cross_entropy_with_logits(logit[sm][..., 1], start_all[b][sm], pos_weight=pw_st)
            pf = torch.softmax(logit[..., 2:], -1).max(1).values                 # [B, K] max over frames
            loss = loss + F.binary_cross_entropy(pf.clamp(1e-6, 1 - 1e-6), pres_all[b])
            opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
    model.eval()
    return model


def frame_presence(probs, K):
    return probs[..., 2:2 + K].exp().max(1).values.cpu().numpy()


def metrics(pred, y):
    ok = y != IGN; p, t = pred[ok], y[ok]
    return (p == t).mean(), np.mean([(p[t == c] == c).mean() for c in np.unique(t)]), (p[t != 0] == t[t != 0]).mean()


def arm_eval(data, fit, ev, folds, train_fn, K, tag):
    """cross-fitted probs on FIT, final model, composers (unit presence and frame presence), VAL metrics."""
    y = data.diag.cpu().numpy(); fit_d = y[fit] != IGN
    cf = torch.zeros(len(fit), data.T, 2 + K)
    for k in range(RA.N_FOLDS):
        tr = np.flatnonzero(folds != k); ho = np.flatnonzero(folds == k)
        m = train_fn(fit[tr], k); cf[torch.as_tensor(ho)] = L.predict_probs(m, data, fit[ho]).cpu(); del m
    final = train_fn(fit, 9)
    pe = L.predict_probs(final, data, ev)
    it = torch.as_tensor(ev, device=data.dev); gs, ge, gm = data.gt_s[it], data.gt_e[it], data.gt_m[it]
    sf, ef, mf = L.decode(cf.to(data.dev), data); se, ee, me = L.decode(pe, data)
    out = {}
    for name, Xf, Xe in (('units', RC.unit_presence(cf.to(data.dev), sf, ef, mf, K)[0], RC.unit_presence(pe, se, ee, me, K)[0]),
                         ('frames', frame_presence(cf, K), frame_presence(pe, K))):
        lr = LogisticRegression(C=RC.LR_C, max_iter=5000).fit(Xf[fit_d], y[fit][fit_d])
        out[name] = metrics(lr.predict(Xe), y[ev])
    h, npred, nann, _ = RA.match_units(se, ee, me, gs, ge, gm)
    f1 = 2 * h.sum() / max(1, npred.sum() + nann.sum())
    fv = data.find_valid[it]
    pred = L.unit_logits(pe, gs, ge, gm, K).argmax(-1)
    ula = ((pred == data.find[it]) & fv).sum().item() / max(1, fv.sum().item())
    print('  %-11s units %.3f/%.3f/%.3f  frames %.3f/%.3f/%.3f | unit-label acc %.3f | event F1 %.3f' % (
        tag, *out['units'], *out['frames'], ula, f1), flush=True)


def main():
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    data = Data('sprsound', 'audioset'); K = data.cfg['n_find']
    fit, ev = data.idx(FIT), data.idx(VAL)
    for seed in [int(x) for x in sys.argv[1:]]:
        t0 = time.time()
        folds = RA.patient_folds(data.patient[fit], RA.N_FOLDS, seed)
        sub = RA.nested_subsets(data.patient[fit], RA.SUB_SEED_S + seed)
        seg16 = fit[sub[0.0625]]
        print('seed %d (acc / macro recall / abnormal recall on VAL; boundary-annotated patients for mil_seg16: %d recordings)' % (seed, len(seg16)))
        # full: separate S (all boundaries) and L (all event-level findings) as in Part 10, combined per fold
        def full_fn(tr, k):
            S = L.train_tagger(data, tr, seed * 100 + 10 + k, joint=False)
            Lm = L.train_tagger(data, tr, seed * 100 + 50 + k, joint=True)
            class Both(nn.Module):
                def __init__(s_, a, b): super().__init__(); s_.a, s_.b = a, b
                def forward(s_, x): return torch.cat([s_.a(x)[..., :2], s_.b(x)[..., 2:]], -1)
            return Both(S, Lm).eval()
        arm_eval(data, fit, ev, folds, full_fn, K, 'full')
        arm_eval(data, fit, ev, folds, lambda tr, k: train_mil(data, tr, seg16, seed * 100 + 70 + k, K), K, 'mil_seg16')
        arm_eval(data, fit, ev, folds, lambda tr, k: train_mil(data, tr, fit, seed * 100 + 80 + k, K), K, 'mil_segall')
        print('seed %d done [%.0fs]' % (seed, time.time() - t0), flush=True)
    print('PROBE_DONE', flush=True)


if __name__ == '__main__':
    main()
