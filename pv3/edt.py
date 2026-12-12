"""Heads trained for their own repair (Part 4; docs/METHOD_PLAN_STAGE2.md).

The classifier's heads are trained on ANNOTATED cycles (standard on these benchmarks) and then fed
the detector's cycles, or the repair's cycles, at inference. The executed census showed that on
SPRSound this costs 0.15 of diagnosis accuracy (H8), and Part 2 showed that a verifier-guided repair
can make it worse. This module retrains the SAME classifier with the SAME recipe (pv3/clf.py) on
other views of the training recordings, with finding labels assigned to non-annotated cycles by the
IoU >= 0.5 rule of the delivered-findings metric (repair.delivered). Head variants:

  sq    the existing finals (nothing retrained; out/{ds}_{backbone}_seed{s}_final.pt)
  det   plain jackknife: annotated cycles with probability P_GOLD, otherwise the detector's cycles
  edt   annotated cycles with probability P_GOLD, otherwise one uniform draw from the 31 annotation-free
        candidates the repair searches (pv3/repair.candidates: detector, perturbations, merge, split,
        periodicity grids); implied view weights are given by view_weights()
  jit   annotated cycles with probability P_GOLD, otherwise the annotated cycles with Gaussian boundary
        jitter (no merge, no drop) whose scale is matched on the training split so that the jittered
        views have the same mean symmetric boundary agreement with the annotations as the candidate
        set: boundary noise of the candidates' magnitude without their count and coverage structure
  grid  segmentation-free reference: K equal cells per recording (K = the median annotated cycle
        count on FIT), never an annotated boundary at training (p_gold = 0), executed on the same
        grid; annotations enter only as labels

Stopping epochs follow clf.select_epoch's rule (5 patient folds inside FIT, minimum mean
out-of-fold loss over the 30-epoch schedule) evaluated on the variant's own mixture with a fixed
generator. Finals are trained on FIT only, exactly like the existing sq finals, in dev and in test
mode. p_gold = 0.5 and the uniform candidate draw are the desktop pilot's untuned values; the claim
is invariance of the head, not optimality of the mixture.
"""
from __future__ import annotations

import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import Data, IGN, FIT, IOU_TAU, boundary_iou
from .clf import Clf, R as REC, patient_folds
from . import repair as Rp
from . import verifier as V
from .method import stack_cands, N_PERTURB

VARIANTS = ('sq', 'det', 'edt', 'jit', 'grid')
TRAIN_VARIANTS = ('det', 'edt', 'jit', 'grid')
P_GOLD = 0.5
P_GOLD_OF = {'sq': 1.0, 'det': P_GOLD, 'edt': P_GOLD, 'jit': P_GOLD, 'grid': 0.0}
JIT_GRID = (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0)   # jitter sigma as a fraction of the mean cycle duration
N_CAND = 1 + N_PERTURB + 2 + 16


def final_path(root, ds, backbone, seed, variant):
    if variant == 'sq':
        return os.path.join(root, 'out', f'{ds}_{backbone}_seed{seed}_final.pt')
    return os.path.join(root, 'out', f'{ds}_{backbone}_seed{seed}_{variant}_final.pt')


def estar_path(root, ds, backbone, variant):
    return os.path.join(root, 'out', f'estar_{ds}_{backbone}_{variant}.json')


def view_weights(p_gold: float = P_GOLD):
    """Implied training-view shares of the edt mixture (gold, detector, perturbations, merge, split, grids)."""
    q = (1 - p_gold) / N_CAND
    return {'gold': p_gold, 'detector': q, 'perturb': N_PERTURB * q, 'merge': q, 'split': q, 'grid': 16 * q}


# ----------------------------------------------------------------------------- labels and views
@torch.no_grad()
def assign_find_labels(data: Data, idx_t, s, e, m):
    """Anchor-style finding labels for arbitrary cycles (s, e, m) [B, G] (sorted and padded as
    repair.execute returns them): the annotated cycle each cycle overlaps most at IoU >= IOU_TAU
    gives its label; unmatched or invalid cycles get IGN. Same matching as repair.delivered."""
    gs, ge, gm = data.gt_s[idx_t], data.gt_e[idx_t], data.gt_m[idx_t]
    inter = (torch.minimum(ge[:, None, :], e[:, :, None]) - torch.maximum(gs[:, None, :], s[:, :, None])).clamp(min=0)
    union = (ge[:, None, :] - gs[:, None, :]) + (e[:, :, None] - s[:, :, None]) - inter
    iou = torch.where(gm[:, None, :] & m[:, :, None], inter / union.clamp(min=1e-6), torch.zeros_like(inter))
    best_iou, best_gt = iou.max(-1)
    valid = (best_iou >= IOU_TAU) & m & torch.gather(data.find_valid[idx_t], 1, best_gt)
    lab = torch.gather(data.find[idx_t], 1, best_gt)
    return torch.where(valid, lab, torch.full_like(lab, IGN))


def grid_k(data: Data, fit_idx) -> int:
    """K for the segmentation-free grid head: the median annotated cycle count on FIT, capped at max_gt."""
    counts = data.gt_m[torch.as_tensor(np.asarray(fit_idx), device=data.dev)].sum(1).float()
    k = int(round(float(counts.median())))
    return max(1, min(k, data.cfg['max_gt']))


@torch.no_grad()
def grid_cells(data: Data, idx_t, K: int):
    """K equal cells tiling [0, W] for every recording, [B, K] tensors (no detector, no audio)."""
    B, W = len(idx_t), data.cfg['window']
    edges = torch.linspace(0.0, W, K + 1, device=data.dev)
    s = edges[:-1][None, :].expand(B, -1).contiguous()
    e = edges[1:][None, :].expand(B, -1).contiguous()
    m = torch.ones((B, K), dtype=torch.bool, device=data.dev)
    return s, e, m


@torch.no_grad()
def jitter_gold(data: Data, idx_t, sigma_frac: float, gen):
    """Annotated cycles with Gaussian boundary jitter of scale sigma_frac x the recording's mean
    annotated cycle duration; no merge, no drop. [B, G] tensors."""
    s, e, m = data.gt_s[idx_t].clone(), data.gt_e[idx_t].clone(), data.gt_m[idx_t].clone()
    W = data.cfg['window']
    mdur = ((e - s) * m.float()).sum(1) / m.sum(1).clamp(min=1)
    sig = (sigma_frac * mdur)[:, None]
    s = s + torch.randn(s.shape, device=s.device, generator=gen) * sig
    e = e + torch.randn(e.shape, device=e.device, generator=gen) * sig
    s = torch.where(m, s.clamp(0, W), torch.full_like(s, -1.0))
    e = torch.where(m, torch.maximum(e.clamp(0, W), s + 0.05), torch.full_like(e, -1.0))
    return s, e, m


def _hist(values, bins=10):
    h, _ = np.histogram(np.asarray(values, float), bins=bins, range=(0.0, 1.0))
    return (h / max(h.sum(), 1)).tolist()


@torch.no_grad()
def candidate_agreement(data: Data, idx, gen, batch: int = 64):
    """Per-recording-and-candidate symmetric boundary agreement of the 31 candidates with the
    annotations over `idx`; returns a flat numpy array."""
    out = []
    for i in range(0, len(idx), batch):
        it = torch.as_tensor(idx[i:i + batch], device=data.dev)
        for s, e, m, _ in Rp.candidates(data, it, gen, n_perturb=N_PERTURB):
            out.append(boundary_iou(s, e, m, data.gt_s[it], data.gt_e[it], data.gt_m[it]).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


@torch.no_grad()
def match_jitter_sigma(data: Data, idx, seed: int = 0, grid=JIT_GRID, batch: int = 64):
    """Choose the jitter scale whose jittered annotated cycles have the mean boundary agreement
    closest to the candidate set's, over the recordings of `idx` that have at least one detector
    cycle. Returns a dict with sigma, target, achieved, both agreement histograms and the share of
    jittered cycles that receive a valid finding label."""
    idx = np.asarray(idx)
    keep = data.seg_m[torch.as_tensor(idx, device=data.dev)].any(1).cpu().numpy()
    idx = idx[keep]
    gen = torch.Generator(device=data.dev); gen.manual_seed(seed)
    cand = candidate_agreement(data, idx, gen, batch)
    target = float(cand.mean()) if len(cand) else 0.0
    best = None
    for sg in grid:
        vals, lab_ok, lab_n = [], 0, 0
        for i in range(0, len(idx), batch):
            it = torch.as_tensor(idx[i:i + batch], device=data.dev)
            s, e, m = jitter_gold(data, it, sg, gen)
            vals.append(boundary_iou(s, e, m, data.gt_s[it], data.gt_e[it], data.gt_m[it]).cpu().numpy())
            lab = assign_find_labels(data, it, s, e, m)
            lab_ok += int(((lab != IGN) & m).sum()); lab_n += int(m.sum())
        vals = np.concatenate(vals) if vals else np.zeros(0)
        ach = float(vals.mean()) if len(vals) else 0.0
        if best is None or abs(ach - target) < abs(best['achieved'] - target):
            best = dict(sigma=float(sg), target=target, achieved=ach, hist_target=_hist(cand), hist_achieved=_hist(vals),
                        valid_label_share=lab_ok / max(lab_n, 1), n_recordings=int(len(idx)))
    return best


@torch.no_grad()
def view_batch(data: Data, idx_t, variant: str, gen, vp: dict | None):
    """Classifier inputs (C, phase, mask) and finding targets [B, G] for the non-gold view of `variant`.
    vp holds the variant's parameters: {'sigma': ...} for jit, {'K': ...} for grid."""
    vp = vp or {}
    if variant == 'det':
        s, e, m = data.seg_s[idx_t], data.seg_e[idx_t], data.seg_m[idx_t]
    elif variant == 'edt':
        cands = Rp.candidates(data, idx_t, gen, n_perturb=N_PERTURB)
        S, E, M, _ = stack_cands(cands)
        pick = torch.randint(0, S.shape[1], (S.shape[0],), device=S.device, generator=gen)
        ar = torch.arange(S.shape[0], device=S.device)
        s, e, m = S[ar, pick], E[ar, pick], M[ar, pick]
    elif variant == 'jit':
        s, e, m = jitter_gold(data, idx_t, float(vp['sigma']), gen)
    elif variant == 'grid':
        s, e, m = grid_cells(data, idx_t, int(vp['K']))
    else:
        raise ValueError(variant)
    C, phase, mask = Rp.pool_cycles(data, idx_t, s, e, m)
    G = data.cfg['max_gt']
    s2, e2, m2 = Rp._sort_cycles(s, e, m)
    s2, e2, m2 = Rp._pad_to(s2, G, -1.0), Rp._pad_to(e2, G, -1.0), Rp._pad_to(m2, G, False)
    return C, phase, mask, assign_find_labels(data, idx_t, s2, e2, m2)


def gold_batch(data: Data, idx_t):
    tgt = data.find[idx_t].clone()
    tgt[~data.find_valid[idx_t]] = IGN
    return data.Cmean[idx_t].float(), data.phase[idx_t], data.gt_m[idx_t], tgt


def _ce(logits, target, weight=None, ls=0.0):
    valid = target != IGN
    if not valid.any():
        return logits.sum() * 0.0
    return F.cross_entropy(logits[valid], target[valid], weight=weight, label_smoothing=ls)


def loss_with_targets(data: Data, idx_t, out, tgt_find, ls=REC['ls']):
    """clf.loss_fn with the finding targets supplied (IoU-assigned for non-annotated views)."""
    q, f, d, _, _ = out
    w = torch.tensor(data.cfg['find_w'], dtype=torch.float32, device=q.device) if data.cfg['find_w'] is not None else None
    lq = _ce(q, data.qual[idx_t], ls=ls)
    lf = _ce(f.reshape(-1, f.shape[-1]), tgt_find.reshape(-1), weight=w, ls=ls)
    ld = _ce(d, data.diag[idx_t], ls=ls)
    return REC['w_q'] * lq + REC['w_f'] * lf + REC['w_d'] * ld


# ----------------------------------------------------------------------------- training
def train_variant(data: Data, train_idx, seed: int, n_epochs: int, variant: str, vp: dict | None = None,
                  eval_idx=None, rec=None):
    """clf.train with the variant's mixture: each batch is the annotated cycles with probability
    P_GOLD_OF[variant], otherwise the variant's view ('sq' is gold only, 'grid' is view only).
    Returns (model, per-epoch mixture eval losses on eval_idx)."""
    rec = rec or REC
    p_gold = P_GOLD_OF[variant]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device=data.dev); gen.manual_seed(seed + 11)
    model = Clf(data.cfg).to(data.dev)
    opt = torch.optim.AdamW(model.parameters(), lr=rec['lr'], weight_decay=rec['wd'])
    spe = math.ceil(len(train_idx) / rec['batch'])
    total, warm = spe * rec['epochs'], spe * rec['warmup']
    sched = torch.optim.lr_scheduler.SequentialLR(opt, [
        torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.01, end_factor=1.0, total_iters=warm),
        torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(total - warm, 1))], milestones=[warm])
    curve = []
    for ep in range(n_epochs):
        model.train()
        perm = rng.permutation(train_idx)
        for i in range(0, len(perm), rec['batch']):
            idx_t = torch.as_tensor(perm[i:i + rec['batch']], device=data.dev)
            use_gold = p_gold >= 1.0 or (p_gold > 0.0 and rng.random() < p_gold)
            if use_gold:
                C, phase, mask, tgt = gold_batch(data, idx_t)
            else:
                C, phase, mask, tgt = view_batch(data, idx_t, variant, gen, vp)
            out = model(C, phase, mask)
            loss = loss_with_targets(data, idx_t, out, tgt)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
        if eval_idx is not None:
            curve.append(eval_loss_mixture(model, data, eval_idx, variant, vp, seed))
    return model, curve


@torch.no_grad()
def eval_loss_mixture(model, data: Data, idx, variant: str, vp, seed: int) -> float:
    """Deterministic mixture loss: p_gold x gold loss + (1 - p_gold) x view loss, with the view drawn
    from a generator seeded by `seed` (the same views at every epoch)."""
    model.eval()
    p_gold = P_GOLD_OF[variant]
    gen = torch.Generator(device=data.dev); gen.manual_seed(seed + 99)
    tot, n = 0.0, 0
    for i in range(0, len(idx), 64):
        idx_t = torch.as_tensor(idx[i:i + 64], device=data.dev)
        l = 0.0
        if p_gold > 0:
            C, phase, mask, tgt = gold_batch(data, idx_t)
            l += p_gold * float(loss_with_targets(data, idx_t, model(C, phase, mask), tgt))
        if p_gold < 1:
            C, phase, mask, tgt = view_batch(data, idx_t, variant, gen, vp)
            l += (1 - p_gold) * float(loss_with_targets(data, idx_t, model(C, phase, mask), tgt))
        tot += l * len(idx_t); n += len(idx_t)
    return tot / max(n, 1)


def select_epoch_variant(data: Data, variant: str, vp, seed: int = 42, rec=None) -> dict:
    """E* by 5-fold patient CV inside FIT on the variant's mixture objective (clf.select_epoch's rule)."""
    rec = rec or REC
    fit = data.idx(FIT)
    folds = patient_folds(data.patient[fit], rec['folds'], seed)
    curves = []
    for k in range(rec['folds']):
        _, c = train_variant(data, fit[folds != k], seed * 10 + k, rec['epochs'], variant, vp,
                             eval_idx=fit[folds == k], rec=rec)
        curves.append(c)
    mean = np.mean(np.array(curves), axis=0)
    return {'e_star': int(mean.argmin()) + 1, 'oof_loss_by_epoch': [float(x) for x in mean], 'variant': variant,
            'p_gold': P_GOLD_OF[variant], **(vp or {})}


def load_variant(data: Data, root: str, seed: int, variant: str):
    clf = Clf(data.cfg).to(data.dev)
    clf.load_state_dict(torch.load(final_path(root, data.ds, data.backbone, seed, variant), map_location=data.dev))
    clf.eval()
    return clf


# ----------------------------------------------------------------------------- side analyses
@torch.no_grad()
def geometry_floor(data: Data, train_idx, eval_idx):
    """Geometry-only diagnosis floor: logistic regression on the five cycle-set statistics
    (count, mean and spread of durations, their ratio, coverage) of the ANNOTATED cycles, fit on
    train_idx, evaluated on eval_idx on annotated and on detector cycles. If it is far above the
    constant floor on annotated cycles and collapses on detector cycles, part of the status-quo gap
    was a count/coverage shortcut learned from annotated geometry."""
    from sklearn.linear_model import LogisticRegression
    dev = data.dev
    tr = torch.as_tensor(np.asarray(train_idx), device=dev); te = torch.as_tensor(np.asarray(eval_idx), device=dev)

    def stats(idx_t, which):
        if which == 'gold':
            return V.seg_stats(data.gt_s[idx_t], data.gt_e[idx_t], data.gt_m[idx_t]).cpu().numpy()
        return V.seg_stats(data.seg_s[idx_t], data.seg_e[idx_t], data.seg_m[idx_t]).cpu().numpy()
    ytr = data.diag[tr].cpu().numpy(); keep = ytr != IGN
    yte = data.diag[te].cpu().numpy(); has = yte != IGN
    if keep.sum() == 0 or has.sum() == 0 or len(np.unique(ytr[keep])) < 2:
        return dict(acc_gold=float('nan'), acc_det=float('nan'))
    lr = LogisticRegression(max_iter=2000).fit(stats(tr, 'gold')[keep], ytr[keep])
    acc_gold = float((lr.predict(stats(te, 'gold')[has]) == yte[has]).mean())
    acc_det = float((lr.predict(stats(te, 'det')[has]) == yte[has]).mean())
    return dict(acc_gold=acc_gold, acc_det=acc_det)


@torch.no_grad()
def heldout_family_accuracy(clf, data: Data, idx, batch: int = 64, factors=(0.67, 1.5), n_phase: int = 4):
    """Executed diagnosis accuracy of a head on cycle sets OUTSIDE the training generator: regular
    grids at `factors` x the detector's median cycle duration (fallback: the first autocorrelation
    period) at n_phase phases; mean over the resulting sets. Evaluation-only; never enters training."""
    P, W = data.cfg['max_seg'], data.cfg['window']
    ok, n = 0.0, 0
    for i in range(0, len(idx), batch):
        it = torch.as_tensor(np.asarray(idx)[i:i + batch], device=data.dev)
        diag = data.diag[it]; has = diag != IGN
        dur = data.seg_e[it] - data.seg_s[it]
        med = torch.where(data.seg_m[it], dur, torch.full_like(dur, float('nan'))).nanmedian(1).values
        per0 = Rp.feature_period(data, it)[:, 0]
        med = torch.where(torch.isfinite(med) & (med > 0.1), med, per0)
        n_max = torch.full_like(med, float(P))
        accs = []
        for f in factors:
            for j in range(n_phase):
                s, e, m = Rp.grid(med * f, torch.full_like(med, j / n_phase), W, P, n_max)
                _, _, d, _, _, _ = Rp.execute(clf, data, it, s, e, m)
                accs.append(((d.argmax(-1) == diag) & has).float().sum())
        ok += float(torch.stack(accs).mean()); n += int(has.sum())
    return ok / max(n, 1)
