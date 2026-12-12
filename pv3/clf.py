"""Classifier on cached encoder features, with cross-fitted (out-of-fold) outputs.

Architecture and recipe are the paper's (repo CycleAggregator + PhaseVerifyHeads; AdamW,
lr 1e-4, wd 0.05, 3 warm-up epochs then cosine over 30, batch 8, label smoothing 0.1,
loss weights quality 0.3 / finding 2.0 / diagnosis 0.5). Two protocol changes:

  * NO checkpoint selection on any held-out data. The stopping epoch E* is chosen once per
    dataset/backbone by 5-fold cross-validation INSIDE the fit split (min mean out-of-fold loss)
    and then fixed for every seed. The validation carve is never touched by the classifier,
    so its outputs on validation are as honest as its outputs on test.
  * Every fit recording gets OUT-OF-FOLD outputs (from a model that never saw that patient).
    A verifier trained on in-sample outputs would see too few, unrepresentative errors.
"""
from __future__ import annotations
import math
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import REPO, ROOT, IGN, FIT, VAL, TEST, Data

sys.path.insert(0, REPO)
from models.cycle_aggregator import CycleAggregator   # noqa: E402
from models.heads import PhaseVerifyHeads             # noqa: E402

R = dict(epochs=30, batch=8, lr=1e-4, wd=0.05, warmup=3, ls=0.1, w_q=0.3, w_f=2.0, w_d=0.5,
         dropout=0.15, layers=2, folds=5, mc_passes=20)


class Clf(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.agg = CycleAggregator(d_model=768, n_heads=8, n_phase_bins=cfg['n_phase'],
                                   max_cycles=cfg['max_gt'], ffn_mult=4, dropout=R['dropout'],
                                   num_layers=R['layers'])
        self.heads = PhaseVerifyHeads(768, cfg['n_find'], cfg['n_diag'], dropout=R['dropout'])

    def forward(self, C, phase, mask):
        rec, cyc = self.agg(C, phase, mask)
        o = self.heads(rec, cyc)
        return o['quality'], o['finding'], o['diagnosis'], rec, cyc


def _ce(logits, target, weight=None, ls=0.0):
    valid = target != IGN
    if not valid.any():
        return logits.sum() * 0.0
    return F.cross_entropy(logits[valid], target[valid], weight=weight, label_smoothing=ls)


def loss_fn(data: Data, idx, out, ls=R['ls']):
    q, f, d, _, _ = out
    w = None
    if data.cfg['find_w'] is not None:
        w = torch.tensor(data.cfg['find_w'], dtype=torch.float32, device=q.device)
    tgt = data.find[idx].clone()
    tgt[~data.find_valid[idx]] = IGN
    lq = _ce(q, data.qual[idx], ls=ls)
    lf = _ce(f.reshape(-1, f.shape[-1]), tgt.reshape(-1), weight=w, ls=ls)
    ld = _ce(d, data.diag[idx], ls=ls)
    return R['w_q'] * lq + R['w_f'] * lf + R['w_d'] * ld


def _fwd(model, data: Data, idx, seg: bool = False):
    """seg=False: annotated cycles (training and the oracle-segmentation condition).
    seg=True: the detector's cycles (the executed cascade)."""
    idx_t = torch.as_tensor(idx, device=data.dev)
    if seg:
        return model(data.Smean[idx_t].float(), data.seg_phase[idx_t], data.seg_mg[idx_t]), idx_t
    return model(data.Cmean[idx_t].float(), data.phase[idx_t], data.gt_m[idx_t]), idx_t


def train(data: Data, train_idx, seed: int, n_epochs: int, eval_idx=None):
    """Train for n_epochs of the fixed 30-epoch schedule. Returns (model, per-epoch eval losses)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Clf(data.cfg).to(data.dev)
    opt = torch.optim.AdamW(model.parameters(), lr=R['lr'], weight_decay=R['wd'])
    spe = math.ceil(len(train_idx) / R['batch'])
    total, warm = spe * R['epochs'], spe * R['warmup']
    sched = torch.optim.lr_scheduler.SequentialLR(opt, [
        torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.01, end_factor=1.0, total_iters=warm),
        torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(total - warm, 1))], milestones=[warm])
    curve = []
    for ep in range(n_epochs):
        model.train()
        perm = rng.permutation(train_idx)
        for i in range(0, len(perm), R['batch']):
            out, idx_t = _fwd(model, data, perm[i:i + R['batch']])
            loss = loss_fn(data, idx_t, out)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
        if eval_idx is not None:
            curve.append(eval_loss(model, data, eval_idx))
    return model, curve


@torch.no_grad()
def eval_loss(model, data: Data, idx) -> float:
    model.eval()
    tot, n = 0.0, 0
    for i in range(0, len(idx), 64):
        out, idx_t = _fwd(model, data, idx[i:i + 64])
        tot += float(loss_fn(data, idx_t, out)) * len(idx_t); n += len(idx_t)
    return tot / max(n, 1)


@torch.no_grad()
def predict(model, data: Data, idx, mc: bool = False, seg: bool = False):
    """Deterministic outputs (mc=False) or one stochastic MC-dropout pass (mc=True)."""
    model.train(mc)
    outs = [[] for _ in range(5)]
    for i in range(0, len(idx), 64):
        out, _ = _fwd(model, data, idx[i:i + 64], seg=seg)
        for k in range(5):
            outs[k].append(out[k].float())
    model.eval()
    return [torch.cat(o) for o in outs]


def patient_folds(patients: np.ndarray, k: int, seed: int) -> np.ndarray:
    uniq = np.array(sorted(set(patients.tolist())))
    rng = np.random.default_rng(1000 + seed)
    rng.shuffle(uniq)
    fold_of = {p: i % k for i, p in enumerate(uniq)}
    return np.array([fold_of[p] for p in patients])


def select_epoch(data: Data, seed: int = 42) -> dict:
    """Choose E* by 5-fold CV inside the fit split. Touches neither validation nor test."""
    fit = data.idx(FIT)
    folds = patient_folds(data.patient[fit], R['folds'], seed)
    curves = []
    for k in range(R['folds']):
        _, c = train(data, fit[folds != k], seed * 10 + k, R['epochs'], eval_idx=fit[folds == k])
        curves.append(c)
    mean = np.mean(np.array(curves), axis=0)
    return {'e_star': int(mean.argmin()) + 1, 'oof_loss_by_epoch': [float(x) for x in mean]}


@torch.no_grad()
def _mc_stats(model, data: Data, idx, det):
    """MC-dropout baseline statistics: agreement with the deterministic prediction and the
    entropy of the mean predictive distribution, per step (per cycle for findings)."""
    T = R['mc_passes']
    pq = pf = pd = 0.0
    aq = af = ad = 0.0
    dq, df, dd = det[0].argmax(-1), det[1].argmax(-1), det[2].argmax(-1)
    for _ in range(T):
        q, f, d, _, _ = predict(model, data, idx, mc=True)
        pq = pq + q.softmax(-1) / T; pf = pf + f.softmax(-1) / T; pd = pd + d.softmax(-1) / T
        aq = aq + (q.argmax(-1) == dq).float() / T
        af = af + (f.argmax(-1) == df).float() / T
        ad = ad + (d.argmax(-1) == dd).float() / T
    ent = lambda p: -(p * (p + 1e-12).log()).sum(-1)
    return dict(mc_q_agree=aq, mc_f_agree=af, mc_d_agree=ad, mc_q_ent=ent(pq), mc_f_ent=ent(pf), mc_d_ent=ent(pd))


def run_seed(data: Data, seed: int, e_star: int, out_dir: str) -> str:
    """Cross-fitted outputs for one seed: fit recordings from fold models, val/test from the
    final model (trained on all of fit for E* epochs)."""
    N, G = data.N, data.cfg['max_gt']
    nf, nd = data.cfg['n_find'], data.cfg['n_diag']
    dev = data.dev
    z = dict(q=torch.zeros(N, 2, device=dev), f=torch.zeros(N, G, nf, device=dev), d=torch.zeros(N, nd, device=dev),
             rec=torch.zeros(N, 768, device=dev), cyc=torch.zeros(N, G, 768, device=dev),
             q_seg=torch.zeros(N, 2, device=dev), f_seg=torch.zeros(N, G, nf, device=dev), d_seg=torch.zeros(N, nd, device=dev),
             mc_q_agree=torch.zeros(N, device=dev), mc_f_agree=torch.zeros(N, G, device=dev),
             mc_d_agree=torch.zeros(N, device=dev), mc_q_ent=torch.zeros(N, device=dev),
             mc_f_ent=torch.zeros(N, G, device=dev), mc_d_ent=torch.zeros(N, device=dev))
    fold_id = np.full(N, -1)

    def fill(model, idx):
        det = predict(model, data, idx)
        it = torch.as_tensor(idx, device=dev)
        for k, name in enumerate(('q', 'f', 'd', 'rec', 'cyc')):
            z[name][it] = det[k]
        for name, v in _mc_stats(model, data, idx, det).items():
            z[name][it] = v
        sub = predict(model, data, idx, seg=True)                     # executed cascade: detector cycles in
        for k, name in enumerate(('q_seg', 'f_seg', 'd_seg')):
            z[name][it] = sub[k]

    fit = data.idx(FIT)
    folds = patient_folds(data.patient[fit], R['folds'], seed)
    for k in range(R['folds']):
        m, _ = train(data, fit[folds != k], seed * 10 + k, e_star)
        fill(m, fit[folds == k]); fold_id[fit[folds == k]] = k
    final, _ = train(data, fit, seed, e_star)
    fill(final, np.concatenate([data.idx(VAL), data.idx(TEST)]))

    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f'{data.ds}_{data.backbone}_seed{seed}.npz')
    np.savez(path, fold_id=fold_id, e_star=e_star,
             **{k: (v.half() if k in ('rec', 'cyc') else v).cpu().numpy() for k, v in z.items()})
    torch.save(final.state_dict(), path.replace('.npz', '_final.pt'))
    return path
