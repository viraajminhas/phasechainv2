"""Co-trained cascade: a learned segmentation step (pv3.lseg) and heads trained on that step's own cross-fitted
outputs. For every FIT recording the learned cycles come from a tagger that never saw that recording's patient
(5 patient folds inside FIT); validation/test recordings are decoded by a tagger trained on all of FIT.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

from .data import Data, FIT
from .clf import Clf, patient_folds
from . import lseg as L
from . import repair as Rp
from .edt import gold_batch, assign_find_labels, loss_with_targets, REC


def crossfit_learned_cycles(data: Data, seed: int, n_folds: int = 5):
    """(s, e, m) tensors [N, max_seg] for every recording: FIT recordings cross-fitted, others from the full-FIT tagger.
    Returns the dict of cycles and the full-FIT tagger."""
    N, P = data.N, data.cfg['max_seg']
    S = torch.full((N, P), -1.0, device=data.dev); E = torch.full((N, P), -1.0, device=data.dev)
    M = torch.zeros((N, P), dtype=torch.bool, device=data.dev)
    fit = data.idx(FIT)
    folds = patient_folds(data.patient[fit], n_folds, seed)
    for k in range(n_folds):
        tag = L.train_tagger(data, fit[folds != k], seed * 10 + k)
        ho = fit[folds == k]
        s, e, m = L.decode(L.predict_probs(tag, data, ho), data)
        hi = torch.as_tensor(ho, device=data.dev)
        S[hi], E[hi], M[hi] = s, e, m
    full = L.train_tagger(data, fit, seed)
    rest = np.setdiff1d(np.arange(N), fit)
    s, e, m = L.decode(L.predict_probs(full, data, rest), data)
    ri = torch.as_tensor(rest, device=data.dev)
    S[ri], E[ri], M[ri] = s, e, m
    return {'s': S, 'e': E, 'm': M}, full


def train_cotrained_heads(data: Data, train_idx, seed: int, n_epochs: int, cyc: dict, p_gold: float = 0.5, rec=None):
    """clf.train with a mixture: annotated cycles with probability p_gold, otherwise the learned step's
    (cross-fitted) cycles of the same recordings, finding labels assigned by IoU >= 0.5 (unmatched ignored)."""
    rec = rec or REC
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Clf(data.cfg).to(data.dev)
    opt = torch.optim.AdamW(model.parameters(), lr=rec['lr'], weight_decay=rec['wd'])
    spe = math.ceil(len(train_idx) / rec['batch'])
    total, warm = spe * rec['epochs'], spe * rec['warmup']
    sched = torch.optim.lr_scheduler.SequentialLR(opt, [
        torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.01, end_factor=1.0, total_iters=warm),
        torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(total - warm, 1))], milestones=[warm])
    G = data.cfg['max_gt']
    for _ in range(n_epochs):
        model.train()
        perm = rng.permutation(train_idx)
        for i in range(0, len(perm), rec['batch']):
            idx_t = torch.as_tensor(perm[i:i + rec['batch']], device=data.dev)
            if rng.random() < p_gold:
                C, phase, mask, tgt = gold_batch(data, idx_t)
            else:
                s, e, m = cyc['s'][idx_t], cyc['e'][idx_t], cyc['m'][idx_t]
                C, phase, mask = Rp.pool_cycles(data, idx_t, s, e, m)
                s2, e2, m2 = Rp._sort_cycles(s, e, m)
                s2, e2, m2 = Rp._pad_to(s2, G, -1.0), Rp._pad_to(e2, G, -1.0), Rp._pad_to(m2, G, False)
                tgt = assign_find_labels(data, idx_t, s2, e2, m2)
            out = model(C, phase, mask)
            loss = loss_with_targets(data, idx_t, out, tgt)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
    model.eval()
    return model
