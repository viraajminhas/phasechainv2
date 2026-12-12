"""Learned segmentation step: a frame tagger on the frozen AST frame features that predicts, per frame, whether
the frame lies inside an annotated unit (cycle or event) and whether a unit starts there. Decoded into cycle
sets in the same (s, e, m) format as the detector, so every downstream tool (execute, delivered_prf,
boundary_iou, the heads) applies unchanged. Annotations are used ONLY as training targets.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import Data, FPS, IGN, frame_span

EPS_F = 1e-3          # frames; keeps float32 seconds -> frame_span floor on the decoded frame (0.1 ms shift)
LS = dict(d=128, layers=2, dropout=0.2, lr=1e-3, wd=0.01, epochs=40, batch=32, p_in=0.1,
          thr_inside=0.5, thr_start=0.5, min_dur=0.15, start_tol=1)


class FrameTagger(nn.Module):
    def __init__(self, d_in=768, hp=LS, n_find=0):
        super().__init__()
        self.inp = nn.Sequential(nn.LayerNorm(d_in), nn.Dropout(hp['p_in']), nn.Linear(d_in, hp['d']), nn.GELU())
        self.rnn = nn.GRU(hp['d'], hp['d'], num_layers=hp['layers'], batch_first=True, bidirectional=True,
                          dropout=hp['dropout'] if hp['layers'] > 1 else 0.0)
        self.out = nn.Sequential(nn.Dropout(hp['dropout']), nn.Linear(2 * hp['d'], 2 + n_find))  # inside, start[, finding]

    def forward(self, x):
        h, _ = self.rnn(self.inp(x.float()))
        return self.out(h)                                  # [B, T, 2 (+ n_find)] logits


@torch.no_grad()
def frame_targets(data: Data, idx_t, tol=LS['start_tol']):
    """inside [B,T] in {0,1}; start [B,T] in {0,1} (with +-tol frames tolerance) from the annotated cycles."""
    T = data.T
    sf, ef = frame_span(data.gt_s[idx_t], data.gt_e[idx_t], T)
    m = data.gt_m[idx_t]
    ar = torch.arange(T, device=data.dev)[None, None, :]
    cover = (ar >= sf[..., None]) & (ar < ef[..., None]) & m[..., None]
    inside = cover.any(1).float()
    st = torch.zeros(len(idx_t), T, device=data.dev)
    for k in range(-tol, tol + 1):
        st.scatter_add_(1, (sf + k).clamp(0, T - 1), m.float())
    return inside, st.clamp(max=1)


@torch.no_grad()
def frame_find_targets(data: Data, idx_t):
    """[B,T] finding label of the annotated unit covering each frame (IGN outside units or for invalid labels;
    where units overlap, the later one wins)."""
    T = data.T
    sf, ef = frame_span(data.gt_s[idx_t], data.gt_e[idx_t], T)
    ok = data.find_valid[idx_t]
    ar = torch.arange(T, device=data.dev)[None, None, :]
    cover = (ar >= sf[..., None]) & (ar < ef[..., None]) & ok[..., None]          # [B,G,T]
    G = cover.shape[1]
    last = torch.where(cover, torch.arange(G, device=data.dev)[None, :, None], torch.full_like(cover, -1, dtype=torch.long)).max(1).values
    lab = torch.gather(data.find[idx_t], 1, last.clamp(min=0))
    return torch.where(last >= 0, lab, torch.full_like(lab, IGN))


def train_tagger(data: Data, train_idx, seed: int, hp=LS, joint: bool = False):
    """joint=True adds a per-frame finding classifier (cross-entropy on frames inside annotated units)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    nf = data.cfg['n_find'] if joint else 0
    model = FrameTagger(hp=hp, n_find=nf).to(data.dev)
    opt = torch.optim.AdamW(model.parameters(), lr=hp['lr'], weight_decay=hp['wd'])
    spe = math.ceil(len(train_idx) / hp['batch'])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=hp['lr'], total_steps=max(spe * hp['epochs'], 2), pct_start=0.1)
    tr = torch.as_tensor(train_idx, device=data.dev)
    inside_all, start_all = frame_targets(data, tr)
    pw_in = ((1 - inside_all).sum() / inside_all.sum().clamp(min=1)).clamp(0.2, 20.0)
    pw_st = ((1 - start_all).sum() / start_all.sum().clamp(min=1)).clamp(1.0, 50.0)
    find_all = frame_find_targets(data, tr) if joint else None
    model.train()
    for _ in range(hp['epochs']):
        perm = rng.permutation(len(train_idx))
        for i in range(0, len(perm), hp['batch']):
            b = torch.as_tensor(perm[i:i + hp['batch']], device=data.dev)
            it = tr[b]
            logit = model(data.F[it])
            li = F.binary_cross_entropy_with_logits(logit[..., 0], inside_all[b], pos_weight=pw_in)
            ls = F.binary_cross_entropy_with_logits(logit[..., 1], start_all[b], pos_weight=pw_st)
            loss = li + ls
            if joint and (find_all[b] != IGN).any():
                loss = loss + F.cross_entropy(logit[..., 2:].reshape(-1, nf), find_all[b].reshape(-1), ignore_index=IGN)
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
    model.eval()
    return model


@torch.no_grad()
def predict_probs(model, data: Data, idx, batch=128):
    out = []
    for i in range(0, len(idx), batch):
        it = torch.as_tensor(idx[i:i + batch], device=data.dev)
        z = model(data.F[it])
        p = torch.sigmoid(z[..., :2])
        out.append(torch.cat([p, z[..., 2:].log_softmax(-1)], -1) if z.shape[-1] > 2 else p)
    return torch.cat(out)                                    # [n, T, 2] probs (+ [n, T, n_find] log-probs if joint)


@torch.no_grad()
def unit_logits(probs, s, e, m, n_find):
    """Finding scores for decoded units: mean frame log-prob of each class over the unit's frames. [B,P,n_find]"""
    T = probs.shape[1]
    sf, ef = frame_span(s.clamp(min=0), e.clamp(min=0), T)
    ar = torch.arange(T, device=probs.device)[None, None, :]
    w = ((ar >= sf[..., None]) & (ar < ef[..., None]) & m[..., None]).float()   # [B,P,T]
    lp = probs[..., 2:2 + n_find]                                                   # [B,T,K]
    return torch.einsum('bpt,btk->bpk', w, lp) / w.sum(-1, keepdim=True).clamp(min=1)


def decode(probs, data: Data, hp=LS):
    """probs [B,T,2] -> (s, e, m) tensors [B, max_seg] in seconds. Units = runs of inside-prob > thr, split at
    local maxima of start-prob > thr_start inside a run; units shorter than min_dur dropped."""
    P = min(data.cfg['max_seg'], data.cfg['max_gt'])      # the heads' executor keeps at most max_gt cycles
    B, T, _ = probs.shape
    pin = probs[..., 0].cpu().numpy(); pst = probs[..., 1].cpu().numpy()
    S = np.full((B, P), -1.0, np.float32); E = np.full((B, P), -1.0, np.float32); M = np.zeros((B, P), bool)
    for b in range(B):
        ins = pin[b] > hp['thr_inside']
        segs = []
        t = 0
        while t < T:
            if not ins[t]:
                t += 1; continue
            u = t
            while u < T and ins[u]:
                u += 1
            cuts = [t]
            for k in range(t + 1, u - 1):
                if pst[b, k] > hp['thr_start'] and pst[b, k] >= pst[b, k - 1] and pst[b, k] >= pst[b, k + 1] and k - cuts[-1] >= 2:
                    cuts.append(k)
            cuts.append(u)
            for a, z in zip(cuts[:-1], cuts[1:]):
                if (z - a) / FPS >= hp['min_dur']:
                    segs.append(((a + EPS_F) / FPS, (z + EPS_F) / FPS))   # EPS_F: frame_span's floor returns a, z
            t = u
        for j, (s_, e_) in enumerate(segs[:P]):
            S[b, j], E[b, j], M[b, j] = s_, e_, True
    dev = probs.device
    return torch.as_tensor(S, device=dev), torch.as_tensor(E, device=dev), torch.as_tensor(M, device=dev)
