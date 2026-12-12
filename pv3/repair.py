"""Verifier-guided re-segmentation ("verify, then repair").

The evidence ladder showed that the segmentation step is the one place where a verifier holds
evidence the step never used (the spectrogram under the proposed boundaries). This module turns
that verifier into a repair: generate candidate segmentations for a recording WITHOUT any
annotation (the detector's cycles, their perturbations, merged / split variants, and
periodicity-derived grids), score every candidate with the audio-aware step-2 verifier, and keep
the best. Success is measured on EXECUTED outcomes: the classifier is re-run on the chosen cycles
and the delivered findings / diagnosis are compared with the detector's cycles and with the
annotated (oracle) cycles. The same search scored by the geometry-only verifier is the control
that must fail (it has no audio), and a random choice among candidates is the floor.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .data import Data, FPS, frame_span
from .verifier import SegNet, seg_stats, boundary_channels

TOP_PER_REC_DEFAULT = 24


# ----------------------------------------------------------------------------- candidates
def _pad_to(x, P, value):
    if x.shape[1] >= P:
        return x[:, :P]
    return F.pad(x, (0, P - x.shape[1]), value=value)


def _sort_cycles(s, e, m):
    """Sort valid cycles by start time, invalid ones to the end."""
    key = torch.where(m, s, torch.full_like(s, 1e9))
    order = key.argsort(1)
    return s.gather(1, order), e.gather(1, order), m.gather(1, order)


def perturb_detector(s, e, m, gen, W):
    """One random perturbation of a segmentation (shift / jitter / merge / drop), no annotations."""
    B, P = s.shape
    dev = s.device
    rnd = lambda *shape: torch.rand(*shape, device=dev, generator=gen)
    mdur = ((e - s) * m.float()).sum(1) / m.sum(1).clamp(min=1)
    shift = (rnd(B) - 0.5) * mdur * (rnd(B) < 0.5).float()
    sig = rnd(B) * 0.3 * mdur * (rnd(B) < 0.7).float()
    s = s + shift[:, None] + torch.randn(B, P, device=dev, generator=gen) * sig[:, None]
    e = e + shift[:, None] + torch.randn(B, P, device=dev, generator=gen) * sig[:, None]
    merge = (rnd(B) < 0.25)[:, None]
    even = (torch.arange(P, device=dev) % 2 == 0)[None, :]
    nxt_e = torch.roll(e, -1, 1); nxt_m = torch.roll(m, -1, 1); nxt_m[:, -1] = False
    e = torch.where(merge & even & nxt_m, nxt_e, e)
    m = m & ~(merge & ~even & torch.roll(m, 1, 1))
    m = m & ~((rnd(B) < 0.25)[:, None] & (rnd(B, P) < 0.3))
    s = s.clamp(0, W); e = torch.maximum(e.clamp(0, W), s + 0.05)
    return s, e, m


def grid(period, phase, W, P, n_max):
    """Regular cycles of the given period starting at phase*period: [B, P] tensors."""
    B = period.shape[0]
    dev = period.device
    k = torch.arange(P, device=dev).float()[None, :]
    s = phase[:, None] * period[:, None] + k * period[:, None]
    e = s + period[:, None]
    m = (e <= W + 1e-6) & (k < n_max[:, None])
    s = torch.where(m, s, torch.full_like(s, -1.0)); e = torch.where(m, e, torch.full_like(e, -1.0))
    return s, e, m


@torch.no_grad()
def feature_period(data: Data, idx_t, n_peaks=3):
    """Label-free period estimates from the frame-feature autocorrelation: the top lags (seconds)."""
    heart = data.ds == 'circor'
    lag_lo, lag_hi = (int(0.3 * FPS), int(2.0 * FPS)) if heart else (int(1.0 * FPS), int(8.0 * FPS))
    f = data.F[idx_t].float()
    f = f - f.mean(1, keepdim=True)
    fn = F.normalize(f, dim=-1)
    ac = torch.stack([(fn[:, :-L] * fn[:, L:]).sum(-1).mean(1) for L in range(lag_lo, lag_hi + 1)], 1)
    top = ac.topk(min(n_peaks, ac.shape[1]), dim=1).indices + lag_lo
    return top.float() / FPS                                                  # [B, n_peaks]


@torch.no_grad()
def candidates(data: Data, idx_t, gen, n_perturb=12, n_phase=4):
    """All candidate segmentations for a batch: list of (s, e, m, kind). kind 0 = detector."""
    P, W = data.cfg['max_seg'], data.cfg['window']
    s0, e0, m0 = data.seg_s[idx_t], data.seg_e[idx_t], data.seg_m[idx_t]
    out = [(s0, e0, m0, 0)]
    for _ in range(n_perturb):
        out.append(perturb_detector(s0, e0, m0, gen, W) + (1,))
    # merged pairs and split halves of the detector's cycles
    s, e, m = _sort_cycles(s0, e0, m0)
    nxt_e, nxt_m = torch.roll(e, -1, 1), torch.roll(m, -1, 1); nxt_m[:, -1] = False
    even = (torch.arange(P, device=s.device) % 2 == 0)[None, :]
    me = torch.where(even & nxt_m, nxt_e, e); mm = m & ~(~even & torch.roll(m, 1, 1))
    out.append((s, me, mm, 2))
    half = (s + e) / 2
    ss = torch.cat([s, half], 1); ee = torch.cat([half, e], 1); mmm = torch.cat([m, m], 1)
    ss, ee, mmm = _sort_cycles(ss, ee, mmm)
    out.append((_pad_to(ss, P, -1.0), _pad_to(ee, P, -1.0), _pad_to(mmm, P, False), 3))
    # periodicity grids from the feature autocorrelation and from the detector's own median duration
    periods = [feature_period(data, idx_t)[:, k] for k in range(3)]
    dur = (e0 - s0)
    med = torch.where(m0, dur, torch.full_like(dur, float('nan'))).nanmedian(1).values
    med = torch.where(torch.isfinite(med) & (med > 0.1), med, periods[0])
    periods.append(med)
    n_max = torch.full_like(med, float(P))
    for per in periods:
        for j in range(n_phase):
            ph = torch.full_like(per, j / n_phase)
            out.append(grid(per, ph, W, P, n_max) + (4,))
    return out


# ----------------------------------------------------------------------------- scoring and repair
@torch.no_grad()
def score_candidates(model: SegNet, mu, sd, data: Data, idx_t, cands, zero_audio=False):
    """[B, n_cand] verifier scores (higher = more likely correct)."""
    T = data.T
    frames = data.F[idx_t]
    if zero_audio:
        frames = torch.zeros_like(frames)
    scores = []
    for s, e, m, _ in cands:
        st = (seg_stats(s, e, m) - mu) / sd
        scores.append(model(st, frames if model.use_audio else None,
                            boundary_channels(s, e, m, T) if model.use_audio else None))
    return torch.stack(scores, 1)


def choose(cands, scores):
    """Pick the best candidate per recording: returns (s, e, m, kind) tensors [B, P] / [B]."""
    best = scores.argmax(1)                                                   # [B]
    S = torch.stack([c[0] for c in cands], 1); E = torch.stack([c[1] for c in cands], 1)
    M = torch.stack([c[2] for c in cands], 1)
    K = torch.tensor([c[3] for c in cands], device=S.device)
    ar = torch.arange(S.shape[0], device=S.device)
    return S[ar, best], E[ar, best], M[ar, best], K[best]


# ----------------------------------------------------------------------------- execution
@torch.no_grad()
def pool_cycles(data: Data, idx_t, s, e, m):
    """Classifier inputs (mean-pooled frames, phase bins, mask) for arbitrary cycles, as _pool_seg does."""
    G, K, T = data.cfg['max_gt'], data.cfg['n_phase'], data.T
    s, e, m = _sort_cycles(s, e, m)
    s, e, m = _pad_to(s, G, -1.0), _pad_to(e, G, -1.0), _pad_to(m, G, False)
    n = m.sum(1)
    j = torch.arange(G, device=s.device)[None, :].expand(len(idx_t), -1)
    phase = torch.where(n[:, None] <= 1, torch.zeros_like(j), (j * K // n.clamp(min=1)[:, None]).clamp(max=K - 1))
    sf, ef = frame_span(s, e, T)
    ar = torch.arange(T, device=s.device)
    f = data.F[idx_t].float()
    mm = (ar[None, None, :] >= sf[:, :, None]) & (ar[None, None, :] < ef[:, :, None]) & m[:, :, None]
    mf = mm.float()
    C = torch.einsum('bgt,btd->bgd', mf, f) / mf.sum(-1, keepdim=True).clamp(min=1)
    return C, phase * m.long(), m


@torch.no_grad()
def execute(clf, data: Data, idx_t, s, e, m):
    """Run the classifier on the given cycles. Returns (q, f, d) logits with f aligned to the sorted cycles,
    plus the sorted/padded cycles themselves."""
    C, phase, mask = pool_cycles(data, idx_t, s, e, m)
    clf.eval()
    q, f, d, _, _ = clf(C, phase, mask)
    G = data.cfg['max_gt']
    s2, e2, m2 = _sort_cycles(s, e, m)
    return q, f, d, _pad_to(s2, G, -1.0), _pad_to(e2, G, -1.0), _pad_to(m2, G, False)


@torch.no_grad()
def delivered(data: Data, idx_t, f_logits, s, e, m):
    """Share of each recording's annotated findings delivered correctly by cycles (s, e, m) carrying
    the finding predictions f_logits (IoU >= 0.5 matching, as in the substitution census)."""
    gs, ge, gm = data.gt_s[idx_t], data.gt_e[idx_t], data.gt_m[idx_t]
    inter = (torch.minimum(ge[:, None, :], e[:, :, None]) - torch.maximum(gs[:, None, :], s[:, :, None])).clamp(min=0)
    union = (ge[:, None, :] - gs[:, None, :]) + (e[:, :, None] - s[:, :, None]) - inter
    iou = torch.where(gm[:, None, :] & m[:, :, None], inter / union.clamp(min=1e-6), torch.zeros_like(inter))
    best_iou, best_gt = iou.max(-1)
    matched = (best_iou >= 0.5) & m
    pred = f_logits.argmax(-1)
    lab = torch.gather(data.find[idx_t], 1, best_gt)
    valid = matched & torch.gather(data.find_valid[idx_t], 1, best_gt)
    ok = (pred == lab) & valid
    # Order-free: an annotated cycle is delivered if ANY executed cycle matched to it carries the right
    # label. (A scatter_ with duplicate indices let padding and unmatched cycles overwrite a hit;
    # corrected 2026-10-06, logged in PREREGISTRATION.md.)
    Gg = data.gt_m.shape[1]
    deliv = (ok[:, :, None] & (best_gt[:, :, None] == torch.arange(Gg, device=ok.device)[None, None, :])).any(1)
    nv = data.find_valid[idx_t].sum(1)
    share = (deliv & data.find_valid[idx_t]).sum(1).float() / nv.clamp(min=1)
    return share, nv > 0


@torch.no_grad()
def delivered_prf(data: Data, idx_t, f_logits, s, e, m):
    """Precision-aware version of `delivered` (added 2026-10-06 before the Part-3/4 freeze): every executed
    cycle is a reported finding. recall = share of annotated findings delivered correctly (= delivered());
    precision = distinct annotated findings delivered correctly / executed cycles (duplicates, unmatched and
    wrong cycles are false reports); f1 = harmonic mean (0 when both are 0). Returns (recall, precision, f1, has)."""
    recall, has = delivered(data, idx_t, f_logits, s, e, m)
    nv = data.find_valid[idx_t].sum(1).float()
    hits = recall * nv                                            # distinct annotated findings delivered correctly
    n_exec = m.sum(1).float()
    precision = torch.where(n_exec > 0, hits / n_exec.clamp(min=1), torch.zeros_like(hits))
    f1 = torch.where(recall + precision > 0, 2 * recall * precision / (recall + precision).clamp(min=1e-12),
                     torch.zeros_like(recall))
    return recall, precision, f1, has
