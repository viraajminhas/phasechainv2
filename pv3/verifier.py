"""Learned step verifiers as a controlled evidence ladder.

For each step, Z is the evidence the step itself consumed and W is evidence it left unused.
Among detectors that are functions of Z, ranking by P(error | Z) is optimal, so a verifier can
beat the step's own confidence only by (b) REPAIR: the confidence is mis-ranked on Z, or
(a) NEW EVIDENCE: W is informative about the error given Z. The arms separate the two:

  blind    audio-blind floor: a function of the PREDICTED LABELS only
  Z        same-evidence verifier (repair): the step's logits and the FROZEN-ENCODER evidence
           its head consumed (mean-pooled cycle features). The classifier's own hidden
           embeddings are deliberately not used: out-of-fold outputs come from five different
           fold models whose hidden coordinates are not aligned, so that path is noise.
  ZW       Z plus unused evidence W
  placebo  ZW with W taken from a different patient (must equal Z if W is the reason)
  geom     step 2 only: the ZW network with the audio zeroed, i.e. the FULL boundary geometry
           (boundary-indicator channels) without any frame feature. A label-permutation control
           showed that boundary geometry alone predicts detector errors far better than the five
           summary statistics of Z, so the audio's contribution is ZW - geom, not ZW - Z.

  step        Z (consumed)                                   W (unused)
  1 quality   quality logits, cycle features pooled over rec  frame statistics of the whole window (incl. outside cycles)
  2 segment   detector output statistics                     frame features under the detector's boundaries
  3 finding   finding logits, per-cycle mean-pooled features  within-cycle max-pooled features (mean-pooling discards them)
  4 diagnosis diagnosis logits, cycle features pooled over rec other recordings (sites) of the same patient

Every network has a direct linear path from the standardised logit features to its output, so
recovering the step's own confidence costs nothing; the rest must earn its keep.

Leak rule for step 2: its scorer receives ONLY frame features and the cycles being judged.
Annotated cycles are used solely to create training labels.
"""
from __future__ import annotations
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import Data, IOU_TAU, boundary_iou, frame_span
from .outputs import Outputs

# Recipes frozen 2026-10-05 after tuning by patient-grouped CV on the ICBHI TRAINING POOL only.
HP = dict(d=64, p_in=0.5, p=0.2, lr=1e-3, wd=0.05, epochs=40, batch=64)                       # steps 1, 3, 4
HP_SEG = dict(d=128, p_in=0.2, p=0.2, lr=1e-3, wd=0.05, epochs=80, batch=64, syn_per_real=4)  # step 2


class Emb(nn.Module):
    def __init__(self, d_in=768, hp=HP):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(d_in), nn.Dropout(hp['p_in']), nn.Linear(d_in, hp['d']), nn.GELU())

    def forward(self, x):
        return self.net(x.float())


def out_feats(logits):
    """What a head exposes about its own decision: logits, probabilities, and confidence summaries."""
    p = logits.softmax(-1)
    top = p.topk(min(2, p.shape[-1]), dim=-1).values
    margin = top[..., 0] - (top[..., 1] if top.shape[-1] > 1 else 0)
    ent = -(p * (p + 1e-12).log()).sum(-1)
    return torch.cat([logits, p, top[..., :1], margin[..., None], ent[..., None]], -1)


# ----------------------------------------------------------------------------- models
class RecNet(nn.Module):
    """Recording-level verifier for steps 1 and 4."""

    def __init__(self, n_low, n_emb):
        super().__init__()
        d = HP['d']
        self.low = nn.Sequential(nn.Linear(n_low, d), nn.GELU())
        self.embs = nn.ModuleList([Emb() for _ in range(n_emb)])
        self.head = nn.Sequential(nn.Dropout(HP['p']), nn.Linear(d * (1 + n_emb), d), nn.GELU(), nn.Linear(d, 1))
        self.skip = nn.Linear(n_low, 1)

    def forward(self, low, embs):
        h = [self.low(low)] + [e(x) for e, x in zip(self.embs, embs)]
        return self.head(torch.cat(h, -1))[:, 0] + self.skip(low)[:, 0]


class CycNet(nn.Module):
    """Per-cycle and recording-level verifier for step 3."""

    def __init__(self, n_low, n_emb):
        super().__init__()
        d = HP['d']
        self.low = nn.Sequential(nn.Linear(n_low, d), nn.GELU())
        self.embs = nn.ModuleList([Emb() for _ in range(n_emb)])
        self.mix = nn.Linear(d * (1 + n_emb), d)
        self.ctx = nn.TransformerEncoderLayer(d, 4, 2 * d, dropout=HP['p'], batch_first=True, norm_first=True)
        self.cyc_head = nn.Linear(d, 1)
        self.rec_head = nn.Sequential(nn.Dropout(HP['p']), nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 1))
        self.skip_c = nn.Linear(n_low, 1)
        self.skip_r = nn.Linear(n_low, 1)

    def forward(self, low, embs, mask):
        h = self.mix(torch.cat([self.low(low)] + [e(x) for e, x in zip(self.embs, embs)], -1))
        safe = mask.clone(); safe[:, 0] |= ~mask.any(1)                 # avoid fully-masked rows
        h = self.ctx(h, src_key_padding_mask=~safe)
        cyc = self.cyc_head(h)[..., 0] + self.skip_c(low)[..., 0]
        mf = mask.float()[..., None]
        mean = (h * mf).sum(1) / mf.sum(1).clamp(min=1)
        mx = h.masked_fill(~mask[..., None], -1e4).amax(1) * mask.any(1, keepdim=True).float()
        low_mean = (low * mf).sum(1) / mf.sum(1).clamp(min=1)
        return cyc, self.rec_head(torch.cat([mean, mx], -1))[:, 0] + self.skip_r(low_mean)[:, 0]


class SegNet(nn.Module):
    """Step-2 verifier. `use_audio=False` is the same-evidence arm (detector statistics only)."""

    def __init__(self, use_audio: bool):
        super().__init__()
        d = HP_SEG['d']
        self.use_audio = use_audio
        self.stats = nn.Sequential(nn.Linear(5, d), nn.GELU())
        if use_audio:
            self.emb = Emb(hp=HP_SEG)
            self.inp = nn.Linear(d + 4, d)
            self.c1 = nn.Conv1d(d, d, 7, padding=3); self.c2 = nn.Conv1d(d, d, 7, padding=3)
        self.head = nn.Sequential(nn.Dropout(HP_SEG['p']), nn.Linear(d * (3 if use_audio else 1), d), nn.GELU(), nn.Linear(d, 1))
        self.skip = nn.Linear(5, 1)

    def forward(self, stats, frames=None, chan=None):
        h = [self.stats(stats)]
        if self.use_audio:
            x = self.inp(torch.cat([self.emb(frames), chan], -1)).transpose(1, 2)
            x = x + F.gelu(self.c1(x)); x = x + F.gelu(self.c2(x))
            h += [x.mean(-1), x.amax(-1)]
        return self.head(torch.cat(h, -1))[:, 0] + self.skip(stats)[:, 0]


# ----------------------------------------------------------------------------- step-2 helpers
def seg_stats(s, e, m):
    n = m.sum(1)
    dur = (e - s) * m.float()
    mdur = dur.sum(1) / n.clamp(min=1)
    sdur = ((((dur - mdur[:, None]) ** 2) * m.float()).sum(1) / n.clamp(min=1)).sqrt()
    cv = torch.where(n > 0, sdur / mdur.clamp(min=1e-6), torch.full_like(mdur, 5.0)).clamp(max=5.0)
    first = torch.where(m, s, torch.full_like(s, 1e9)).min(1).values
    last = torch.where(m, e, torch.full_like(e, -1e9)).max(1).values
    cover = torch.where(n > 0, dur.sum(1) / (last - first).clamp(min=1e-6), torch.zeros_like(mdur)).clamp(0, 1)
    return torch.stack([n.float() / 10.0, mdur, sdur, cv, cover], 1)


def boundary_channels(s, e, m, T):
    """[B,T,4]: inside-a-cycle, phase within the cycle, start impulse, end impulse."""
    sf, ef = frame_span(s, e, T)
    ar = torch.arange(T, device=s.device)[None, None, :]
    cover = (ar >= sf[..., None]) & (ar < ef[..., None]) & m[..., None]
    inside = cover.any(1).float()
    phase = (cover.float() * ((ar - sf[..., None]).float() / (ef - sf)[..., None].clamp(min=1).float())).sum(1).clamp(0, 1)
    st = torch.zeros(s.shape[0], T, device=s.device); en = torch.zeros_like(st)
    st.scatter_add_(1, sf.clamp(0, T - 1), m.float()); en.scatter_add_(1, (ef - 1).clamp(0, T - 1), m.float())
    return torch.stack([inside, phase, st.clamp(max=1), en.clamp(max=1)], -1)


def perturb(data: Data, idx_t, gen):
    """Synthetic segmentations for TRAINING the step-2 verifier: start from the detector's or the
    annotated cycles, then shift / jitter / merge / drop. Labels are recomputed against the
    annotations, so the same audio appears with both labels and the model must relate
    boundaries to sound."""
    P, W = data.cfg['max_seg'], data.cfg['window']
    B = len(idx_t)
    dev = data.dev
    rnd = lambda *shape: torch.rand(*shape, device=dev, generator=gen)
    gs, ge, gm = data.gt_s[idx_t][:, :P], data.gt_e[idx_t][:, :P], data.gt_m[idx_t][:, :P]
    if gs.shape[1] < P:
        pad = P - gs.shape[1]
        gs, ge = F.pad(gs, (0, pad), value=-1.0), F.pad(ge, (0, pad), value=-1.0); gm = F.pad(gm, (0, pad), value=False)
    use_gold = (rnd(B) < 0.5)[:, None]
    s = torch.where(use_gold, gs, data.seg_s[idx_t]); e = torch.where(use_gold, ge, data.seg_e[idx_t])
    m = torch.where(use_gold, gm, data.seg_m[idx_t])
    mdur = ((e - s) * m.float()).sum(1) / m.sum(1).clamp(min=1)
    shift = (rnd(B) - 0.5) * mdur * (rnd(B) < 0.5).float()
    sig = rnd(B) * 0.3 * mdur * (rnd(B) < 0.7).float()
    s = s + shift[:, None] + torch.randn(B, P, device=dev, generator=gen) * sig[:, None]
    e = e + shift[:, None] + torch.randn(B, P, device=dev, generator=gen) * sig[:, None]
    merge = (rnd(B) < 0.25)[:, None]                                   # merge pairs (2i, 2i+1)
    even = (torch.arange(P, device=dev) % 2 == 0)[None, :]
    nxt_e = torch.roll(e, -1, 1); nxt_m = torch.roll(m, -1, 1); nxt_m[:, -1] = False
    e = torch.where(merge & even & nxt_m, nxt_e, e)
    m = m & ~(merge & ~even & torch.roll(m, 1, 1))
    m = m & ~((rnd(B) < 0.25)[:, None] & (rnd(B, P) < 0.3))            # drop cycles
    s = s.clamp(0, W); e = torch.maximum(e.clamp(0, W), s + 0.05)
    y = boundary_iou(s, e, m, data.gt_s[idx_t], data.gt_e[idx_t], data.gt_m[idx_t]) >= IOU_TAU
    return s, e, m, y


# ----------------------------------------------------------------------------- features
def consumed_rec(data: Data, idx_t):
    """What the recording-level heads consumed: the set of mean-pooled cycle features (as mean and max over cycles)."""
    m = data.gt_m[idx_t].float()[..., None]
    C = data.Cmean[idx_t].float()
    mean = (C * m).sum(1) / m.sum(1).clamp(min=1)
    mx = C.masked_fill(m == 0, -1e4).amax(1) * (m.sum(1) > 0).float()
    return [mean, mx]


def rec_inputs(data: Data, o: Outputs, step: int, arm: str, idx_t, perm=None):
    """Inputs for the recording-level verifier of step 1 or 4. `perm` re-indexes W for the placebo."""
    logits = o.q if step == 1 else o.d
    low = [out_feats(logits[idx_t])]
    embs = consumed_rec(data, idx_t)
    if arm in ('ZW', 'placebo'):
        w = idx_t if perm is None else perm
        if step == 4:
            sb = o.sib
            # agreement of the (possibly placebo) other-site evidence with THIS recording's prediction
            agree = sb['mean_p'][w].gather(1, o.dhat[idx_t][:, None])
            low.append(torch.cat([sb['mean_p'][w], agree, sb['has'][w][:, None].float(),
                                  (sb['n'][w] / 10.0)[:, None]], -1))
        else:
            f = data.F[w].float()
            embs += [f.mean(1), f.amax(1)]
    return torch.cat(low, -1), embs


def cyc_inputs(data: Data, o: Outputs, arm: str, idx_t, perm=None):
    low = out_feats(o.f[idx_t])
    embs = [data.Cmean[idx_t]]
    if arm in ('ZW', 'placebo'):
        w = idx_t if perm is None else perm
        embs += [data.Cmax[w], (data.Cmax[w].float() - data.Cmean[w].float())]
    return low, embs


# ----------------------------------------------------------------------------- training
def _loop(model, n_train, step_fn, seed, hp=HP):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=hp['lr'], weight_decay=hp['wd'])
    spe = math.ceil(n_train / hp['batch'])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=hp['lr'], total_steps=max(spe * hp['epochs'], 2), pct_start=0.1)
    model.train()
    for _ in range(hp['epochs']):
        perm = rng.permutation(n_train)
        for i in range(0, n_train, hp['batch']):
            loss = step_fn(perm[i:i + hp['batch']])
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
    model.eval()
    return model


def _bce(logit, y, w=None):
    if w is not None:
        if w.sum() == 0:
            return logit.sum() * 0.0
        return (F.binary_cross_entropy_with_logits(logit, y.float(), reduction='none') * w).sum() / w.sum()
    return F.binary_cross_entropy_with_logits(logit, y.float())


def _wperm(data: Data, idx, seed):
    """For the placebo: map each recording to a recording of a DIFFERENT patient."""
    rng = np.random.default_rng(900 + seed)
    idx = np.asarray(idx)
    out = rng.permutation(idx)
    for _ in range(100):
        bad = data.patient[out] == data.patient[idx]
        if not bad.any():
            break
        out[bad] = rng.choice(idx, int(bad.sum()))
    assert not (data.patient[out] == data.patient[idx]).any(), 'placebo pairing kept a same-patient match'
    return out


def fit_score_rec(data: Data, o: Outputs, step: int, arm: str, tr, te, seed: int):
    dev = data.dev
    k = step - 1
    tr = np.asarray(tr); tr = tr[o.defd[torch.as_tensor(tr, device=dev), k].cpu().numpy()]
    tr_t, te_t = torch.as_tensor(tr, device=dev), torch.as_tensor(te, device=dev)
    ptr = torch.as_tensor(_wperm(data, tr, seed), device=dev) if arm == 'placebo' else None
    pte = torch.as_tensor(_wperm(data, te, seed + 1), device=dev) if arm == 'placebo' else None
    low, embs = rec_inputs(data, o, step, arm, tr_t, ptr)
    mu, sd = low.mean(0, keepdim=True), low.std(0, keepdim=True) + 1e-6
    model = RecNet(low.shape[1], len(embs)).to(dev)
    y = o.y[tr_t, k]

    def step_fn(b):
        bt = torch.as_tensor(b, device=dev)
        return _bce(model((low[bt] - mu) / sd, [e[bt] for e in embs]), y[bt])
    _loop(model, len(tr), step_fn, seed)
    with torch.no_grad():
        lo, em = rec_inputs(data, o, step, arm, te_t, pte)
        return model((lo - mu) / sd, em).cpu().numpy()


def fit_score_cyc(data: Data, o: Outputs, arm: str, tr, te, seed: int):
    """Returns (per-cycle scores [n, G], recording-level scores [n])."""
    dev = data.dev
    tr = np.asarray(tr); tr = tr[o.defd[torch.as_tensor(tr, device=dev), 2].cpu().numpy()]
    tr_t, te_t = torch.as_tensor(tr, device=dev), torch.as_tensor(te, device=dev)
    ptr = torch.as_tensor(_wperm(data, tr, seed), device=dev) if arm == 'placebo' else None
    pte = torch.as_tensor(_wperm(data, te, seed + 1), device=dev) if arm == 'placebo' else None
    low, embs = cyc_inputs(data, o, arm, tr_t, ptr)
    valid = data.find_valid[tr_t]
    mu = (low * valid[..., None]).sum((0, 1)) / valid.sum().clamp(min=1)
    sd = (((low - mu) ** 2 * valid[..., None]).sum((0, 1)) / valid.sum().clamp(min=1)).sqrt() + 1e-6
    model = CycNet(low.shape[-1], len(embs)).to(dev)
    yc, yr = o.cyc_ok[tr_t], o.y[tr_t, 2]

    def step_fn(b):
        bt = torch.as_tensor(b, device=dev)
        c, r = model((low[bt] - mu) / sd, [e[bt] for e in embs], valid[bt])
        return _bce(c, yc[bt], valid[bt].float()) + _bce(r, yr[bt])
    _loop(model, len(tr), step_fn, seed)
    with torch.no_grad():
        lo, em = cyc_inputs(data, o, arm, te_t, pte)
        c, r = model((lo - mu) / sd, em, data.find_valid[te_t])
        return c.cpu().numpy(), r.cpu().numpy()


def fit_score_seg(data: Data, o: Outputs, arm: str, tr, te, seed: int):
    dev, T = data.dev, data.T
    tr = np.asarray(tr); tr = tr[o.defd[torch.as_tensor(tr, device=dev), 1].cpu().numpy()]
    tr_t, te_t = torch.as_tensor(tr, device=dev), torch.as_tensor(te, device=dev)
    use_audio = arm in ('ZW', 'placebo', 'geom')
    zero_audio = arm == 'geom'
    model = SegNet(use_audio).to(dev)
    gen = torch.Generator(device=dev); gen.manual_seed(seed)
    st_all = seg_stats(data.seg_s[tr_t], data.seg_e[tr_t], data.seg_m[tr_t])
    mu, sd = st_all.mean(0, keepdim=True), st_all.std(0, keepdim=True) + 1e-6
    wtr = torch.as_tensor(_wperm(data, tr, seed), device=dev) if arm == 'placebo' else tr_t
    wte = torch.as_tensor(_wperm(data, te, seed + 1), device=dev) if arm == 'placebo' else te_t

    def step_fn(b):
        bt = tr_t[torch.as_tensor(b, device=dev)]
        wb = wtr[torch.as_tensor(b, device=dev)]
        s, e, m, y = [data.seg_s[bt]], [data.seg_e[bt]], [data.seg_m[bt]], [data.y2[bt]]
        for _ in range(HP_SEG['syn_per_real']):
            ps, pe, pm, py = perturb(data, bt, gen)
            s.append(ps); e.append(pe); m.append(pm); y.append(py)
        s, e, m, y = torch.cat(s), torch.cat(e), torch.cat(m), torch.cat(y)
        rep = 1 + HP_SEG['syn_per_real']
        frames = data.F[wb].repeat(rep, 1, 1) if use_audio else None
        if zero_audio:
            frames = torch.zeros_like(frames)
        chan = boundary_channels(s, e, m, T) if use_audio else None
        return _bce(model((seg_stats(s, e, m) - mu) / sd, frames, chan), y)
    _loop(model, len(tr), step_fn, seed, HP_SEG)
    with torch.no_grad():
        out = []
        for i in range(0, len(te_t), 128):
            bt, wb = te_t[i:i + 128], wte[i:i + 128]
            s, e, m = data.seg_s[bt], data.seg_e[bt], data.seg_m[bt]
            fr = data.F[wb] if use_audio else None
            if zero_audio:
                fr = torch.zeros_like(fr)
            out.append(model((seg_stats(s, e, m) - mu) / sd, fr,
                             boundary_channels(s, e, m, T) if use_audio else None))
        return torch.cat(out).cpu().numpy()
