"""Classifier outputs -> step correctness labels, standard baselines, and label-free checks.

All scores follow one convention: HIGHER = step more likely CORRECT.

Standard baselines (evidence the step already used, or other models of the same kind):
  conf    max softmax probability of the step's own head
  mcd     MC-dropout agreement with the deterministic prediction (20 passes)
  ens     deep ensemble (5 independently seeded classifiers): mean probability the ensemble
          assigns to this classifier's predicted class
  rarity  log frequency of the predicted class among this classifier's out-of-fold
          predictions (audio-blind; the trivial rule that beat our earlier benchmark)
  struct  step 2 only (it has no head): regularity of the detector's cycle durations

Label-free checks built on evidence the step did NOT use (no training, no labels):
  period  step 2: if the detector's cycles are right, the audio must line up across them.
          Phase-locking contrast of frame features (aligned minus half-cycle-shifted
          similarity) plus agreement between detector cycle length and an independent
          period estimate from the feature autocorrelation.
  sites   step 4: mean probability that the SAME PATIENT'S OTHER RECORDINGS (other chest or
          valve sites, same split) assign to this recording's predicted diagnosis.
"""
from __future__ import annotations
import os

import numpy as np
import torch

from .data import Data, ROOT, IGN, FIT, VAL, TEST, FPS, FIND_TAU, frame_span

OUT = os.path.join(ROOT, 'out')
SEEDS = (42, 123, 456, 789, 1234)


def _ent(p):
    return -(p * (p + 1e-12).log()).sum(-1)


class Outputs:
    def __init__(self, data: Data, seed: int, seeds=SEEDS):
        self.data, self.seed = data, seed
        dev = data.dev
        z = np.load(os.path.join(OUT, f'{data.ds}_{data.backbone}_seed{seed}.npz'))
        t = lambda k: torch.as_tensor(z[k], device=dev)
        self.q, self.f, self.d = t('q').float(), t('f').float(), t('d').float()
        self.rec, self.cyc = t('rec'), t('cyc')                      # float16
        self.pq, self.pf, self.pd = self.q.softmax(-1), self.f.softmax(-1), self.d.softmax(-1)
        self.qhat, self.fhat, self.dhat = self.q.argmax(-1), self.f.argmax(-1), self.d.argmax(-1)

        # ---------------- step correctness labels (1 = correct) and where they are defined
        valid = data.find_valid
        self.cyc_ok = (self.fhat == data.find) & valid
        nv = valid.sum(1)
        acc = self.cyc_ok.sum(1).float() / nv.clamp(min=1)
        self.find_acc = acc
        y = torch.stack([self.qhat == data.qual, data.y2, acc >= FIND_TAU, self.dhat == data.diag], 1)
        d_ = torch.stack([torch.ones_like(nv, dtype=torch.bool), data.y2_def, nv > 0, data.diag != IGN], 1)
        self.y, self.defd = y & d_, d_

        fit = torch.as_tensor(data.idx(FIT), device=dev)
        self.fit_t = fit

        # ---------------- standard baselines
        N, G = data.N, data.cfg['max_gt']
        nan = torch.full((N,), float('nan'), device=dev)
        mcyc = lambda v: (v * valid.float()).sum(1) / nv.clamp(min=1)

        def logfreq(pred_fit, n_cls, pred):
            c = torch.bincount(pred_fit.flatten(), minlength=n_cls).float()
            return ((c + 0.5) / (c.sum() + 0.5 * n_cls)).log()[pred]

        n_seg = data.seg_m.sum(1)
        dur = (data.seg_e - data.seg_s) * data.seg_m.float()
        mdur = dur.sum(1) / n_seg.clamp(min=1)
        sdur = ((((dur - mdur[:, None]) ** 2) * data.seg_m.float()).sum(1) / n_seg.clamp(min=1)).sqrt()
        cv = torch.where(n_seg > 0, sdur / mdur.clamp(min=1e-6), torch.full_like(mdur, 5.0)).clamp(max=5.0)
        first = torch.where(data.seg_m, data.seg_s, torch.full_like(data.seg_s, 1e9)).min(1).values
        last = torch.where(data.seg_m, data.seg_e, torch.full_like(data.seg_e, -1e9)).max(1).values
        cover = torch.where(n_seg > 0, dur.sum(1) / (last - first).clamp(min=1e-6), torch.zeros_like(mdur)).clamp(0, 1)
        self.seg_stats = torch.stack([n_seg.float() / 10.0, mdur, sdur, cv, cover], 1)     # dependent evidence for step 2

        conf_c = self.pf.max(-1).values
        rar_c = logfreq(self.fhat[fit][valid[fit]], data.cfg['n_find'], self.fhat)
        mcd_c = t('mc_f_agree').float()
        self.base = {
            'conf': torch.stack([self.pq.max(-1).values, -cv, mcyc(conf_c), self.pd.max(-1).values], 1),
            'rarity': torch.stack([logfreq(self.qhat[fit], 2, self.qhat),
                                   logfreq(n_seg[fit].clamp(max=63), 64, n_seg.clamp(max=63)),
                                   mcyc(rar_c), logfreq(self.dhat[fit], data.cfg['n_diag'], self.dhat)], 1),
            'mcd': torch.stack([t('mc_q_agree').float(), nan, mcyc(mcd_c), t('mc_d_agree').float()], 1),
        }
        self.base_cyc = {'conf': conf_c, 'rarity': rar_c, 'mcd': mcd_c}

        # ---------------- deep ensemble (needs every seed's outputs)
        paths = [os.path.join(OUT, f'{data.ds}_{data.backbone}_seed{s}.npz') for s in seeds]
        if all(os.path.exists(p) for p in paths):
            eq = ef = ed = 0.0
            for p in paths:
                zz = np.load(p)
                eq = eq + torch.as_tensor(zz['q'], device=dev).float().softmax(-1) / len(paths)
                ef = ef + torch.as_tensor(zz['f'], device=dev).float().softmax(-1) / len(paths)
                ed = ed + torch.as_tensor(zz['d'], device=dev).float().softmax(-1) / len(paths)
            ens_c = ef.gather(-1, self.fhat[..., None])[..., 0]
            self.base['ens'] = torch.stack([eq.gather(-1, self.qhat[:, None])[:, 0], nan, mcyc(ens_c),
                                            ed.gather(-1, self.dhat[:, None])[:, 0]], 1)
            self.base_cyc['ens'] = ens_c

        # ---------------- label-free checks on unused evidence
        self.sib = self._sites()
        self.period = self._periodicity()
        self.free = {'sites': torch.stack([nan, nan, nan, self.sib['agree']], 1),
                     'period': torch.stack([nan, self.period['score'], nan, nan], 1)}

    # ------------------------------------------------------------------ multi-site
    @torch.no_grad()
    def _sites(self):
        """Evidence from the same patient's OTHER recordings in the same split."""
        data, dev = self.data, self.data.dev
        N, nd = data.N, data.cfg['n_diag']
        key = data.patient.astype(np.int64) * 10 + data.split
        mean_p = torch.zeros(N, nd, device=dev); agree = torch.zeros(N, device=dev)
        n_sib = torch.zeros(N, device=dev)
        for k in np.unique(key):
            idx = np.flatnonzero(key == k)
            if len(idx) < 2:
                continue
            it = torch.as_tensor(idx, device=dev)
            p = self.pd[it]                                           # [m, nd]
            others = (p.sum(0, keepdim=True) - p) / (len(idx) - 1)    # leave-one-out mean
            mean_p[it] = others
            agree[it] = others.gather(1, self.dhat[it][:, None])[:, 0]
            n_sib[it] = len(idx) - 1
        has = n_sib > 0
        agree = torch.where(has, agree, self.pd.max(-1).values)       # no sibling: fall back to own confidence
        return {'mean_p': mean_p, 'agree': agree, 'n': n_sib, 'has': has}

    # ------------------------------------------------------------------ periodicity
    @torch.no_grad()
    def _periodicity(self, K: int | None = None):
        """Label-free segmentation check from the frame features and the detector's cycles only."""
        data, dev = self.data, self.data.dev
        N, P, T = data.N, data.cfg['max_seg'], data.T
        K = K or data.cfg['n_phase']
        heart = data.ds == 'circor'
        sf, ef = frame_span(data.seg_s, data.seg_e, T)
        contrast = torch.zeros(N, device=dev); mismatch = torch.zeros(N, device=dev)
        lag_lo, lag_hi = (int(0.3 * FPS), int(2.0 * FPS)) if heart else (int(1.0 * FPS), int(8.0 * FPS))
        ph = (torch.arange(K, device=dev).float() + 0.5) / K
        B = 32
        for i in range(0, N, B):
            f = data.F[i:i + B].float()
            f = f - f.mean(1, keepdim=True)                            # remove the recording's mean
            m = data.seg_m[i:i + B]
            span = (ef[i:i + B] - sf[i:i + B]).float()
            pos = (sf[i:i + B].float()[:, :, None] + ph[None, None, :] * span[:, :, None]).long().clamp(0, T - 1)
            x = torch.gather(f[:, None].expand(-1, P, -1, -1), 2, pos[..., None].expand(-1, -1, -1, f.shape[-1]))
            x = torch.nn.functional.normalize(x, dim=-1) * m[:, :, None, None].float()      # [b,P,K,D]
            n = m.sum(1).float()
            pairs = (n * (n - 1)).clamp(min=1)
            s = x.sum(1)                                               # [b,K,D]
            al = ((s * s).sum(-1) - (x * x).sum(-1).sum(1)).mean(1) / pairs
            xr = torch.roll(x, shifts=K // 2, dims=2); sr = xr.sum(1)
            sh = ((s * sr).sum(-1) - (x * xr).sum(-1).sum(1)).mean(1) / pairs
            contrast[i:i + B] = torch.where(n >= 2, al - sh, torch.full_like(al, -1.0))
            # independent period estimate: lag maximizing mean cosine similarity of frames
            fn = torch.nn.functional.normalize(f, dim=-1)
            ac = torch.stack([(fn[:, :-L] * fn[:, L:]).sum(-1).mean(1) for L in range(lag_lo, lag_hi + 1)], 1)
            period = (ac.argmax(1) + lag_lo).float() / FPS
            dur = (data.seg_e[i:i + B] - data.seg_s[i:i + B])
            med = torch.where(m, dur, torch.full_like(dur, float('nan'))).nanmedian(1).values
            mm = -(med / period).log().abs()
            mismatch[i:i + B] = torch.where(n >= 1, mm, torch.full_like(mm, -3.0))
        fit = self.fit_t
        zc = (contrast - contrast[fit].mean()) / (contrast[fit].std() + 1e-9)
        zm = (mismatch - mismatch[fit].mean()) / (mismatch[fit].std() + 1e-9)
        return {'contrast': contrast, 'mismatch': mismatch, 'score': zc + zm,
                'feats': torch.stack([zc, zm], 1)}
