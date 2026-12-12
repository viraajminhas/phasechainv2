"""Executed-chain scoring: run EVERY candidate segmentation through the classifier and expose
what the downstream steps say about it. This is the infrastructure for consequence-aware repair:
a candidate is judged not only by the segmentation verifier (local evidence) but by the executed
cascade it induces (quality / finding / diagnosis outputs and their verifiers).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .data import Data
from .repair import execute, _sort_cycles, _pad_to


@torch.no_grad()
def execute_all(clf, data: Data, idx_t, cands):
    """Execute the classifier on every candidate. Returns dict of stacked tensors over candidates:
    q [B,C,2], f [B,C,G,nf], d [B,C,nd], s/e/m [B,C,G], kind [C]."""
    Q, Fl, D, S, E, M = [], [], [], [], [], []
    for s, e, m, _ in cands:
        q, f, d, s2, e2, m2 = execute(clf, data, idx_t, s, e, m)
        Q.append(q); Fl.append(f); D.append(d); S.append(s2); E.append(e2); M.append(m2)
    kind = torch.tensor([c[3] for c in cands], device=idx_t.device)
    return dict(q=torch.stack(Q, 1), f=torch.stack(Fl, 1), d=torch.stack(D, 1),
                s=torch.stack(S, 1), e=torch.stack(E, 1), m=torch.stack(M, 1), kind=kind)


@torch.no_grad()
def chain_features(ex, seg_score, ref_d=None):
    """Per-candidate features of the executed chain, [B, C, k]:
      0 segmentation verifier score (logit)
      1 diagnosis max softmax under this candidate
      2 diagnosis entropy
      3 agreement of this candidate's diagnosis with the reference diagnosis (detector cycles) [0/1]
      4 probability the candidate assigns to the reference diagnosis
      5 mean finding confidence over the candidate's cycles
      6 number of cycles / 10
      7 quality max softmax
    """
    pd = ex['d'].softmax(-1)
    conf_d = pd.max(-1).values
    ent_d = -(pd * (pd + 1e-12).log()).sum(-1)
    if ref_d is None:
        ref_d = ex['d'][:, 0].argmax(-1)                        # candidate 0 is the detector
    agree = (ex['d'].argmax(-1) == ref_d[:, None]).float()
    p_ref = pd.gather(-1, ref_d[:, None, None].expand(-1, pd.shape[1], 1))[..., 0]
    pf = ex['f'].softmax(-1).max(-1).values                      # [B,C,G]
    mf = ex['m'].float()
    conf_f = (pf * mf).sum(-1) / mf.sum(-1).clamp(min=1)
    ncyc = mf.sum(-1) / 10.0
    conf_q = ex['q'].softmax(-1).max(-1).values
    return torch.stack([seg_score, conf_d, ent_d, agree, p_ref, conf_f, ncyc, conf_q], -1)


def select(scores):
    """argmax over candidates: scores [B, C] -> index [B]."""
    return scores.argmax(1)


def gather_choice(ex, idx):
    ar = torch.arange(ex['s'].shape[0], device=idx.device)
    return {k: (v[ar, idx] if k != 'kind' else v[idx]) for k, v in ex.items()}
