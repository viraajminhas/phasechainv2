"""The few earlier functions Part 10 uses, copied verbatim so that Part 10's import closure (and its frozen hash) is
small and complete: patient_folds (pv3/clf.py), unit_presence, annotated_presence, LR_C, N_FOLDS (run_compose.py,
Part 6), and the attention-pooled clip classifier with its recipe (run_transfer.py, Part 9). Only the import lines
differ; tests/test_part10.py checks that each copy is token-identical to its source.
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from pv3.data import IGN
from pv3 import lseg as L

LR_C = 1.0
N_FOLDS = 5
CLIP = dict(d=256, lr=1e-3, wd=0.01, batch=32, max_epochs=40, p=0.2)


def patient_folds(patients: np.ndarray, k: int, seed: int) -> np.ndarray:
    uniq = np.array(sorted(set(patients.tolist())))
    rng = np.random.default_rng(1000 + seed)
    rng.shuffle(uniq)
    fold_of = {p: i % k for i, p in enumerate(uniq)}
    return np.array([fold_of[p] for p in patients])


@torch.no_grad()
def unit_presence(probs, s, e, m, K):
    """max unit probability per finding class [n,K] and the unit logits [n,P,K]."""
    ul = L.unit_logits(probs, s, e, m, K)
    up = torch.softmax(ul, -1) * m[..., None]
    return up.max(1).values.cpu().numpy(), ul


def annotated_presence(data):
    K = data.cfg['n_find']
    find = data.find.cpu().numpy(); fv = data.find_valid.cpu().numpy()
    P = np.zeros((data.N, K))
    for i in range(data.N):
        P[i, find[i][fv[i]]] = 1.0
    return P


class Clip(nn.Module):
    """Attention pooling over frozen frame features -> record label."""
    def __init__(self, n_out=4, hp=CLIP):
        super().__init__()
        self.inp = nn.Sequential(nn.LayerNorm(768), nn.Dropout(hp['p']), nn.Linear(768, hp['d']), nn.GELU())
        self.att = nn.Linear(hp['d'], 1)
        self.out = nn.Sequential(nn.Dropout(hp['p']), nn.Linear(hp['d'], n_out))

    def forward(self, x):
        h = self.inp(x.float())
        a = torch.softmax(self.att(h).squeeze(-1), dim=1)
        return self.out((a[..., None] * h).sum(1))


def train_clip(data, idx, seed, epochs, eval_idx=None, hp=CLIP):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    idx = idx[data.diag[torch.as_tensor(idx, device=data.dev)].cpu().numpy() != IGN]
    model = Clip().to(data.dev)
    opt = torch.optim.AdamW(model.parameters(), lr=hp['lr'], weight_decay=hp['wd'])
    y = data.diag
    curve = []
    for _ in range(epochs):
        model.train()
        perm = rng.permutation(idx)
        for i in range(0, len(perm), hp['batch']):
            it = torch.as_tensor(perm[i:i + hp['batch']], device=data.dev)
            loss = F.cross_entropy(model(data.F[it]), y[it])
            opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if eval_idx is not None:
            curve.append(clip_loss(model, data, eval_idx))
    model.eval()
    return model, curve


@torch.no_grad()
def clip_loss(model, data, idx):
    model.eval()
    it = torch.as_tensor(idx, device=data.dev)
    ok = data.diag[it] != IGN
    return float(F.cross_entropy(model(data.F[it[ok]]), data.diag[it[ok]]).item())
