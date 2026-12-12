"""POST HOC (2026-10-25, after every read; not pre-registered): the Part-16 end-to-end clip classifier re-trained with the
same data, splits, seeds and epochs as the frozen run, this time saving class probabilities, plus a class-balanced variant
(cross-entropy weights = inverse class frequency on FIT_g) trained with the same seed. Purpose: test whether the annotated
pipeline's macro-recall advantage over the end-to-end model (posthoc/posthoc_e2e_metrics.py) survives when the end-to-end
model is given a balanced objective, and compare both at matched operating points from the saved probabilities.
No frozen file is read for training or written; outputs go to {ROOT}/e2e_posthoc/<target>_s<seed>_g<g>.npz. The plain
variant is compared with the frozen Part-16 decisions as a replication check (agreement printed).

  python run_e2e_posthoc.py <target> [<target> ...]       targets: sprsound hflung icbhi_rec
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import hf_common as H                                     # noqa: E402
import run_alloc as RA                                    # noqa: E402
import run_mca as RM                                      # noqa: E402
import run_transfer as RT                                 # noqa: E402
from pv3.data import ROOT, IGN                            # noqa: E402

SEEDS = (42, 123, 456, 789, 1234)
OUT = os.path.join(ROOT, 'e2e_posthoc')
FROZEN = os.path.join(ROOT, 'e2e16', 'cf')


def load(t):
    if t == 'sprsound':
        return RA.load('sprsound', 'cf')
    if t == 'hflung':
        return H.load('hflung')
    return RM.load_icbhi_rec()


def splits(data, t, g):
    return RM.icbhi_splits(data, g) if t == 'icbhi_rec' else RA.outer_splits(data, t, g)


def epochs_for(t):
    if t != 'icbhi_rec':
        return int(json.load(open(os.path.join(RT.OUT, 'clip_epochs.json')))[t]['e_star'])
    return int(json.load(open(os.path.join(ROOT, 'e2e16', 'clip_epochs_icbhi_rec.json')))['e_star'])


def train(data, idx, seed, epochs, weight=None, hp=RT.CLIP):
    """run_transfer.train_clip, with an optional class-weight vector for the cross-entropy (None reproduces Part 16)."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    idx = idx[data.diag[torch.as_tensor(idx, device=data.dev)].cpu().numpy() != IGN]
    model = RT.Clip().to(data.dev)
    opt = torch.optim.AdamW(model.parameters(), lr=hp['lr'], weight_decay=hp['wd'])
    y = data.diag
    w = None if weight is None else torch.as_tensor(weight, dtype=torch.float32, device=data.dev)
    for _ in range(epochs):
        model.train()
        perm = rng.permutation(idx)
        for i in range(0, len(perm), hp['batch']):
            it = torch.as_tensor(perm[i:i + hp['batch']], device=data.dev)
            loss = F.cross_entropy(model(data.F[it]), y[it], weight=w)
            opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    model.eval()
    return model


@torch.no_grad()
def proba(model, data, idx):
    out = []
    for i in range(0, len(idx), 256):
        out.append(torch.softmax(model(data.F[torch.as_tensor(idx[i:i + 256], device=data.dev)]).float(), -1).cpu().numpy())
    return np.concatenate(out)


def main():
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    os.makedirs(OUT, exist_ok=True)
    for t in sys.argv[1:]:
        data = load(t)
        ep = epochs_for(t)
        diag = data.diag.cpu().numpy()
        for seed in SEEDS:
            for g in range(RA.G_OUT):
                fo = os.path.join(OUT, '%s_s%d_g%d.npz' % (t, seed, g))
                if os.path.exists(fo):
                    print('skip', fo, flush=True)
                    continue
                t0 = time.time()
                fit, _, out_g = splits(data, t, g)
                yf = diag[fit]; yf = yf[yf != IGN]
                counts = np.bincount(yf, minlength=4).astype(float)
                weights = np.where(counts > 0, counts.sum() / (4.0 * np.maximum(counts, 1)), 0.0)
                s = seed * 100 + 16 + 1000 * g
                m_plain = train(data, fit, s, ep)
                p_plain = proba(m_plain, data, out_g)
                m_bal = train(data, fit, s, ep, weight=weights)
                p_bal = proba(m_bal, data, out_g)
                agree = float('nan')
                fz = os.path.join(FROZEN, 'e2e16_%s_s%d_g%d.npz' % (t, seed, g))
                if os.path.exists(fz):
                    z = np.load(fz)
                    if np.array_equal(z['idx'], out_g):
                        agree = float((z['e2e'] == p_plain.argmax(1)).mean())
                RA.save_atomic(fo, idx=out_g, y=diag[out_g], p_plain=p_plain.astype(np.float32), p_bal=p_bal.astype(np.float32),
                               e2e_plain=p_plain.argmax(1), e2e_bal=p_bal.argmax(1), prior=counts / counts.sum(), weights=weights,
                               epochs=np.array(ep), seed=np.array(seed), group=np.array(g))
                print('%s seed %d group %d [%.0fs] epochs %d, agreement with frozen decisions %.3f (outcomes saved, not printed)' % (
                    t, seed, g, time.time() - t0, ep, agree), flush=True)
        print('E2E_POSTHOC_DONE', t, flush=True)


if __name__ == '__main__':
    main()
