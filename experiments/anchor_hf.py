"""Part 8 anchor: event detection on HF_Lung_V1 with the frozen AST frames, scored by the HF_Lung_V2 event rule
(Hsu et al., arXiv 2102.04062, Sec. 2.5): a detected and a ground-truth event match one-to-one when their Jaccard index is
>= 0.5; unmatched ground truth = FN, unmatched detections = FP; F1 = 2TP / (2TP + FP + FN), pooled over files. As in the
published tables, inhalation and exhalation are scored on all files, CAS (wheeze, rhonchi, stridor) only on files that
contain CAS and DAS (crackles) only on files that contain DAS. Our frames are ~10 per second (published models 31-62),
so the comparison is approximate. Segment F1 (frame level, pooled) is reported at our frame rate.

A multi-label frame tagger (pv3.lseg architecture, 4 sigmoid outputs: I, E, CAS, DAS) is trained on FIT only; events are
runs of probability > 0.5 (no merging; runs of one frame kept, the published minimum is 0.05 s).

  python anchor_hf.py <seed> [<seed> ...]     development: train FIT, score VAL -> hf/dev/anchor_seed{s}.npz
  PV3_TEST=1 python anchor_hf.py ...           test: dataset hflung_test, score TEST (run_hf.freeze_gate rules apply)
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import hf_common as H                    # noqa: E402
from pv3.data import FIT, VAL, TEST, FPS  # noqa: E402
from pv3 import lseg as L                 # noqa: E402
import run_hf as RH                       # noqa: E402

CLASSES = ['I', 'E', 'CAS', 'DAS']
CAS = ('Wheeze', 'Rhonchi', 'Stridor')
HP = dict(L.LS, epochs=40)


def events_of(rows):
    out = []
    for r in rows:
        ev = {c: [] for c in CLASSES}
        for t, s, e in r.get('events', []):
            c = 'CAS' if t in CAS else 'DAS' if t == 'D' else t
            if c in ev:
                ev[c].append((s, e))
        for c in CLASSES:                       # same-class overlapping events (e.g. wheeze over rhonchus) form one event
            merged = []
            for s, e in sorted(ev[c]):
                if merged and s < merged[-1][1]:
                    merged[-1] = (merged[-1][0], max(merged[-1][1], e))
                else:
                    merged.append((s, e))
            ev[c] = merged
        out.append(ev)
    return out


def frame_targets(evs, T):
    Y = np.zeros((len(evs), T, 4), np.float32)
    for i, ev in enumerate(evs):
        for k, c in enumerate(CLASSES):
            for s, e in ev[c]:
                a, b = int(np.floor(s * FPS)), int(np.ceil(e * FPS))
                Y[i, max(a, 0):min(b, T), k] = 1
    return Y


class Tagger(nn.Module):
    def __init__(self, hp=HP, n_out=4):
        super().__init__()
        self.inp = nn.Sequential(nn.LayerNorm(768), nn.Dropout(hp['p_in']), nn.Linear(768, hp['d']), nn.GELU())
        self.rnn = nn.GRU(hp['d'], hp['d'], num_layers=hp['layers'], batch_first=True, bidirectional=True, dropout=hp['dropout'])
        self.out = nn.Sequential(nn.Dropout(hp['dropout']), nn.Linear(2 * hp['d'], n_out))

    def forward(self, x):
        return self.out(self.rnn(self.inp(x.float()))[0])


def train(data, idx, Y, seed, hp=HP):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    model = Tagger(hp).to(data.dev)
    opt = torch.optim.AdamW(model.parameters(), lr=hp['lr'], weight_decay=hp['wd'])
    spe = int(np.ceil(len(idx) / hp['batch']))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=hp['lr'], total_steps=spe * hp['epochs'], pct_start=0.1)
    Yt = torch.as_tensor(Y, device=data.dev)
    pos = Yt.mean((0, 1)).clamp(min=1e-3)
    pw = ((1 - pos) / pos).clamp(0.2, 20.0)
    model.train()
    for _ in range(hp['epochs']):
        perm = rng.permutation(len(idx))
        for i in range(0, len(perm), hp['batch']):
            b = perm[i:i + hp['batch']]
            logit = model(data.F[torch.as_tensor(idx[b], device=data.dev)])
            loss = F.binary_cross_entropy_with_logits(logit, Yt[torch.as_tensor(b, device=data.dev)], pos_weight=pw)
            opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
    model.eval()
    return model


@torch.no_grad()
def predict(model, data, idx):
    out = []
    for i in range(0, len(idx), 128):
        out.append(torch.sigmoid(model(data.F[torch.as_tensor(idx[i:i + 128], device=data.dev)])).cpu().numpy())
    return np.concatenate(out)


def decode(p, thr=0.5):
    on = p > thr
    ev, t = [], 0
    while t < len(on):
        if on[t]:
            u = t
            while u < len(on) and on[u]:
                u += 1
            ev.append((t / FPS, u / FPS)); t = u
        else:
            t += 1
    return ev


def match_counts(det, gt):
    """one-to-one greedy matching by Jaccard >= 0.5 (descending): (TP, FP, FN)."""
    pairs = []
    for i, (a, b) in enumerate(det):
        for j, (c, d) in enumerate(gt):
            inter = max(0.0, min(b, d) - max(a, c)); union = max(b, d) - min(a, c)
            if union > 0 and inter / union >= 0.5:
                pairs.append((inter / union, i, j))
    used_d, used_g, tp = set(), set(), 0
    for _, i, j in sorted(pairs, reverse=True):
        if i not in used_d and j not in used_g:
            used_d.add(i); used_g.add(j); tp += 1
    return tp, len(det) - tp, len(gt) - tp


def main():
    seeds = [int(x) for x in sys.argv[1:]]
    test_mode = os.environ.get('PV3_TEST') == '1'
    out_dir = os.path.join(H.HF_ROOT, 'test' if test_mode else 'dev')
    os.makedirs(out_dir, exist_ok=True)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    name = 'hflung_test' if test_mode else 'hflung'
    if test_mode:
        RH.freeze_gate(out_dir)                                    # same freeze, hash and artifact rules as run_hf.py
        RH.guard_one_read(out_dir, 'anchor', seeds)
    data = H.load(name)
    if test_mode:
        RH.check_fit_identity(data)
    rows = [json.loads(l) for l in open(os.path.join(H.HF_ROOT, 'step_labels', f'{name}_labels.jsonl'))]
    evs = events_of(rows)
    fit = data.idx(FIT); ev_idx = data.idx(TEST) if test_mode else data.idx(VAL)
    Y = frame_targets([evs[i] for i in fit], data.T)
    Yev = frame_targets([evs[i] for i in ev_idx], data.T)
    for seed in seeds:
        t0 = time.time()
        model = train(data, fit, Y, seed)
        P = predict(model, data, ev_idx)
        counts = np.zeros((len(ev_idx), 4, 3), np.int64)         # per file, class, (TP, FP, FN)
        scope = np.zeros((len(ev_idx), 4), bool)
        for n, i in enumerate(ev_idx):
            for k, c in enumerate(CLASSES):
                gt = evs[i][c]
                scope[n, k] = True if k < 2 else len(gt) > 0
                counts[n, k] = match_counts(decode(P[n, :, k]), gt)
        seg = np.stack([((P[..., k] > 0.5) & (Yev[..., k] > 0)).sum(1) for k in range(4)], 1), \
            np.stack([((P[..., k] > 0.5) & (Yev[..., k] == 0)).sum(1) for k in range(4)], 1), \
            np.stack([((P[..., k] <= 0.5) & (Yev[..., k] > 0)).sum(1) for k in range(4)], 1)
        np.savez_compressed(os.path.join(out_dir, f'anchor_seed{seed}.npz'), idx=ev_idx, patient=data.patient[ev_idx],
                            counts=counts, scope=scope, seg_tp=seg[0], seg_fp=seg[1], seg_fn=seg[2])
        msg = []
        for k, c in enumerate(CLASSES):
            tp, fp, fn = counts[scope[:, k], k].sum(0)
            stp, sfp, sfn = seg[0][scope[:, k], k].sum(), seg[1][scope[:, k], k].sum(), seg[2][scope[:, k], k].sum()
            msg.append('%s event F1 %.3f segment F1 %.3f' % (c, 2 * tp / max(2 * tp + fp + fn, 1), 2 * stp / max(2 * stp + sfp + sfn, 1)))
        print('seed %d [%.0fs] %s' % (seed, time.time() - t0, ' | '.join(msg)), flush=True)
    print('ANCHOR_DONE', 'TEST' if test_mode else 'VALIDATION', flush=True)


if __name__ == '__main__':
    main()
