"""Development probe (SPRSound FIT -> VALIDATION only): how much of the record label do the ANNOTATED unit boundaries
carry by themselves (no audio)? A multinomial LR on geometry features (unit count, mean/std/min/max duration, coverage,
first start, last end, mean gap) of the annotated units, of the energy detector's units, and of a learned segmenter's
units (optional .npz with s,e,m on VALIDATION), trained on FIT and read on VALIDATION. If the annotated geometry alone
predicts the label far above the others, part of the ceiling-analysis jump is label information the annotator drew in."""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import sys

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, r'C:\Projects\PhaseChainV3')
from pv3.data import Data, FIT, VAL, IGN      # noqa: E402


def geo(s, e, m, window):
    s, e, m = s.cpu().numpy(), e.cpu().numpy(), m.cpu().numpy().astype(bool)
    out = []
    for si, ei, mi in zip(s, e, m):
        a, b = si[mi], ei[mi]
        o = np.argsort(a); a, b = a[o], b[o]
        d = b - a
        if len(d) == 0:
            out.append([0, 0, 0, 0, 0, 0, window, 0, 0]); continue
        gaps = a[1:] - b[:-1] if len(a) > 1 else np.zeros(1)
        out.append([len(d), d.mean(), d.std(), d.min(), d.max(), d.sum() / window, a[0], b[-1], gaps.mean()])
    return np.array(out, float)


def main():
    data = Data('sprsound', 'audioset', device='cpu')
    fit, ev = data.idx(FIT), data.idx(VAL)
    y = data.diag.numpy()
    w = data.cfg['window']
    views = {'annotated': (data.gt_s, data.gt_e, data.gt_m), 'detector': (data.seg_s, data.seg_e, data.seg_m)}
    yf, ye = y[fit], y[ev]
    okf, oke = yf != IGN, ye != IGN
    print('majority %.3f (validation, %d labelled)' % ((ye[oke] == np.bincount(yf[okf]).argmax()).mean(), oke.sum()))
    for name, (s, e, m) in views.items():
        X = geo(s, e, m, w)
        sc = StandardScaler().fit(X[fit][okf])
        lr = LogisticRegression(C=1.0, max_iter=5000).fit(sc.transform(X[fit][okf]), yf[okf])
        acc = (lr.predict(sc.transform(X[ev][oke])) == ye[oke]).mean()
        print('%-10s geometry-only accuracy %.3f | mean unit count %.1f, empty %.3f' % (
            name, acc, X[ev][oke, 0].mean(), (X[ev][oke, 0] == 0).mean()), flush=True)
        if name == 'annotated':
            Xa = X
    if len(sys.argv) > 1:            # learned segmenter units on VALIDATION, scored by the annotated-trained geometry LR
        z = np.load(sys.argv[1])
        Xl = geo(torch.as_tensor(z['s']), torch.as_tensor(z['e']), torch.as_tensor(z['m']), w)
        sc = StandardScaler().fit(Xa[fit][okf])
        lr = LogisticRegression(C=1.0, max_iter=5000).fit(sc.transform(Xa[fit][okf]), yf[okf])
        print('learned units, annotated-trained geometry LR: %.3f' % (lr.predict(sc.transform(Xl[oke])) == ye[oke]).mean())
    print('PROBE_DONE')


if __name__ == '__main__':
    main()
