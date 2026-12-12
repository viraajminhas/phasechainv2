"""Train cross-fitted classifiers and dump outputs. Reports ONLY fit (out-of-fold) and
validation metrics: the test split stays blinded until the pre-registered unblinding run.

usage: python run_clf.py <dataset> <backbone> <seed> [<seed> ...]
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pv3.data import Data, ROOT, FIT, VAL, IGN, FIND_TAU   # noqa: E402
from pv3 import clf                                         # noqa: E402

OUT = os.path.join(ROOT, 'out')


def dev_metrics(data: Data, z, which):
    idx = data.idx(which)
    it = torch.as_tensor(idx, device=data.dev)
    q = torch.as_tensor(z['q'][idx], device=data.dev); f = torch.as_tensor(z['f'][idx], device=data.dev)
    d = torch.as_tensor(z['d'][idx], device=data.dev)
    valid = data.find_valid[it]; tgt = data.find[it]; pred = f.argmax(-1)
    corr = (pred == tgt) & valid
    acc = corr.sum().item() / max(valid.sum().item(), 1)
    normal = valid & (tgt == 0); abn = valid & (tgt != 0)
    sp = (corr & normal).sum().item() / max(normal.sum().item(), 1)
    se = (corr & abn).sum().item() / max(abn.sum().item(), 1)
    dd = data.diag[it] != IGN
    dacc = ((d.argmax(-1) == data.diag[it]) & dd).sum().item() / max(dd.sum().item(), 1)
    qacc = (q.argmax(-1) == data.qual[it]).float().mean().item()
    nv = valid.sum(1)
    y3 = (corr.sum(1).float() / nv.clamp(min=1) >= FIND_TAU)[nv > 0].float().mean().item()
    y2 = data.y2[it][data.y2_def[it]].float().mean().item()
    return dict(n=len(idx), cycles=int(valid.sum()), find_acc=acc, se=se, sp=sp, score=(se + sp) / 2,
                diag_acc=dacc, qual_acc=qacc, step_ok=dict(s1=qacc, s2=y2, s3=y3, s4=dacc))


def main():
    ds, backbone = sys.argv[1], sys.argv[2]
    seeds = [int(s) for s in sys.argv[3:]] or [42]
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    data = Data(ds, backbone)
    print(data.summary(), ' [%.0fs]' % (time.time() - t0), flush=True)

    ep_path = os.path.join(OUT, f'estar_{ds}_{backbone}.json')
    if os.path.exists(ep_path):
        sel = json.load(open(ep_path))
    else:
        t0 = time.time()
        sel = clf.select_epoch(data, seed=42)
        json.dump(sel, open(ep_path, 'w'), indent=1)
        print('epoch selection by 5-fold CV inside fit: E* = %d  [%.0fs]' % (sel['e_star'], time.time() - t0), flush=True)
        print('  mean OOF loss by epoch:', ' '.join('%.3f' % x for x in sel['oof_loss_by_epoch']), flush=True)
    for seed in seeds:
        t0 = time.time()
        path = clf.run_seed(data, seed, sel['e_star'], OUT)
        z = np.load(path)
        m_fit, m_val = dev_metrics(data, z, FIT), dev_metrics(data, z, VAL)
        fmt = lambda m: ('n=%d cyc=%d | find acc %.3f Se %.3f Sp %.3f score %.3f | diag %.3f | qual %.3f | '
                         'step-ok s1 %.2f s2 %.2f s3 %.2f s4 %.2f'
                         % (m['n'], m['cycles'], m['find_acc'], m['se'], m['sp'], m['score'], m['diag_acc'],
                            m['qual_acc'], m['step_ok']['s1'], m['step_ok']['s2'], m['step_ok']['s3'], m['step_ok']['s4']))
        print('seed %d  E*=%d  [%.0fs]' % (seed, sel['e_star'], time.time() - t0), flush=True)
        print('   fit (out-of-fold):', fmt(m_fit), flush=True)
        print('   validation       :', fmt(m_val), flush=True)
    print('CLF_DONE', ds, backbone, flush=True)


if __name__ == '__main__':
    main()
