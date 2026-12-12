"""Development probe (SPRSound FIT -> VALIDATION only): does the value of SEGMENTATION annotation depend on the consumer?
One learned segmenter (pv3.lseg, joint=False) trained on a fraction of FIT patients; its units are fed to (a) the
status-quo heads (trained on annotated cycles, Part 4 'sq'), (b) heads retrained on detector cycles (Part 4 'det'), and
the record-label accuracy is read on VALIDATION; plus the same heads on annotated cycles (oracle) and detector cycles."""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import sys

import numpy as np
import torch

sys.path.insert(0, r'C:\Projects\PhaseChainV3')
from pv3.data import Data, ROOT, FIT, VAL, IGN      # noqa: E402
from pv3 import lseg as L                           # noqa: E402
from pv3 import edt as E                            # noqa: E402
from pv3 import repair as R                         # noqa: E402

FRACS = (0.0625, 0.125, 0.25, 0.5, 1.0)


@torch.no_grad()
def diag_on(data, clf, it, s, e, m):
    out = []
    for i in range(0, len(it), 64):
        sl = slice(i, i + 64)
        q, f, d, *_ = R.execute(clf, data, it[sl], s[sl], e[sl], m[sl])
        out += d.argmax(-1).cpu().tolist()
    return np.array(out)


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 42
    torch.backends.cudnn.deterministic = True
    data = Data('sprsound', 'audioset')
    fit, ev = data.idx(FIT), data.idx(VAL)
    it = torch.as_tensor(ev, device=data.dev)
    y = data.diag[it].cpu().numpy(); ok = y != IGN
    rng = np.random.default_rng(7001 + seed)
    pats = np.array(sorted(set(data.patient[fit].tolist()))); rng.shuffle(pats)
    heads = {v: E.load_variant(data, ROOT, seed, v) for v in ('sq', 'det')}
    acc = lambda p: (p[ok] == y[ok]).mean()
    for v, clf in heads.items():
        a_det = acc(diag_on(data, clf, it, data.seg_s[it], data.seg_e[it], data.seg_m[it]))
        a_orc = acc(diag_on(data, clf, it, data.gt_s[it], data.gt_e[it], data.gt_m[it]))
        print('%s heads: detector cycles %.3f | annotated cycles %.3f' % (v, a_det, a_orc), flush=True)
    for f in FRACS:
        keep = set(pats[:max(1, int(np.ceil(f * len(pats))))].tolist())
        tr = np.array([i for i in fit if data.patient[i] in keep])
        S = L.train_tagger(data, tr, seed * 100 + 10 + 9)
        s, e, m = L.decode(L.predict_probs(S, data, ev), data)
        row = ['frac %.4f (%4d rec)' % (f, len(tr))]
        for v, clf in heads.items():
            row.append('%s %.3f' % (v, acc(diag_on(data, clf, it, s, e, m))))
        print('  learned segmenter ' + ' | '.join(row), flush=True)
    print('PROBE_DONE', flush=True)


if __name__ == '__main__':
    main()
