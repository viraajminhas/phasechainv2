"""Development view: baselines and label-free checks on FIT (out-of-fold) and VALIDATION only.
The test split is never read here.

usage: python run_dev.py <dataset> <backbone> [seed]
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pv3.data import Data, FIT, VAL          # noqa: E402
from pv3.outputs import Outputs              # noqa: E402
from pv3.metrics import auroc                # noqa: E402

STEPS = ['quality', 'segment', 'finding', 'diagnosis']


def main():
    ds, backbone = sys.argv[1], sys.argv[2]
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 42
    data = Data(ds, backbone)
    o = Outputs(data, seed)
    print(data.summary())
    for which, name in ((FIT, 'FIT (out-of-fold)'), (VAL, 'VALIDATION')):
        idx = data.idx(which)
        y = o.y[idx].cpu().numpy(); dfd = o.defd[idx].cpu().numpy()
        print('\n== %s  recordings %d, patients %d' % (name, len(idx), len(set(data.patient[idx]))))
        print('   step        n   errors | ' + ' '.join('%7s' % k for k in list(o.base) + list(o.free)))
        for k, st in enumerate(STEPS):
            m = dfd[:, k]
            row = []
            for src in (o.base, o.free):
                for nm, sc in src.items():
                    a = auroc(y[m, k], sc[idx][m, k].cpu().numpy())
                    row.append('   -   ' if a != a else '%7.3f' % a)
            print('   %-9s %4d  %5d  | %s' % (st, m.sum(), int((~y[m, k]).sum()), ' '.join(row)))
        it = torch.as_tensor(idx, device=data.dev)
        cv = data.find_valid[it].cpu().numpy(); cok = o.cyc_ok[it].cpu().numpy()[cv]
        row = ' '.join('%s %.3f' % (nm, auroc(cok, sc[it].cpu().numpy()[cv])) for nm, sc in o.base_cyc.items())
        print('   per-cycle finding: cycles %d, errors %d | %s' % (cv.sum(), int((~cok).sum()), row))
        sib = o.sib['has'][it].float().mean().item()
        print('   recordings with at least one sibling site in this split: %.2f' % sib)
        pc = o.period['contrast'][it].cpu().numpy(); pm = o.period['mismatch'][it].cpu().numpy()
        m2 = dfd[:, 1]
        print('   periodicity parts on step 2: contrast %.3f | period-mismatch %.3f'
              % (auroc(y[m2, 1], pc[m2]), auroc(y[m2, 1], pm[m2])))


if __name__ == '__main__':
    main()
