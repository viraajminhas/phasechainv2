"""DEV probe (FIT + VAL only): is the recording diagnosis a function of the annotated per-unit finding labels?
Prints, per dataset, the diagnosis cross-tabulated against the SET of finding classes present in the recording,
and the accuracy of the best deterministic map set -> diagnosis (fit on FIT, applied to VAL).
usage: python probe_diag_from_find.py"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import os
import sys
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pv3.data import Data, FIT, VAL, IGN   # noqa: E402

for ds in ('sprsound', 'icbhi', 'circor'):
    d = Data(ds, 'audioset')
    find = d.find.cpu().numpy(); fv = d.find_valid.cpu().numpy(); diag = d.diag.cpu().numpy()
    key = [tuple(sorted(set(find[i][fv[i]].tolist()))) for i in range(d.N)]
    fit, val = d.idx(FIT), d.idx(VAL)
    tab = defaultdict(Counter)
    for i in fit:
        if diag[i] != IGN:
            tab[key[i]][int(diag[i])] += 1
    best = {k: c.most_common(1)[0][0] for k, c in tab.items()}
    maj = Counter(int(diag[i]) for i in fit if diag[i] != IGN).most_common(1)[0][0]
    print('=== %s  (n_find %d, n_diag %d)' % (ds, d.cfg['n_find'], d.cfg['n_diag']))
    for k, c in sorted(tab.items(), key=lambda kv: -sum(kv[1].values()))[:14]:
        print('  finding set %-22s n=%4d  diag counts %s' % (k, sum(c.values()), dict(sorted(c.items()))))
    for name, ix in (('FIT', fit), ('VAL', val)):
        ok = [best.get(key[i], maj) == diag[i] for i in ix if diag[i] != IGN]
        print('  set->diagnosis map accuracy on %s: %.3f (majority %.3f)' % (
            name, np.mean(ok), np.mean([diag[i] == maj for i in ix if diag[i] != IGN])))
