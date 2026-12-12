"""DEV probe (TRAIN labels only): full breath-cycle units for HF_Lung. cycle_k = [I_k.start, end_k], end_k = the next
inhalation's start if it begins within CAP s after I_k ends, else the end of the exhalation joined to I_k (start >=
I_k.end - 0.1 and <= I_k.end + 0.5) or I_k's end. Event assignment: overlap >= min(0.1 s, half the event). Compares the
share of adventitious events in no unit, files whose unit findings do not reproduce the record label, unit durations.
usage (desktop): python probe_hf_cycles.py"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import build_hflung as B   # noqa: E402

D = os.path.join(B.HF, 'train')
for CAP in (2.0, 3.0, 4.0):
    n_adv = un = mism = files = 0; durs = []
    for f in sorted(os.listdir(D)):
        if not f.endswith('_label.txt'):
            continue
        ev = B.parse(os.path.join(D, f)); files += 1
        inh = sorted((s, e) for t, s, e in ev if t == 'I'); exh = sorted((s, e) for t, s, e in ev if t == 'E')
        units = []
        for k, (s, e) in enumerate(inh):
            nxt = inh[k + 1][0] if k + 1 < len(inh) else None
            if nxt is not None and nxt - e <= CAP:
                end = nxt
            else:
                j = [x for x in exh if e - 0.1 <= x[0] <= e + 0.5]
                end = j[0][1] if j else e
            units.append((s, max(end, e)))
        durs += [b - a for a, b in units]
        adv = [(t, s, e) for t, s, e in ev if t == 'D' or t in B.CAS]
        n_adv += len(adv)
        fs = []
        for us, ue in units:
            hit = lambda kinds: any(t in kinds and min(ue, e) - max(us, s) >= min(0.1, 0.5 * (e - s)) for t, s, e in adv)
            c, w = hit(('D',)), hit(B.CAS)
            fs.append(3 if c and w else 1 if c else 2 if w else 0)
        un += sum(not any(min(ue, e) - max(us, s) >= min(0.1, 0.5 * (e - s)) for us, ue in units) for t, s, e in adv)
        _, _, d = B.units_and_findings(ev)
        c = any(x in (2, 3) for x in fs); w = any(x in (1, 3) for x in fs)
        mism += (3 if c and w else 1 if c else 2 if w else 0) != d
    print('CAP %.1f s: adventitious events in no unit %.3f | files not reproduced %.3f | unit duration median %.2f s, p95 %.2f s'
          % (CAP, un / n_adv, mism / files, np.median(durs), np.percentile(durs, 95)))
