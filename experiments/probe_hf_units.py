"""DEV probe (TRAIN labels only): how often HF_Lung events fall outside the unit definition of build_hflung.py.
Counts adventitious events (D and CAS) not assigned to any unit, short events (< 0.1 s), exhalations that start before
their inhalation ends (overlap), and the alternatives: overlap >= min(0.1, 0.5 x event duration) and joining an
exhalation that starts >= I.end - 0.1.  usage (desktop): python probe_hf_units.py"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import build_hflung as B   # noqa: E402

D = os.path.join(B.HF, 'train')
tot = dict(adv=0, adv_short=0, adv_unassigned=0, adv_unassigned_alt=0, inh=0, exh_join=0, exh_join_alt=0, exh_overlap_start=0,
           files_finding_mismatch=0, files_finding_mismatch_alt=0, files=0)


def assign(units, adv, rule):
    out = []
    for t, s, e in adv:
        need = 0.1 if rule == 'cur' else min(0.1, 0.5 * (e - s))
        out.append(any(min(ue, e) - max(us, s) >= need for us, ue in units))
    return out


for f in sorted(os.listdir(D)):
    if not f.endswith('_label.txt'):
        continue
    ev = B.parse(os.path.join(D, f)); tot['files'] += 1
    inh = sorted((s, e) for t, s, e in ev if t == 'I'); exh = sorted((s, e) for t, s, e in ev if t == 'E')
    tot['inh'] += len(inh)
    u_cur, u_alt = [], []
    for s, e in inh:
        n1 = [x for x in exh if e - 1e-6 <= x[0] <= e + B.JOIN_GAP]
        n2 = [x for x in exh if e - 0.1 <= x[0] <= e + B.JOIN_GAP]
        tot['exh_join'] += bool(n1); tot['exh_join_alt'] += bool(n2)
        tot['exh_overlap_start'] += any(e - 0.1 <= x[0] < e - 1e-6 for x in exh)
        u_cur.append((s, n1[0][1] if n1 else e)); u_alt.append((s, n2[0][1] if n2 else e))
    adv = [(t, s, e) for t, s, e in ev if t == 'D' or t in B.CAS]
    tot['adv'] += len(adv); tot['adv_short'] += sum(e - s < 0.1 for _, s, e in adv)
    a1 = assign(u_cur, adv, 'cur'); a2 = assign(u_alt, adv, 'alt')
    tot['adv_unassigned'] += sum(not x for x in a1); tot['adv_unassigned_alt'] += sum(not x for x in a2)
    _, f1, d = B.units_and_findings(ev)
    # file-level: does the set of unit findings reproduce the record label?
    def lab(fs):
        c = any(x in (2, 3) for x in fs); w = any(x in (1, 3) for x in fs)
        return 3 if c and w else 1 if c else 2 if w else 0
    tot['files_finding_mismatch'] += lab(f1) != d
    finds_alt = []
    for us, ue in u_alt:
        hit = lambda kinds: any(t in kinds and min(ue, e) - max(us, s) >= min(0.1, 0.5 * (e - s)) for t, s, e in adv)
        c, w = hit(('D',)), hit(B.CAS)
        finds_alt.append(3 if c and w else 1 if c else 2 if w else 0)
    tot['files_finding_mismatch_alt'] += lab(finds_alt) != d
for k, v in tot.items():
    print('%-28s %d' % (k, v))
print('share of adventitious events in no unit: current %.3f, alternative %.3f' % (tot['adv_unassigned'] / tot['adv'], tot['adv_unassigned_alt'] / tot['adv']))
print('share of files whose unit findings do not reproduce the record label: current %.3f, alternative %.3f' % (
    tot['files_finding_mismatch'] / tot['files'], tot['files_finding_mismatch_alt'] / tot['files']))
