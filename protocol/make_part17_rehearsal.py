"""Part 17 rehearsal summary -> constants (target VALIDATION patients only; decisions and outcomes both on the validation
file, so the decision statistics are optimistic). The rehearsal files carry keep rates 50, 30, 20 and 10.

Primary keep rate. The rule written BEFORE the rehearsal was read: the largest keep rate at which re-annotating detection
realized more than re-annotating findings in every (direction, seed). It selects 50; there detection's perfect-annotation
value (matched D*) was below findings' in every (direction, seed), so the matched credit named findings although detection
paid more for annotation (a learnability gap, as in Part 15). A positive control for the matched credit needs a state where
detection is the better step BOTH in matched D* (the value of correcting it at use time) and in realized annotation gain;
the primary rate is therefore the largest keep rate meeting both in every (direction, seed), chosen after the rehearsal
and disclosed. All four rates are run and every contrast is reported at each (dose-response readings).

  python make_part17_rehearsal.py <rehearsal_dir> <constants_out.json>"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import glob
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import part17_gate as GATE      # noqa: E402
import score_part17 as SC       # noqa: E402

RUN_SEEDS = {'mit2sv': [42, 123, 456, 789, 1234], 'sv2mit': [42, 123, 456, 789, 1234]}


def main():
    d, out = sys.argv[1], sys.argv[2]
    Z = {}
    for f in sorted(glob.glob(os.path.join(d, 'ecg17_*_seed*.npz'))):
        m = re.search(r'ecg17_(\w+?)_seed(\d+)\.npz', os.path.basename(f))
        z = dict(np.load(f)); Z[m.group(1), int(m.group(2)), 0] = (z, z)
    assert Z, 'no rehearsal files'
    SC.DIRS = tuple(sorted({k[0] for k in Z}))
    keeps = [int(k) for k in next(iter(Z.values()))[0]['keeps']]
    rule_a, rule_ab = [], []
    for keep in keeps:
        a = all(SC.corner(zo, 'seg', keep).mean() > SC.corner(zo, 'lab', keep).mean() for (zo, _) in Z.values())
        b = all(SC.corrected(zo, 'seg', keep).mean() > SC.corrected(zo, 'lab', keep).mean() for (zo, _) in Z.values())
        print('keep %d: detection realized more (annotation) in every (direction, seed): %s; detection D* larger (correction): %s' % (keep, a, b))
        if a:
            rule_a.append(keep)
        if a and b:
            rule_ab.append(keep)
    print('rule written before the rehearsal -> %s; primary (both criteria) -> %s' % (max(rule_a) if rule_a else None, max(rule_ab) if rule_ab else None))
    if not rule_ab:
        print('no keep rate gives a valid control; nothing written')
        return
    SC.KEEPS = tuple(keeps); SC.KEEP = max(rule_ab)
    rng = np.random.default_rng(17)
    est = SC.run_tests(Z, 4000, rng)
    for k, v in est.items():
        print('%s: %+.4f [%+.4f, %+.4f] p %.4f  per direction %s' % (k, v['T'], v['lo'], v['hi'], v['p'], {a: round(b, 4) for a, b in v['per_dir'].items()}))
    per_keep = {}
    for keep in keeps:
        per_keep[str(keep)] = {r: SC.S15.T_stat(SC.rows_for(Z, r, keep), 2000, rng) for r in SC.PER_KEEP}
        print('==== keep %d' % keep)
        for r, v in per_keep[str(keep)].items():
            print('  %-24s %+.4f [%+.4f, %+.4f]  per direction %s' % (r, v['T'], v['lo'], v['hi'], {a: round(b, 4) for a, b in v['per_dir'].items()}))
        for r, v in SC.decisions(Z, keep).items():
            print('  decision %-20s detection %.2f right(annotation) %.2f right(correction) %.2f' % (r, v['detection'], v['right_annotation'], v['right_correction']))
    h = GATE.part17_hash()
    json.dump(dict(run_seeds=RUN_SEEDS, keep=SC.KEEP, keeps=keeps, rule_before_rehearsal=max(rule_a) if rule_a else None,
                   valid_annotation=rule_a, valid_both=rule_ab, rehearsal=est, per_keep=per_keep,
                   decisions={str(k): SC.decisions(Z, k) for k in keeps},
                   rehearsal_seeds={dd: sorted({s for (a, s, g) in Z if a == dd}) for dd in SC.DIRS}, part17_hash=h,
                   n_records={dd: int(len(next(z for (a, s, g), (z, _) in Z.items() if a == dd)['y'])) for dd in SC.DIRS}),
              open(out, 'w'), indent=1, default=float)
    print('wrote', out, 'hash', h)


if __name__ == '__main__':
    main()
