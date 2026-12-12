"""Part 23 rehearsal: the net-benefit analysis on the development rows only (recalibration and safe choice fitted on one
hash-half of the development patients, evaluated on the other, both ways); no outcome file is opened.
  python make_part23_rehearsal.py <constants_out.json>"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import part23_gate as GATE      # noqa: E402
import score_part23 as SC       # noqa: E402


def main():
    out = sys.argv[1]
    if os.environ.get('PV3_TEST') == '1':
        raise SystemExit('the rehearsal never reads outcome rows; unset PV3_TEST')
    manifest = GATE.manifests()
    Z = {}
    for part, sub, d in SC.DIRS:
        files = SC.load_dir(part, sub, d, manifest, need_out=False)
        Z[d] = []
        for s, zd, _ in files:
            S, pat, yb, flag = SC.file_scores(None, zd, rehearsal=True)
            Z[d].append((s, S, pat, yb, flag))
    rng = np.random.default_rng(23)
    res, readings, counts = SC.analyze(Z, 4000, rng)
    pd = lambda v: ' '.join('%s %+.3f' % (a, b) for a, b in v.items())
    for k in SC.TESTS:
        v = res[k]
        print('%s (margin %.2f): %+.4f [%+.4f, %+.4f] p %.4f  per direction %s' % (k, v['margin'], v['T'], v['lo'], v['hi'], v['p'], pd(v['per_dir'])))
    for t in SC.THRESH:
        print('==== threshold %g' % t)
        for m in SC.METHODS:
            r = readings['nb_%s_%g' % (m, t)]
            print('  NB %-8s %+.4f [%+.4f, %+.4f]  %s' % (m, r['T'], r['lo'], r['hi'], pd(r['per_dir'])))
        for key in ('recal_gain', 'matched_minus_sq', 'matr_minus_sqr', 'e2e_minus_matched', 'credit_textbook', 'credit_matched', 'credit_annotrained'):
            r = readings['%s_%g' % (key, t)]
            print('  %-20s %+.4f [%+.4f, %+.4f]  %s' % (key, r['T'], r['lo'], r['hi'], pd(r['per_dir'])))
    print('counts', json.dumps(counts))
    h = GATE.part23_hash()
    json.dump(dict(directions=[d for _, _, d in SC.DIRS], seeds=list(SC.SEEDS), thresholds=list(SC.THRESH), t_primary=SC.T_PRIMARY, t_second=SC.T_SECOND,
                   margin_n3=SC.MARGIN_N3, order=list(SC.TESTS), rehearsal=res, readings=readings, counts=counts, part23_hash=h),
              open(out, 'w'), indent=1, default=float)
    print('wrote', out, 'hash', h)


if __name__ == '__main__':
    main()
