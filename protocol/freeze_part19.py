"""Freeze Part 19: fill docs/prereg_part19.txt from the rehearsal constants and append it to docs/PREREGISTRATION.md with
the FROZEN stamp, the code hash, the constants sha256 and the artifact fingerprint (the five annotation files, computed here).

usage: python freeze_part19.py <constants.json> "<YYYY-MM-DD HH:MM>" "<+hhmm|-hhmm>"
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import json
import re
import sys

import part19_gate as GATE
import score_part19 as SC


def main():
    cp, stamp, offset = sys.argv[1:4]
    C = json.load(open(cp))
    P = 'docs/PREREGISTRATION.md'
    assert '# Part 19 (FROZEN' not in open(P, encoding='utf-8').read(), 'Part 19 is already frozen'
    d = open('docs/prereg_part19.txt', encoding='utf-8').read()
    assert C['part19_hash'] == GATE.part19_hash(), 'the rehearsal constants were produced by other code (%s)' % C['part19_hash']
    assert C['tolerances'] == dict(ls=SC.DELTA_LS, own=SC.DELTA_OWN, perf=SC.DELTA_PERF, gamma=SC.GAMMA), 'tolerances in the constants differ from the scorer'
    assert C['order'] == list(SC.TESTS), 'test order in the constants differs from the scorer'
    r, lv = C['rehearsal'], C['levels']
    pd = lambda v: ', '.join('%s %+.4f' % (a, b) for a, b in v.items())
    blk = ['## Rehearsal results (VALIDATION rows per population: %s; VALIDATION patients: %s; seeds %s; seeds and patients '
           'resampled, crossed, 4,000 replicates; every rehearsal file was produced by run_p19.py exactly as hashed below; the '
           'tolerances, the test order and this text were completed after reading it)' % (C['n_records'], C['n_patients'], C['rehearsal_seeds'])]
    for k in SC.TESTS:
        blk.append('%s (tolerance %.2f): %+.4f [%+.4f, %+.4f], one-sided p %.4f (%s)' % (k, r[k]['margin'], r[k]['T'], r[k]['lo'], r[k]['hi'], r[k]['p'], pd(r[k]['per_pop'])))
    for q, name in (('ll', 'Log-loss (the paper consumer)'), ('ls', 'Least squares'), ('ac', 'Accuracy')):
        R = C['readings'][q]
        for key in ('r_own', 'r_perf', 'gm', 'dstar'):
            blk.append('%s, %s by level: ' % (name, key) + '; '.join('lambda %.2f: %+.3f [%+.3f, %+.3f] (%s)' % (lv[k], v['T'], v['lo'], v['hi'], pd(v['per_pop']))
                                                                      for k, v in enumerate(R[key])) + '.')
        blk.append('%s, slopes, intercepts, errors: ' % name + '; '.join('%s %+.4f [%+.4f, %+.4f] (%s)' % (key, R[key]['T'], R[key]['lo'], R[key]['hi'], pd(R[key]['per_pop']))
                                                                     for key in ('slope_own', 'icpt_own', 'slope_perf', 'icpt_perf', 'err_own', 'err_perf', 'err_gm', 'viol')) + '.')
    for pp, e in C['extra'].items():
        blk.append('%s: realized reliability by level %s; coefficient-norm ratio f0/fj (logistic) %s, (least squares) %s.' % (
            pp, ' '.join('%.3f' % v for v in e['lam_hat']), ' '.join('%.2f' % v for v in e['coef_ratio']), ' '.join('%.2f' % v for v in e['coef_ratio_ls'])))
    fill = {'{ORDER}': ', '.join(SC.TESTS), '{DELTA_LS}': '%.2f' % SC.DELTA_LS, '{DELTA_OWN}': '%.2f' % SC.DELTA_OWN, '{DELTA_PERF}': '%.2f' % SC.DELTA_PERF,
            '{GAMMA}': '%.2f' % SC.GAMMA, '{REHEARSAL_BLOCK}': '\n'.join(blk), '{HASH}': GATE.part19_hash(), '{CONST_SHA}': GATE.sha256(cp),
            '{ARTIFACT_FP}': GATE.artifact_fingerprint()}
    for k, v in fill.items():
        assert k in d, k
        d = d.replace(k, v)
    left = re.findall(r'[{][A-Z0-9_]+[}]', d)
    assert not left, left
    d = d.replace('# Part 19 (DRAFT, not frozen):', '# Part 19 (FROZEN %s %s):' % (stamp, offset), 1)
    d = d.rstrip('\n') + '\n%s %s (local session): Part 19 FROZEN; p19_run.sh launched after this commit.\n' % (stamp, offset)
    open(P, 'a', encoding='utf-8').write('\n' + d)
    open('docs/prereg_part19.txt', 'w', encoding='utf-8').write(d)
    print('Part 19 frozen at %s %s; hash %s; constants %s; artifacts %s' % (stamp, offset, fill['{HASH}'], fill['{CONST_SHA}'], fill['{ARTIFACT_FP}']))


if __name__ == '__main__':
    main()
