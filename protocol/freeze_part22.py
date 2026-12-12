"""Freeze Part 22: fill docs/prereg_part22.txt from the rehearsal constants and append it to docs/PREREGISTRATION.md with
the FROZEN stamp, the code hash, the constants sha256 and the artifact fingerprint (the five annotation files).

usage: python freeze_part22.py <constants.json> "<YYYY-MM-DD HH:MM>" "<+hhmm|-hhmm>"
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import json
import re
import sys

import numpy as np

import part22_gate as GATE
import score_part22 as SC


def main():
    cp, stamp, offset = sys.argv[1:4]
    C = json.load(open(cp))
    P = 'docs/PREREGISTRATION.md'
    assert '# Part 22 (FROZEN' not in open(P, encoding='utf-8').read(), 'Part 22 is already frozen'
    d = open('docs/prereg_part22.txt', encoding='utf-8').read()
    assert C['part22_hash'] == GATE.part22_hash(), 'the rehearsal constants were produced by other code (%s)' % C['part22_hash']
    assert C['margins'] == dict(j1=SC.MARGIN_J1, j2=SC.MARGIN_J2, delta=SC.DELTA, d_floor=SC.D_FLOOR), 'margins in the constants differ from the scorer'
    assert C['order'] == list(SC.TESTS), 'test order in the constants differs from the scorer'
    r, lv, cs, qs = C['rehearsal'], C['levels'], C['cs'], C['qs']
    pd = lambda v: ', '.join('%s %+.4f' % (a, b) for a, b in v.items())
    row = lambda v: ' '.join('%+.3f' % x for x in v)
    blk = ['## Rehearsal results (VALIDATION rows per population: %s; VALIDATION patients: %s; seeds %s; seeds and patients '
           'resampled, crossed, 4,000 replicates; every rehearsal file was produced by run_p22.py exactly as hashed below; the '
           'margins, the test order and this text were completed after reading it)' % (C['n_records'], C['n_patients'], C['rehearsal_seeds'])]
    for k in SC.TESTS:
        blk.append('%s (margin %.2f): %+.4f [%+.4f, %+.4f], one-sided p %.4f (%s)' % (k, r[k]['margin'], r[k]['T'], r[k]['lo'], r[k]['hi'], r[k]['p'], pd(r[k]['per_pop'])))
    R = C['readings']
    blk.append('Arm A (log-loss), C grid %s; rows lambda %s:' % (cs, lv))
    for key in ('r_own', 'r_perf', 'dstar'):
        T = np.array(R['A_ll'][key]['T'])
        blk.append('  %s by level: %s' % (key, '; '.join('lambda %.2f: %s' % (lv[k], row(T[k])) for k in range(len(lv)))))
    blk.append('  violation share by C: %s' % row(R['A_ll']['viol']['T']))
    for q, name in (('B_ll', 'Arm B (log-loss, the paper consumer)'), ('B_ls', 'Arm B (least squares, the apparatus control)'), ('B_ac', 'Arm B (accuracy)')):
        blk.append('%s, q grid %s:' % (name, qs))
        for key in ('r_own', 'r_perf', 'gm'):
            T = np.array(R[q][key]['T'])
            blk.append('  %s by level: %s' % (key, '; '.join('lambda %.2f: %s' % (lv[k], row(T[k])) for k in range(len(lv)))))
        for key in ('err_own', 'err_perf', 'err_gm', 'slope_own', 'slope_perf', 'wslope_own', 'wslope_perf'):
            v = R[q][key]
            blk.append('  %s by q: %s [lo %s; hi %s] (%s)' % (key, row(v['T']), row(v['lo']), row(v['hi']),
                                                              '; '.join('%s %s' % (pp, row(x)) for pp, x in v['per_pop'].items())))
    for pp, e in C['extra'].items():
        blk.append('%s: realized reliability by level %s; flip share by q %s.' % (pp, row(e['B_lam_hat']), row(e['B_flip_share'])))
    fill = {'{ORDER}': ', '.join(SC.TESTS), '{MARGIN_J1}': '%.2f' % SC.MARGIN_J1, '{MARGIN_J2}': '%.2f' % SC.MARGIN_J2, '{DELTA}': '%.2f' % SC.DELTA, '{D_FLOOR}': '%.2f' % SC.D_FLOOR,
            '{REHEARSAL_BLOCK}': '\n'.join(blk), '{HASH}': GATE.part22_hash(), '{CONST_SHA}': GATE.sha256(cp), '{ARTIFACT_FP}': GATE.artifact_fingerprint()}
    for k, v in fill.items():
        assert k in d, k
        d = d.replace(k, v)
    left = re.findall(r'[{][A-Z0-9_]+[}]', d)
    assert not left, left
    d = d.replace('# Part 22 (DRAFT, not frozen):', '# Part 22 (FROZEN %s %s):' % (stamp, offset), 1)
    d = d.rstrip('\n') + '\n%s %s (local session): Part 22 FROZEN; p22_run.sh launched after this commit.\n' % (stamp, offset)
    open(P, 'a', encoding='utf-8').write('\n' + d)
    open('docs/prereg_part22.txt', 'w', encoding='utf-8').write(d)
    print('Part 22 frozen at %s %s; hash %s; constants %s; artifacts %s' % (stamp, offset, fill['{HASH}'], fill['{CONST_SHA}'], fill['{ARTIFACT_FP}']))


if __name__ == '__main__':
    main()
