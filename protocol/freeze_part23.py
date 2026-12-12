"""Freeze Part 23: fill docs/prereg_part23.txt from the rehearsal constants and append it to docs/PREREGISTRATION.md with
the FROZEN stamp, the code hash, the constants sha256 and the artifact fingerprint (the one-read manifests of Parts 15 and 20).

usage: python freeze_part23.py <constants.json> "<YYYY-MM-DD HH:MM>" "<+hhmm|-hhmm>"
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import json
import re
import sys

import part23_gate as GATE
import score_part23 as SC


def main():
    cp, stamp, offset = sys.argv[1:4]
    C = json.load(open(cp))
    P = 'docs/PREREGISTRATION.md'
    assert '# Part 23 (FROZEN' not in open(P, encoding='utf-8').read(), 'Part 23 is already frozen'
    d = open('docs/prereg_part23.txt', encoding='utf-8').read()
    assert C['part23_hash'] == GATE.part23_hash(), 'the rehearsal constants were produced by other code (%s)' % C['part23_hash']
    assert float(C['t_primary']) == SC.T_PRIMARY and float(C['t_second']) == SC.T_SECOND and float(C['margin_n3']) == SC.MARGIN_N3, 'constants differ from the scorer'
    assert C['order'] == list(SC.TESTS), 'test order in the constants differs from the scorer'
    r = C['rehearsal']
    pd = lambda v: ', '.join('%s %+.4f' % (a, b) for a, b in v.items())
    blk = ['## Rehearsal results (development rows only, evaluated out-of-half; directions %s; seeds %s; patients and seeds resampled, crossed, '
           '4,000 replicates; every file was produced by the frozen Parts 15 and 20 and checked against their manifests; the thresholds, the '
           'margin, the order and this text were completed after reading it)' % (C['directions'], C['seeds'])]
    for k in SC.TESTS:
        blk.append('%s (margin %.2f): %+.4f [%+.4f, %+.4f], one-sided p %.4f (%s)' % (k, r[k]['margin'], r[k]['T'], r[k]['lo'], r[k]['hi'], r[k]['p'], pd(r[k]['per_dir'])))
    R = C['readings']
    for t in C['thresholds']:
        blk.append('Threshold %g, net benefit by method (pooled [interval]; per direction): ' % t + '; '.join(
            '%s %+.4f [%+.4f, %+.4f] (%s)' % (m, R['nb_%s_%g' % (m, t)]['T'], R['nb_%s_%g' % (m, t)]['lo'], R['nb_%s_%g' % (m, t)]['hi'], pd(R['nb_%s_%g' % (m, t)]['per_dir'])) for m in SC.METHODS))
        blk.append('Threshold %g, contrasts: ' % t + '; '.join('%s %+.4f [%+.4f, %+.4f] (%s)' % (key, R['%s_%g' % (key, t)]['T'], R['%s_%g' % (key, t)]['lo'], R['%s_%g' % (key, t)]['hi'], pd(R['%s_%g' % (key, t)]['per_dir']))
                                                               for key in ('recal_gain', 'matched_minus_sq', 'matr_minus_sqr', 'e2e_minus_matched', 'credit_textbook', 'credit_matched', 'credit_annotrained')))
    blk.append('Counts (development patients, prevalence of abnormal windows, share of files where the safe rule kept the matched consumer): %s' % json.dumps(C['counts']))
    fill = {'{ORDER}': ', '.join(SC.TESTS), '{T_PRIMARY}': '%g' % SC.T_PRIMARY, '{T_SECOND}': '%g' % SC.T_SECOND, '{MARGIN_N3}': '%.2f' % SC.MARGIN_N3,
            '{REHEARSAL_BLOCK}': '\n'.join(blk), '{HASH}': GATE.part23_hash(), '{CONST_SHA}': GATE.sha256(cp), '{ARTIFACT_FP}': GATE.artifact_fingerprint()}
    for k, v in fill.items():
        assert k in d, k
        d = d.replace(k, v)
    left = re.findall(r'[{][A-Z0-9_]+[}]', d)
    assert not left, left
    d = d.replace('# Part 23 (DRAFT, not frozen):', '# Part 23 (FROZEN %s %s):' % (stamp, offset), 1)
    d = d.rstrip('\n') + '\n%s %s (local session): Part 23 FROZEN; p23_score.sh launched after this commit.\n' % (stamp, offset)
    open(P, 'a', encoding='utf-8').write('\n' + d)
    open('docs/prereg_part23.txt', 'w', encoding='utf-8').write(d)
    print('Part 23 frozen at %s %s; hash %s; constants %s; artifacts %s' % (stamp, offset, fill['{HASH}'], fill['{CONST_SHA}'], fill['{ARTIFACT_FP}']))


if __name__ == '__main__':
    main()
