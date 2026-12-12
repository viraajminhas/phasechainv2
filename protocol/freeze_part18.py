"""Freeze Part 18: fill docs/prereg_part18.txt from the rehearsal constants and append it to docs/PREREGISTRATION.md with
the FROZEN stamp, the code hash, the constants sha256 and the artifact fingerprint (computed on the GPU box, passed in).

usage: python freeze_part18.py <constants.json> "<YYYY-MM-DD HH:MM>" "<+hhmm|-hhmm>" <artifact_fingerprint>
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import json
import re
import sys

import part18_gate as GATE
import score_part18 as SC


def main():
    cp, stamp, offset, afp = sys.argv[1:5]
    C = json.load(open(cp))
    P = 'docs/PREREGISTRATION.md'
    assert '# Part 18 (FROZEN' not in open(P, encoding='utf-8').read(), 'Part 18 is already frozen'
    d = open('docs/prereg_part18.txt', encoding='utf-8').read()
    assert C['part18_hash'] == GATE.part18_hash(), 'the rehearsal constants were produced by other code (%s)' % C['part18_hash']
    assert C['margins'] == dict(acc=SC.MARGIN_ACC, ll=SC.MARGIN_LL), 'margins in the constants differ from the scorer'
    r = C['rehearsal']
    pd = lambda v: ', '.join('%s %+.4f' % (a, b) for a, b in v['per_dir'].items())
    blk = ['## Rehearsal results (VALIDATION rows: %s windows per direction; seeds %s; seeds and patients resampled, crossed; every '
           'rehearsal file was produced by run_ecg18.py and its imports exactly as hashed below; the scorer\'s margins, test order and '
           'this text were completed after reading it)' % (C['n_records'], C['rehearsal_seeds'])]
    for k, keep, _dirs in SC.TESTS:
        blk.append('%s (keep %d, margin %.2f): %+.4f [%+.4f, %+.4f], one-sided p %.4f (%s)' % (k, keep, r[k]['margin'], r[k]['T'], r[k]['lo'], r[k]['hi'], r[k]['p'], pd(r[k])))
    for keep, Rk in C['per_keep'].items():
        blk.append('Keep %s readings: ' % keep + '; '.join('%s %+.4f [%+.4f, %+.4f] (%s)' % (k, v['T'], v['lo'], v['hi'], pd(v)) for k, v in Rk.items()) + '.')
    fill = {'{ORDER}': ', '.join(k for k, _, _ in SC.TESTS), '{MARGIN_ACC}': '%.2f' % SC.MARGIN_ACC, '{MARGIN_LL}': '%.2f' % SC.MARGIN_LL,
            '{REHEARSAL_BLOCK}': '\n'.join(blk), '{HASH}': GATE.part18_hash(), '{CONST_SHA}': GATE.sha256(cp), '{ARTIFACT_FP}': afp}
    for k, v in fill.items():
        assert k in d, k
        d = d.replace(k, v)
    left = re.findall(r'[{][A-Z0-9_]+[}]', d)
    assert not left, left
    d = d.replace('# Part 18 (DRAFT, not frozen):', '# Part 18 (FROZEN %s %s):' % (stamp, offset), 1)
    d = d.rstrip('\n') + '\n%s %s (local session): Part 18 FROZEN; p18_run.bat launched after this commit.\n' % (stamp, offset)
    open(P, 'a', encoding='utf-8').write('\n' + d)
    open('docs/prereg_part18.txt', 'w', encoding='utf-8').write(d)
    print('Part 18 frozen at %s %s; hash %s; constants %s; artifacts %s' % (stamp, offset, fill['{HASH}'], fill['{CONST_SHA}'], afp))


if __name__ == '__main__':
    main()
