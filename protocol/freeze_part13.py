"""Freeze Part 13: fill docs/prereg_part13.txt from the rehearsal constants and append it to docs/PREREGISTRATION.md with
the FROZEN stamp, the code hash, the constants sha256 and the artifact fingerprint (computed on the GPU box, passed in).

usage: python freeze_part13.py <constants.json> "<YYYY-MM-DD HH:MM>" "<+hhmm|-hhmm>" <artifact_fingerprint>
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import json
import re
import sys

import part13_gate as GATE
import score_part13 as SC


def main():
    cp, stamp, offset, afp = sys.argv[1:5]
    C = json.load(open(cp))
    P = 'docs/PREREGISTRATION.md'
    assert '# Part 13 (FROZEN' not in open(P, encoding='utf-8').read(), 'Part 13 is already frozen'
    d = open('docs/prereg_part13.txt', encoding='utf-8').read()
    assert C['part13_hash'] == GATE.part13_hash(), 'the rehearsal was produced by other code (%s)' % C['part13_hash']
    r, R = C['rehearsal'], C['readings']
    pd = lambda v: ', '.join('%s %+.4f' % (a, b) for a, b in v['per_dir'].items())
    blk = ['## Rehearsal results (ICBHI validation rows: %s labelled recordings per direction; seeds %s; seeds and patients '
           'resampled, crossed; decisions and outcomes both on the validation file, so decision statistics are optimistic; '
           'every rehearsal file was produced by run_mca.py and its imports exactly as hashed below; the scorer\'s test order '
           'and this text were completed after reading it)' % (C['n_records'], C['rehearsal_seeds'])]
    for k, side, margin in SC.TESTS:
        blk.append('%s: %+.4f [%+.4f, %+.4f], one-sided p %.4f (margin %.2f; %s)' % (k, r[k]['T'], r[k]['lo'], r[k]['hi'], r[k]['p'], margin, pd(r[k])))
    blk.append('Readings: ' + '; '.join('%s %+.4f [%+.4f, %+.4f] (%s)' % (k, v['T'], v['lo'], v['hi'], pd(v)) for k, v in R.items()) + '.')
    blk.append('Decisions (share naming findings / share naming the better corner): ' +
               '; '.join('%s %.2f / %.2f' % (k, v['findings'], v['right']) for k, v in C['decisions'].items()) + '.')
    blk.append('Pilot rows (boundaries, findings) per direction %s; constant pilot refits %s.' % (C['pilot_rows'], C['constant_pilot_refits']))
    fill = {'{ORDER}': ', '.join(k for k, _, _ in SC.TESTS), '{REHEARSAL_BLOCK}':'\n'.join(blk), '{HASH}': GATE.part13_hash(), '{CONST_SHA}': GATE.sha256(cp), '{ARTIFACT_FP}': afp}
    for k, v in fill.items():
        assert k in d, k
        d = d.replace(k, v)
    left = re.findall(r'[{][A-Z0-9_]+[}]', d)
    assert not left, left
    d = d.replace('# Part 13 (DRAFT, not frozen):', '# Part 13 (FROZEN %s %s):' % (stamp, offset), 1)
    d = d.rstrip('\n') + '\n%s %s (local session): Part 13 FROZEN; p13_run.bat launched after this commit.\n' % (stamp, offset)
    open(P, 'a', encoding='utf-8').write('\n' + d)
    open('docs/prereg_part13.txt', 'w', encoding='utf-8').write(d)
    print('Part 13 frozen at %s %s; hash %s; constants %s; artifacts %s' % (stamp, offset, fill['{HASH}'], fill['{CONST_SHA}'], afp))


if __name__ == '__main__':
    main()
