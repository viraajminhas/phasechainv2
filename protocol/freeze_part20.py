"""Freeze Part 20: fill docs/prereg_part20.txt from the rehearsal constants and append it to docs/PREREGISTRATION.md with
the FROZEN stamp, the code hash, the constants sha256 and the artifact fingerprint (computed on the GPU box, passed in).

usage: python freeze_part20.py <constants.json> "<YYYY-MM-DD HH:MM>" "<+hhmm|-hhmm>" <artifact_fingerprint>
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import json
import re
import sys

import part20_gate as GATE
import score_part20 as SC


def main():
    cp, stamp, offset, afp = sys.argv[1:5]
    C = json.load(open(cp))
    P = 'docs/PREREGISTRATION.md'
    assert '# Part 20 (FROZEN' not in open(P, encoding='utf-8').read(), 'Part 20 is already frozen'
    d = open('docs/prereg_part20.txt', encoding='utf-8').read()
    assert C['part20_hash'] == GATE.part20_hash(), 'the rehearsal was produced by other code (%s)' % C['part20_hash']
    r, R = C['rehearsal'], C['readings']
    pd = lambda v: ', '.join('%s %+.4f' % (a, b) for a, b in v['per_dir'].items())
    blk = ['## Rehearsal results (VALIDATION rows: %s windows per direction; seeds %s; seeds and patients resampled, crossed; every '
           'rehearsal file was produced by run_ecg20.py and its imports exactly as hashed below; the scorer\'s test order, E3\'s '
           'directions and this text were completed after reading it)' % (C['n_records'], C['rehearsal_seeds'])]
    for k, side, margin, dirs in SC.TESTS:
        blk.append('%s: %+.4f [%+.4f, %+.4f], one-sided p %.4f (margin %.2f; %s)' % (k, r[k]['T'], r[k]['lo'], r[k]['hi'], r[k]['p'], margin, pd(r[k])))
    blk.append('Readings: ' + '; '.join('%s %+.4f [%+.4f, %+.4f] (%s)' % (k, v['T'], v['lo'], v['hi'], pd(v)) for k, v in R.items()) + '.')
    blk.append('Decisions (per file, on the validation rows): ' + '; '.join('%s findings %.2f, right %.2f, rules agree %.2f (n %d)' % (k, v['findings'], v['right'], v['agree'], v['n'])
                                                                          for k, v in C['decisions'].items()) + '.')
    fill = {'{ORDER}': ', '.join(k for k, _, _, _ in SC.TESTS), '{REHEARSAL_BLOCK}': '\n'.join(blk), '{HASH}': GATE.part20_hash(),
            '{CONST_SHA}': GATE.sha256(cp), '{ARTIFACT_FP}': afp}
    for k, v in fill.items():
        assert k in d, k
        d = d.replace(k, v)
    left = re.findall(r'[{][A-Z0-9_]+[}]', d)
    assert not left, left
    d = d.replace('# Part 20 (DRAFT, not frozen):', '# Part 20 (FROZEN %s %s):' % (stamp, offset), 1)
    d = d.rstrip('\n') + '\n%s %s (local session): Part 20 FROZEN; p20_run.bat launched after this commit.\n' % (stamp, offset)
    open(P, 'a', encoding='utf-8').write('\n' + d)
    open('docs/prereg_part20.txt', 'w', encoding='utf-8').write(d)
    print('Part 20 frozen at %s %s; hash %s; constants %s; artifacts %s' % (stamp, offset, fill['{HASH}'], fill['{CONST_SHA}'], afp))


if __name__ == '__main__':
    main()
