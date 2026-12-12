"""Freeze Part 12: fill docs/prereg_part12.txt from the rehearsal constants and append it to docs/PREREGISTRATION.md with
the FROZEN stamp, the code hash, the constants sha256 and the artifact fingerprint (computed on the GPU box, passed in).

usage: python freeze_part12.py <constants.json> "<YYYY-MM-DD HH:MM>" "<+hhmm|-hhmm>" <artifact_fingerprint>
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import json
import re
import sys

import part12_gate as GATE


def main():
    cp, stamp, offset, afp = sys.argv[1:5]
    C = json.load(open(cp))
    P = 'docs/PREREGISTRATION.md'
    assert '# Part 12 (FROZEN' not in open(P, encoding='utf-8').read(), 'Part 12 is already frozen'
    d = open('docs/prereg_part12.txt', encoding='utf-8').read()
    assert C['part12_hash'] == GATE.part12_hash(), 'the rehearsal was produced by other code (%s)' % C['part12_hash']
    r, R = C['rehearsal'], C['readings']
    pd = lambda v: ', '.join('%s %+.4f' % (a, b) for a, b in v['per_dir'].items())
    blk = ['## Rehearsal results (validation targets: %s labelled recordings; seeds %s; seeds and patients resampled, crossed; '
           'every rehearsal file was produced by the code hashed below)' % (C['n_records'], C['rehearsal_seeds'])]
    for k in ('R1', 'R5', 'R4', 'R2', 'R3'):
        blk.append('%s (%s): %+.4f [%+.4f, %+.4f], one-sided p %.4f (%s)' % (k, ','.join(r[k].get('dirs', [])), r[k]['T'], r[k]['lo'],
                                                                           r[k]['hi'], r[k]['p'], pd(r[k])))
    blk.append('Readings: ' + '; '.join('%s %+.4f [%+.4f, %+.4f] (%s)' % (k, v['T'], v['lo'], v['hi'], pd(v)) for k, v in R.items()) + '.')
    blk.append('The cross-fit scores the Part-10 outcome pools (about 1880 SPRSound and 6800 HF_Lung recordings per seed) '
               'instead of the validation sets, so intervals should be narrower; the rehearsal effects are themselves uncertain.')
    fill = {'{REHEARSAL_BLOCK}': '\n'.join(blk), '{HASH}': GATE.part12_hash(), '{CONST_SHA}': GATE.sha256(cp), '{ARTIFACT_FP}': afp}
    for k, v in fill.items():
        assert k in d, k
        d = d.replace(k, v)
    left = re.findall(r'[{][A-Z0-9_]+[}]', d)
    assert not left, left
    d = d.replace('# Part 12 (DRAFT, not frozen):', '# Part 12 (FROZEN %s %s):' % (stamp, offset), 1)
    d = d.rstrip('\n') + '\n%s %s (local session): Part 12 FROZEN; p12_run.bat launched after this commit.\n' % (stamp, offset)
    open(P, 'a', encoding='utf-8').write('\n' + d)
    open('docs/prereg_part12.txt', 'w', encoding='utf-8').write(d)
    print('Part 12 frozen at %s %s; hash %s; constants %s; artifacts %s' % (stamp, offset, fill['{HASH}'], fill['{CONST_SHA}'], afp))


if __name__ == '__main__':
    main()
