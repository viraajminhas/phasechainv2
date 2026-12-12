"""Freeze Part 17: fill docs/prereg_part17.txt from the rehearsal constants and append it to docs/PREREGISTRATION.md with
the FROZEN stamp, the code hash, the constants sha256 and the artifact fingerprint (computed on the GPU box, passed in).

usage: python freeze_part17.py <constants.json> "<YYYY-MM-DD HH:MM>" "<+hhmm|-hhmm>" <artifact_fingerprint> "<keep note>"
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import json
import re
import sys

import part17_gate as GATE
import score_part17 as SC


def main():
    cp, stamp, offset, afp, note = sys.argv[1:6]
    C = json.load(open(cp))
    P = 'docs/PREREGISTRATION.md'
    assert '# Part 17 (FROZEN' not in open(P, encoding='utf-8').read(), 'Part 17 is already frozen'
    d = open('docs/prereg_part17.txt', encoding='utf-8').read()
    assert C['part17_hash'] == GATE.part17_hash(), 'the rehearsal constants were produced by other code (%s)' % C['part17_hash']
    r = C['rehearsal']
    pd = lambda v: ', '.join('%s %+.4f' % (a, b) for a, b in v['per_dir'].items())
    blk = ['## Rehearsal results at KEEP = %d (VALIDATION rows: %s windows per direction; seeds %s; seeds and patients resampled, '
           'crossed; decisions and outcomes both on the validation rows, so decision statistics are optimistic; every rehearsal '
           'file was produced by run_ecg17.py and its imports exactly as hashed below except for the scoring and freeze scripts, '
           'which were completed after reading it)' % (C['keep'], C['n_records'], C['rehearsal_seeds'])]
    for k, side, margin, _dirs in SC.TESTS:
        blk.append('%s: %+.4f [%+.4f, %+.4f], one-sided p %.4f (margin %.2f; %s)' % (k, r[k]['T'], r[k]['lo'], r[k]['hi'], r[k]['p'], margin, pd(r[k])))
    for keep, Rk in C['per_keep'].items():
        blk.append('Keep %s readings: ' % keep + '; '.join('%s %+.4f [%+.4f, %+.4f] (%s)' % (k, v['T'], v['lo'], v['hi'], pd(v)) for k, v in Rk.items()) + '.')
        blk.append('Keep %s decisions: ' % keep + '; '.join('%s detection %.2f right (annotation) %.2f right (correction) %.2f'
                                                            % (k, v['detection'], v['right_annotation'], v['right_correction'])
                                                            for k, v in C['decisions'][keep].items()) + '.')
    blk.append('Keep rates %s; detection better for annotation at %s; for both annotation and correction at %s; the rule written '
               'before the rehearsal selects %s; primary %s.' % (C['keeps'], C['valid_annotation'], C['valid_both'],
                                                                 C['rule_before_rehearsal'], C['keep']))
    fill = {'{ORDER}': ', '.join(k for k, _, _, _ in SC.TESTS), '{REHEARSAL_BLOCK}': '\n'.join(blk), '{HASH}': GATE.part17_hash(),
            '{CONST_SHA}': GATE.sha256(cp), '{ARTIFACT_FP}': afp, '{KEEP}': str(C['keep']), '{KEEP_NOTE}': note}
    for k, v in fill.items():
        assert k in d, k
        d = d.replace(k, v)
    left = re.findall(r'[{][A-Z0-9_]+[}]', d)
    assert not left, left
    d = d.replace('# Part 17 (DRAFT, not frozen):', '# Part 17 (FROZEN %s %s):' % (stamp, offset), 1)
    d = d.rstrip('\n') + '\n%s %s (local session): Part 17 FROZEN; p17_run.bat launched after this commit.\n' % (stamp, offset)
    open(P, 'a', encoding='utf-8').write('\n' + d)
    open('docs/prereg_part17.txt', 'w', encoding='utf-8').write(d)
    print('Part 17 frozen at %s %s; hash %s; constants %s; artifacts %s' % (stamp, offset, fill['{HASH}'], fill['{CONST_SHA}'], afp))


if __name__ == '__main__':
    main()
