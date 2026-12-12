"""Freeze Part 11: fill docs/prereg_part11.txt from the rehearsal constants and append it to docs/PREREGISTRATION.md with
the FROZEN stamp, the code hash, the constants sha256 and the artifact fingerprint (computed on the GPU box and passed in).

usage: python freeze_part11.py <constants.json> "<YYYY-MM-DD HH:MM>" "<+hhmm|-hhmm>" <artifact_fingerprint>
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import json
import re
import sys

import part11_gate as GATE


def main():
    cp, stamp, offset, afp = sys.argv[1:5]
    C = json.load(open(cp))
    P = 'docs/PREREGISTRATION.md'
    assert '# Part 11 (FROZEN' not in open(P, encoding='utf-8').read(), 'Part 11 is already frozen'
    d = open('docs/prereg_part11.txt', encoding='utf-8').read()
    r, c, R = C['rehearsal'], C['contrasts'], C['readings']
    assert C['part11_hash'] == GATE.part11_hash(), 'the rehearsal was produced by other code (%s)' % C['part11_hash']
    blk = ['## Rehearsal results (validation: %d labelled recordings, %d patients; seeds %s; seeds and patients resampled, '
           'crossed; every rehearsal file was produced by the code hashed below)' % (C['n_records'], C['n_patients'], C['seeds'])]
    for k in ('M1', 'M2', 'M3', 'M4'):
        blk.append('%s: %+.4f [%+.4f, %+.4f], one-sided p %.4f' % (k, r[k]['T'], r[k]['lo'], r[k]['hi'], r[k]['p']))
    blk.append('Contrasts: ' + '; '.join('%s %+.4f [%+.4f, %+.4f]' % (k, v['T'], v['lo'], v['hi']) for k, v in c.items()) + '.')
    blk.append('Readings: sq heads on S_f cycles (f = 1/16 ... 1) %s; on annotated cycles %.3f; on detector cycles %.3f; '
               'lrn heads on S_1/16 %.3f, on S_1 %.3f, on annotated cycles %.3f; lrn1 heads on S_1 %.3f, on annotated cycles %.3f; '
               'geometry-only classifier on annotated units %.3f, on detector units (refitted) %.3f; majority class %.3f; '
               'segmenter unit F1 %s; per-record discordance of the M3 learning-curve pair %.2f and of the M4 pair %.2f.' % (
                   ' '.join('%.3f' % v for v in R['sq_curve']), R['sq_orc'], R['sq_det'], R['lrn_lo'], R['lrn_hi'], R['lrn_orc'],
                   R['lrn1_hi'], R['lrn1_orc'], R['geo_orc'], R['geo_det'], R['const'], ' '.join('%.2f' % v for v in R['seg_f1']),
                   R['q_curve'], R['q_m4']))
    blk.append('The cross-fit scores the labelled FIT recordings and the labelled intra-patient test recordings of '
               'non-validation patients (Part 10 arena A1; about nine times the validation count), so intervals should be '
               'narrower; the rehearsal effects are themselves uncertain.')
    fill = {'{REHEARSAL_BLOCK}': '\n'.join(blk), '{HASH}': GATE.part11_hash(), '{CONST_SHA}': GATE.sha256(cp), '{ARTIFACT_FP}': afp}
    for k, v in fill.items():
        assert k in d, k
        d = d.replace(k, v)
    left = re.findall(r'[{][A-Z0-9_]+[}]', d)
    assert not left, left
    d = d.replace('# Part 11 (DRAFT, not frozen):', '# Part 11 (FROZEN %s %s):' % (stamp, offset), 1)
    d = d.rstrip('\n') + '\n%s %s (local session): Part 11 FROZEN; p11_run.bat launched after this commit.\n' % (stamp, offset)
    open(P, 'a', encoding='utf-8').write('\n' + d)
    open('docs/prereg_part11.txt', 'w', encoding='utf-8').write(d)
    print('Part 11 frozen at %s %s; hash %s; constants %s; artifacts %s' % (stamp, offset, fill['{HASH}'], fill['{CONST_SHA}'], afp))


if __name__ == '__main__':
    main()
