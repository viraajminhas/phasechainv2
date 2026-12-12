"""Freeze Part 10: fill docs/prereg_part10.txt from the rehearsal constants (including a rehearsal-results block), append
it to docs/PREREGISTRATION.md with the FROZEN stamp, the code hash, the constants sha256 and the artifact fingerprint
(computed on the GPU box, where the external files live, and passed in), and print the install command.

usage: python freeze_part10.py <constants.json> "<YYYY-MM-DD HH:MM>" "<+hhmm|-hhmm>" <artifact_fingerprint>
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import json
import re
import sys

import part10_gate as GATE


def rehearsal_block(C):
    L = ['## Rehearsal results (VALIDATION halves; these set the frozen values)']
    for ds, name in (('sprsound', 'SPRSound (A1)'), ('hflung', 'HF_Lung (A2)')):
        if ds not in C:
            continue
        c = C[ds]
        L.append('%s, seeds %s:' % (name, c['seeds']))
        for cur in ('acc', 'brier'):
            d = c['detail'][cur]
            mg = ' '.join('%s %+.4f' % (k, v) for k, v in d['mean_gain'].items())
            L.append('  %s: mean realized gain per rule %s; hindsight best %+.4f; R* %s; stakes (state-level) %.4f'
                     % (cur, mg, d['hindsight'], d['rstar'], d['stakes']))
            att = d['attain']
            L.append('     attainability seg %s lab %s (reading; labelling oracle not a ceiling)' % (
                '%.3f' % att['seg'] if att['seg'] == att['seg'] else 'undefined',
                '%.3f' % att['lab'] if att['lab'] == att['lab'] else 'undefined'))
            for m in ('0.0', '1.0', '1.5'):
                n, T, se, p = d['tab']['%s|%s' % (d['rstar'], m)]
                L.append('     blame vs %s, m %s: cells %d, T %+.4f, SE %.4f, z %+.2f' % (d['rstar'], m, n, T, se, T / se if se and se == se else float('nan')))
            for r in ('L1', 'ALab', 'DRG'):
                n, T, se, p = d['tab']['%s|0.0' % r]
                L.append('     blame vs %s (m 0): cells %d, T %+.4f, z %+.2f' % (r, n, T, T / se if se and se == se else float('nan')))
        L.append('  frozen: currency %s, m %.1f, R* %s, always-k* %s, rehearsal z %.2f, gate %s' % (
            c['currency'], c['m'], c['rstar'], c['kstar'], c['rehearsal_z'], 'PASS' if c['gate'] else 'FAIL'))
    t = C.get('triage')
    if t:
        L.append('Triage (SPRSound VALIDATION, %d seeds, %d records): accuracy %s' % (
            t['seeds'], t['n'], ' '.join('%s %.3f' % kv for kv in t['acc'].items())))
        L.append('  V* %s; C* %s; V* - C* %+.4f (z %.2f) -> P2 %s; V* - conf %+.4f (z %.2f); V* - sal %+.4f (z %.2f); V* - abn %+.4f (z %.2f)' % (
            t['vstar'], t['cstar'], t['vs_' + t['cstar']]['T'], t['vs_' + t['cstar']]['z'], 'enters' if t['enters'] else 'gated out (triage is secondary: S8, S9)',
            t['vs_conf']['T'], t['vs_conf']['z'], t['vs_sal']['T'], t['vs_sal']['z'], t['vs_abn']['T'], t['vs_abn']['z']))
    return '\n'.join(L)


def main():
    const_p, stamp, offset, afp = sys.argv[1:5]
    C = json.load(open(const_p))
    P = 'docs/PREREGISTRATION.md'
    text = open(P, encoding='utf-8').read()
    assert '# Part 10 (FROZEN' not in text, 'Part 10 is already frozen'
    d = open('docs/prereg_part10.txt', encoding='utf-8').read()
    a = C['anchor']
    spr, hf, tri = C['sprsound'], C.get('hflung', {}), C.get('triage') or {}
    frozen = ('A1 SPRSound: currency %s, m %.1f, R* %s, always-k* %s, gate %s; A2 HF_Lung: currency %s, m %.1f, R* %s, '
              'always-k* %s, gate %s; triage V* %s, C* %s, P2 gate %s.' % (
                  spr['currency'], spr['m'], spr['rstar'], spr['kstar'], 'PASS' if spr['enters'] else 'FAIL',
                  hf.get('currency'), hf.get('m', float('nan')), hf.get('rstar'), hf.get('kstar'), 'PASS' if hf.get('enters') else 'FAIL',
                  tri.get('vstar'), tri.get('cstar'), 'PASS' if tri.get('enters') else 'FAIL (triage secondary)'))
    fill = {
        '{ANCHOR_LINE}': 'at full data its validation accuracy is %.3f vs joint PhaseChain %.3f (same seeds %s; tolerance 0.02: %s).' % (
            a['decoupled'], a['joint'], a['seeds'], 'met' if a['met'] else 'NOT met'),
        '{SEEDS_A1}': ', '.join(map(str, C['run_seeds']['cf_sprsound'])),
        '{SEEDS_A2}': ', '.join(map(str, C['run_seeds']['cf_hflung'])),
        '{FROZEN_LINE}': frozen,
        '{REHEARSAL_BLOCK}': rehearsal_block(C),
        '{HASH}': GATE.part10_hash(), '{CONST_SHA}': GATE.sha256(const_p), '{ARTIFACT_FP}': afp,
    }
    for k, v in fill.items():
        assert k in d, k
        d = d.replace(k, str(v))
    left = re.findall(r'[{][A-Z0-9_]+[}]', d)
    assert not left, 'unfilled placeholders: %s' % left
    d = d.replace('# Part 10 (DRAFT, not frozen):', '# Part 10 (FROZEN %s %s):' % (stamp, offset), 1)
    d = d.rstrip('\n') + '\n%s %s (local session): Part 10 FROZEN; data build and runs launched after this commit.\n' % (stamp, offset)
    open(P, 'a', encoding='utf-8').write('\n' + d)
    open('docs/prereg_part10.txt', 'w', encoding='utf-8').write(d)
    print('Part 10 frozen at %s %s; hash %s; constants sha256 %s; artifacts %s' % (stamp, offset, fill['{HASH}'], fill['{CONST_SHA}'], afp))
    print('install: scp -p %s viraa@100.71.26.126:C:/Projects/PhaseChainV3/alloc/part10_constants.json' % const_p)
    print('         scp -p docs/PREREGISTRATION.md viraa@100.71.26.126:C:/Projects/PhaseChainV3/docs/PREREGISTRATION.md')


if __name__ == '__main__':
    main()
