"""Part 10 extra macros (prefix Px), written AFTER the single read from the saved summary and outcome files. These are
formatting and readings only (no test): unique outcome-record counts (the frozen summary counts records x seeds),
per-seed signs of the P1 effect, the realized-gain ladder of every rule, collapse share, consumer agreement (and, added
after an audit, the share of cells where blame under the annotation-rule consumer named labelling), spend,
blame vs the textbook local rule, S2/S7 details and attainability. Not part of the frozen hash; labelled post hoc.
Added after a second audit (2026-10-08): the number of decisions per arena, the share of ALL decisions on which blame
(as decided) named labelling, and S3 expressed per 1000 recordings.

  python make_part10_extra.py <part10_summary.json> <alloc_dir> <out_tex>
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import glob
import json
import os
import sys

import numpy as np

import part10_rules as PR


def f3(x):
    return '%+.3f' % x if (x is not None and x == x) else 'n/a'


def main():
    S = json.load(open(sys.argv[1])); alloc = sys.argv[2]; out = sys.argv[3]
    DEC = json.load(open(os.path.join(os.path.dirname(os.path.abspath(sys.argv[1])), 'decisions.json')))
    M = []
    add = lambda k, v: M.append((k, v))
    names = {'A1': ('Spr', 'sprsound'), 'A2': ('Hf', 'hflung')}
    for a, (n, ds) in names.items():
        fs = sorted(glob.glob(os.path.join(alloc, 'cf', 'alloc_cf_%s_s*_g*_out.npz' % ds)))
        seeds = sorted({int(os.path.basename(f).split('_s')[-1].split('_')[0]) for f in fs})
        rec = sum(int((np.load(f)['y'] != -100).sum()) for f in fs if '_s%d_' % seeds[0] in f)
        intra = sum(int(((np.load(f)['split'] == 2) & (np.load(f)['y'] != -100)).sum()) for f in fs if '_s%d_' % seeds[0] in f)
        add('Px%sRecordsUnique' % n, str(rec)); add('Px%sIntraUnique' % n, str(intra)); add('Px%sSeeds' % n, str(len(seeds)))
        ps = S['P1']['per_seed'][a]
        add('Px%sSeedsPos' % n, str(sum(v > 0 for v in ps.values())))
        g = S['rule_gains'][a]['acc']
        for r, lab in (('blame', 'Blame'), ('L1', 'LOne'), ('L2', 'LTwo'), ('L3', 'LThree'), ('L4', 'LFour'), ('DRG', 'Pilot'),
                       ('ALab', 'ALab'), ('ASeg', 'ASeg'), ('Unif', 'Unif'), ('hindsight', 'Hind')):
            add('Px%sGain%s' % (n, lab), f3(g[r]))
        add('Px%sConsumerAgree' % n, '%.0f' % (100 * S['consumer_robust'][a]))
        # post hoc (added 2026-10-08 after an audit): direction of blame computed with the annotation-rule consumer on
        # the outcome records (o10 vs o01, accuracy; ties go to labelling, as in score_part10.consumer_robust), so the
        # consumer agreement above can be read against it.
        cells = DEC['arenas'][a]['cells']; cache = {}; lab = []
        for c in cells:
            key = '%d_%d' % (c['seed'], c['g'])
            if key not in cache:
                cache[key] = dict(np.load(os.path.join(alloc, 'cf', DEC['arenas'][a]['files'][key]['out'])))
            zo = cache[key]; ok = PR.scored(zo)
            d = ((zo['o10'][c['ia'], c['ib']] == zo['y']).astype(float) - (zo['o01'][c['ia'], c['ib']] == zo['y']).astype(float))[ok].mean()
            lab.append(not d > 0)
        add('Px%sAnnRuleLab' % n, '%.0f' % (100 * np.mean(lab)))
        # post hoc (second audit): all decisions of the arena and the share on which blame as decided named labelling
        add('Px%sCellsAll' % n, str(len(cells)))
        add('Px%sBlameLabAll' % n, '%.0f' % (100 * np.mean([c['blame'] == 'lab' for c in cells])))
        add('Px%sSpend' % n, '%.2f' % S['P1']['spend_ratio'][a])
        v = S['vs_L1'][a]
        add('Px%sVsLOne' % n, f3(v['T'])); add('Px%sVsLOneLo' % n, f3(v['lo'])); add('Px%sVsLOneHi' % n, f3(v['hi'])); add('Px%sVsLOneCells' % n, str(v['n']))
        s2 = S['S2'][a]
        add('Px%sSTwoDiff' % n, f3(s2['T'] - 0.01)); add('Px%sSTwoLo' % n, f3(s2['lo'] - 0.01)); add('Px%sSTwoHi' % n, f3(s2['hi'] - 0.01))
        s1 = S['S1'][a]
        add('Px%sSOneDiff' % n, f3(s1['T'])); add('Px%sSOneCells' % n, str(s1['n']))
        at = S['attainability'][a]
        add('Px%sAttSeg' % n, ('%.0f' % (100 * at['seg'])) if at['seg'] == at['seg'] else 'undefined')
        add('Px%sAttLab' % n, ('%.0f' % (100 * at['lab'])) if at['lab'] == at['lab'] else 'undefined')
        add('Px%sJumpSeg' % n, f3(at['jump_seg'])); add('Px%sJumpLab' % n, f3(at['jump_lab']))
        add('Px%sNegLab' % n, '%.0f' % (100 * at['share_negative_lab_jump']))
        nfiles = S['arenas'][a]['n_out_files']
        add('Px%sCollapse' % n, str(S['collapse'][a])); add('Px%sCollapseOf' % n, str(nfiles * (5 + 5 + 25)))
    s7 = S['S7']
    add('PxSSeven', f3(s7['T'])); add('PxSSevenLo', f3(s7['lo'])); add('PxSSevenHi', f3(s7['hi'])); add('PxSSevenJkLo', f3(s7['jk_lo']))
    add('PxSSevenCells', str(s7['n']))
    add('PxSprSThreePerK', '%.0f' % (1000 * S['S3']['T']))   # S3 as correct record labels per 1000 recordings
    add('PxTriRecords', str(S['P2']['n_records']))
    add('PxTriAbnLo', f3(S['P2']['vs']['abn']['lo'])); add('PxTriAbnHi', f3(S['P2']['vs']['abn']['hi']))
    for k, _ in M:
        assert k.isalpha(), k
    open(out, 'w').write('% post hoc formatting and readings from the saved Part-10 outputs (make_part10_extra.py)\n'
                         + '\n'.join('\\newcommand{\\%s}{%s}' % kv for kv in M) + '\n')
    print('\n'.join('%s = %s' % kv for kv in M))


if __name__ == '__main__':
    main()
