"""Tables, macros and the E1-E6 outcome rows (plus the reported E2b and E7 readings) for heads trained
for their own repair (Part 4), from dev|test/method_{ds}_{backbone}-{variant}_seed*.npz for the
variants sq, det, edt, jit, grid, and the side files edt_side_{ds}_{backbone}_seed*.json.

usage: python make_edt_tables.py <out_dir> [dev|test|placeholder]
writes: tab_edt.tex, numbers_edt.tex, prereg_edt_rows.tex, edt_summary.json
  dev   : seed 42 only; ALSO writes edt_thresholds.json (E6's CirCor status and the jitter match)
  test  : refuses unless PREREGISTRATION.md Part 4 reads FROZEN, edt_thresholds.json exists and agrees
          with the frozen text, and all three datasets and five variants are present
  placeholder : '??' for every macro so the paper compiles before the run (same macro set)
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import glob
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pv3.metrics import patient_groups, cluster_boot, ci   # noqa: E402
from pv3.method import macro_recall                        # noqa: E402
from make_method_tables import ALL, METS, mname, mask_for, arr   # noqa: E402

DS = [('icbhi', 'ICBHI'), ('sprsound', 'SPRSound'), ('circor', 'CirCor')]
HYP_DS = ['icbhi', 'sprsound', 'circor']
IGN = -100
DEV_SEED = 42
N_SEEDS_TEST = 5    # the pre-registered seeds 42, 123, 456, 789, 1234; test scoring refuses fewer
VARIANTS = ['sq', 'det', 'edt', 'jit', 'grid']
VNAME = {'sq': 'Sq', 'det': 'Dtr', 'edt': 'Edt', 'jit': 'Jit', 'grid': 'Grid'}
KIND_NAMES = ['detector', 'perturb', 'merge', 'split', 'grid']
# display rows: (variant, arm key as in make_method_tables.ALL, label); ('const', None) is the floor
DISP = [('const', None, 'constant (input-blind floor)'),
        ('sq', 'Det', 'status-quo heads, detector cycles'),
        ('sq', 'ScG', 'status-quo heads, guarded repair'),
        ('det', 'Det', 'detector-trained heads, detector cycles'),
        ('jit', 'Det', 'matched-jitter heads, detector cycles'),
        ('grid', 'Det', 'fixed-grid head (no cycles)'),
        ('edt', 'Det', 'search-trained heads, detector cycles'),
        ('edt', 'ScG', 'search-trained heads, guarded repair'),
        ('sq', 'Orc', 'status-quo heads, oracle cycles'),
        ('edt', 'Orc', 'search-trained heads, oracle cycles')]
CELLS = [(v, k) for v in VARIANTS for k, _, _ in ALL]
PAIRS = [(('edt', 'Det'), ('sq', 'Det')), (('edt', 'Det'), ('jit', 'Det')), (('edt', 'Det'), ('det', 'Det')),
         (('edt', 'Det'), ('grid', 'Det')), (('det', 'Det'), ('sq', 'Det')), (('jit', 'Det'), ('sq', 'Det')),
         (('grid', 'Det'), ('sq', 'Det')), (('edt', 'Orc'), ('sq', 'Orc')), (('edt', 'Orc'), ('edt', 'Det')),
         (('sq', 'Orc'), ('sq', 'Det')), (('edt', 'Sc'), ('edt', 'Det')), (('edt', 'ScG'), ('edt', 'Det')),
         (('edt', 'Zw'), ('edt', 'Det')), (('det', 'Sc'), ('det', 'Det')), (('edt', 'ScG'), ('sq', 'ScG')),
         (('edt', 'ScG'), ('sq', 'Det')), (('edt', 'Sc'), ('grid', 'Det')), (('edt', 'ScG'), ('edt', 'ScP')),
         (('edt', 'Rnd'), ('edt', 'Det')), (('det', 'Zw'), ('det', 'Det'))]
INTER = ['det', 'edt', 'jit', 'grid']          # interaction: (oracle - detector) gap under sq minus under the variant
TAB_METS = [('df1', 'findings F1'), ('diag', 'diag. acc.')]
T = dict(e1=0.05, e1_guard=-0.02, e2a=0.03, e2_det=-0.03, e3=-0.03, e3_lo=-0.08, e4=0.07, e5=-0.03, e5_lo=-0.08, band=0.08)
HYP_TEXT = [('E1', 'SPRSound diag.: search-trained$-$status-quo heads $\\ge+0.05$, CI$>0$, 5/5 seeds, macro recall $\\ge-0.02$'),
            ('E2', 'SPRSound diag. averaged over the 30 search candidates: search-trained$-$detector-trained heads $\\ge+0.03$, CI$>0$, 5/5 seeds; detector cycles $\\ge-0.03$'),
            ('E3', 'oracle cycles: search-trained$-$status-quo $\\ge-0.03$ (lower $\\ge-0.08$), diag. and findings F1, all data'),
            ('E5', 'search-trained heads: unguarded SC$-$detector diag. $\\ge-0.03$ (lower $\\ge-0.08$), all data'),
]
READ_TEXT = [('E2b', 'SPRSound diag.: search-trained$-$detector-trained heads (reading)'),
             ('E2c', 'SPRSound diag., detector cycles: search-trained$-$matched-jitter heads (reading)'),
             ('E2d', 'SPRSound diag. over the 30 search candidates: search-trained$-$matched-jitter heads (reading)'),
             ('E4', 'SPRSound oracle$-$detector diag. gap, status-quo minus search-trained heads (reported)'),
             ('E6', 'findings F1, guarded repair: search-trained$-$status-quo heads, SPRSound and CirCor (reported)'),
             ('E7', 'SPRSound diag.: search-trained heads$-$fixed grid (reading)')]
CAND_PAIRS = [('edt', 'jit'), ('edt', 'sq'), ('edt', 'det'), ('jit', 'sq'), ('det', 'sq')]
CAND_VARIANTS = ['sq', 'det', 'edt', 'jit']     # the grid head is executed on its own fixed cells, so it has no candidate column


def pk(v, k):
    return VNAME[v] + k


def all_macro_names():
    names = []
    for ds, _ in DS:
        for v, k in CELLS:
            for met, _ in METS:
                names.append(mname(ds, 'edt', pk(v, k), met))
            names += [mname(ds, 'edt', pk(v, k), 'diagSd'), mname(ds, 'edt', pk(v, k), 'macro')]
        for (a, b) in PAIRS:
            for met, _ in METS:
                base = mname(ds, 'edt', pk(*a), pk(*b), met)
                names += [base, base + 'Lo', base + 'Hi', base + 'Seeds', base + 'Signs']
        for v in INTER:
            base = mname(ds, 'edt', v, 'interaction')
            names += [base, base + 'Lo', base + 'Hi', base + 'Seeds']
        base = mname(ds, 'edt', 'EdtDet', 'SqDet', 'macro')         # the E1 macro-recall guard with its bootstrap CI
        names += [base, base + 'Lo', base + 'Hi']
        for v in VARIANTS:
            names += [mname(ds, 'edt', v, 'gap'), mname(ds, 'edt', v, 'estar'), mname(ds, 'edt', v, 'unanim'),
                      mname(ds, 'edt', v, 'heldout')]
            names += [mname(ds, 'edt', v, 'kind', kn) for kn in KIND_NAMES]
        names += [mname(ds, 'edt', k) for k in ('const', 'constMacro', 'jitSigma', 'jitTarget', 'jitAchieved', 'gridK',
                                                'geomGold', 'geomDet', 'eTwoBRead', 'eSevenRead', 'n', 'npat')]
        for v in CAND_VARIANTS:
            names += [mname(ds, 'edt', v, 'candMean'), mname(ds, 'edt', v, 'candWorst'), mname(ds, 'edt', v, 'vote')]
        for a, b in CAND_PAIRS:
            base = mname(ds, 'edt', 'cand', a, b)
            names += [base, base + 'Lo', base + 'Hi', base + 'Seeds', base + 'Signs']
        for v in ('sq', 'edt'):
            base = mname(ds, 'edt', 'vote', v, 'SqDet')
            names += [base, base + 'Lo', base + 'Hi']
        names += [mname(ds, 'edt', 'eTwoCRead'), mname(ds, 'edt', 'eTwoDRead')]
    names += ['EdtHypPass', 'EdtHypTotal', 'EdtViewGold', 'EdtViewDetector', 'EdtViewPerturb', 'EdtViewGrid']
    return names


def load(root, ds, backbone, sub, variant):
    files = sorted(glob.glob(os.path.join(root, sub, f'method_{ds}_{backbone}-{variant}_seed*.npz')),
                   key=lambda f: int(f.rsplit('seed', 1)[1][:-4]))
    if sub == 'dev' and os.environ.get('PV3_DEV_ALLSEEDS') != '1':
        files = [f for f in files if f.endswith(f'seed{DEV_SEED}.npz')]
    return [np.load(f) for f in files]


TEST_SEEDS = (42, 123, 456, 789, 1234)


def seeds_of(root, ds, backbone, sub, variant):
    files = sorted(glob.glob(os.path.join(root, sub, f'method_{ds}_{backbone}-{variant}_seed*.npz')),
                   key=lambda f: int(f.rsplit('seed', 1)[1][:-4]))
    seeds = [int(f.rsplit('seed', 1)[1][:-4]) for f in files]
    return [s for s in seeds if s == DEV_SEED] if (sub == 'dev' and os.environ.get('PV3_DEV_ALLSEEDS') != '1') else seeds


def load_side(root, ds, backbone, sub):
    files = sorted(glob.glob(os.path.join(root, sub, f'edt_side_{ds}_{backbone}_seed*.json')))
    if sub == 'dev' and os.environ.get('PV3_DEV_ALLSEEDS') != '1':
        files = [f for f in files if f.endswith(f'seed{DEV_SEED}.json')]
    return [json.load(open(f)) for f in files]


def _prereg_text():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cands = [os.environ.get('PV3_PREREG', ''), os.path.join(here, 'docs', 'PREREGISTRATION.md'),
             os.path.join(here, 'PREREGISTRATION.md')]
    p = next((p for p in cands if p and os.path.exists(p)), None)
    return (p, open(p, encoding='utf-8').read()) if p else (None, '')


def check_frozen_p4(thr):
    p, text = _prereg_text()
    if p is None:
        print('WARNING: PREREGISTRATION.md not found; Part 4 freeze not checked'); return
    if '# Part 4 (FROZEN' not in text:
        raise SystemExit('refusing to score the test split: Part 4 of %s is not marked FROZEN' % p)
    h = scoring_hash()
    if ('scoring hash %s' % h) not in text:
        raise SystemExit('refusing to score the test split: the frozen Part 4 must quote "scoring hash %s" (T and HYP_TEXT of this script)' % h)


def scoring_hash():
    import hashlib
    return hashlib.sha256(json.dumps([T, HYP_TEXT, READ_TEXT], sort_keys=True).encode()).hexdigest()[:12]


def table_header():
    return [r'\begin{tabular}{@{}l' + 'c' * (len(DS) * len(TAB_METS)) + '@{}}', r'\toprule',
            'heads, cycles & ' + ' & '.join(r'\multicolumn{2}{c}{%s}' % dn for _, dn in DS) + r' \\',
            r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}',
            ' & ' + ' & '.join(m for _ in DS for _, m in TAB_METS) + r' \\', r'\midrule']


def write_placeholder(out):
    names = all_macro_names()
    from pv3.edt import view_weights
    vw = view_weights()
    fixed = {'EdtViewGold': '%.0f' % (100 * vw['gold']), 'EdtViewDetector': '%.1f' % (100 * vw['detector']),
             'EdtViewPerturb': '%.1f' % (100 * vw['perturb']), 'EdtViewGrid': '%.1f' % (100 * vw['grid'])}   # design constants, not results
    open(os.path.join(out, 'numbers_edt.tex'), 'w').write(
        '\n'.join('\\newcommand{\\%s}{%s}' % (n, fixed.get(n, '\\textbf{??}')) for n in names) + '\n')
    L = table_header()
    for _, _, label in DISP:
        L.append('%s & %s \\\\' % (label, ' & '.join(['??'] * (len(DS) * len(TAB_METS)))))
    L += [r'\bottomrule', r'\end{tabular}']
    open(os.path.join(out, 'tab_edt.tex'), 'w').write('\n'.join(L) + '\n')
    rows = ['%s & %s & ?? & ? \\\\' % r for r in HYP_TEXT] + ['%s & %s & ?? & -- \\\\' % r for r in READ_TEXT]
    open(os.path.join(out, 'prereg_edt_rows.tex'), 'w').write('% mode=placeholder\n' + '\n'.join(rows) + '\n')
    json.dump({'placeholder': True}, open(os.path.join(out, 'edt_summary.json'), 'w'), indent=1)
    print('wrote PLACEHOLDER tab_edt.tex and %d macros' % len(names))


def reading(d, lo, hi, band, pos, neg, mid):
    if lo > 0:
        return pos
    if hi < 0:
        return neg
    if lo >= -band and hi <= band:
        return mid
    return 'inconclusive'


def main(argv=None):
    argv = argv if argv is not None else sys.argv[1:]
    out, sub = argv[0], (argv[1] if len(argv) > 1 else 'test')
    root = os.environ.get('PV3_ROOT', r'C:\Projects\PhaseChainV3')
    backbone = os.environ.get('PV3_BACKBONE', 'audioset')
    os.makedirs(out, exist_ok=True)
    if sub == 'placeholder':
        write_placeholder(out); return
    thr_path = os.path.join(out, 'edt_thresholds.json')
    thr = None
    if sub == 'test':
        if not os.path.exists(thr_path):
            raise SystemExit('refusing to score the test split: %s is missing. Run the dev mode first.' % thr_path)
        thr = json.load(open(thr_path))
        check_frozen_p4(thr)
    macros, summary, means, diffs, inter, candiffs = [], {}, {}, {}, {}, {}
    present = []
    for ds, dname in DS:
        Z = {v: load(root, ds, backbone, sub, v) for v in VARIANTS}
        if not all(Z[v] for v in VARIANTS):
            print('incomplete head variants for', ds, 'in', sub, {v: len(Z[v]) for v in VARIANTS}); continue
        n_seeds = {v: len(Z[v]) for v in VARIANTS}
        if len(set(n_seeds.values())) != 1:
            raise SystemExit('seed counts differ across head variants for %s: %s' % (ds, n_seeds))
        if sub == 'test' and n_seeds['sq'] != N_SEEDS_TEST:
            raise SystemExit('refusing to score the test split for %s: %d seed files per variant, the pre-registration needs %d'
                             % (ds, n_seeds['sq'], N_SEEDS_TEST))
        z0 = Z['sq'][0]
        seed_sets = {v: seeds_of(root, ds, backbone, sub, v) for v in VARIANTS}
        if len({tuple(s) for s in seed_sets.values()}) != 1:
            raise SystemExit('seed sets differ across head variants for %s: %s' % (ds, seed_sets))
        if sub == 'test' and sorted(seed_sets['sq']) != sorted(TEST_SEEDS):
            raise SystemExit('refusing to score the test split for %s: seeds %s, the pre-registration needs %s'
                             % (ds, seed_sets['sq'], TEST_SEEDS))
        for v in VARIANTS:                                       # paired WITHIN seed on recordings, candidates and picks
            for zv, zs in zip(Z[v], Z['sq']):
                assert (zv['idx'] == z0['idx']).all(), 'recording order differs across variants or seeds'
                assert np.allclose(zv['cand_iou'], zs['cand_iou']) and (zv['cand_kind'] == zs['cand_kind']).all(), \
                    'candidates differ across variants within a seed'
                assert (zv['SC_kind'] == zs['SC_kind']).all(), 'scorer picks differ across variants within a seed'
        groups = patient_groups(z0['patient'])
        n = len(z0['idx']); ar = np.arange(n)
        hd = mask_for(z0, 'diag')
        present.append(ds)
        S = summary[ds] = {'n': int(n), 'n_patients': len(groups), 'seeds': n_seeds['sq'], 'mean': {}, 'diff': {},
                           'interaction': {}, 'gap': {}, 'sd': {}, 'macro_recall': {}, 'unanimity': {}, 'per_kind': {}}
        macros += [(mname(ds, 'edt', 'n'), str(n)), (mname(ds, 'edt', 'npat'), str(len(groups)))]
        for v, k in CELLS:
            for met, _ in METS:
                m = mask_for(z0, met)
                means[(ds, v, k, met)] = float(np.mean([arr(z, k, met)[m].mean() for z in Z[v]]))
                S['mean'][f'{v}/{k}/{met}'] = means[(ds, v, k, met)]
                macros.append((mname(ds, 'edt', pk(v, k), met), '%.3f' % means[(ds, v, k, met)]))
            sd = float(np.std([arr(z, k, 'diag')[hd].mean() for z in Z[v]]))
            S['sd'][f'{v}/{k}'] = sd
            macros.append((mname(ds, 'edt', pk(v, k), 'diagSd'), '%.3f' % sd))
            _, arm, guard = [(kk, a, g) for kk, a, g in ALL if kk == k][0]
            mr = float(np.mean([macro_recall(z['diag_true'][hd], z[f'{arm}_dpred_{guard}'][hd], IGN) for z in Z[v]]))
            S['macro_recall'][f'{v}/{k}'] = mr
            macros.append((mname(ds, 'edt', pk(v, k), 'macro'), '%.3f' % mr))
        # E1 guard: macro recall, search-trained minus status-quo heads on detector cycles, with its own cluster bootstrap
        YA = [z['diag_true'] for z in Z['edt']]
        PA = [z['detector_dpred_none'] for z in Z['edt']]; PB = [z['detector_dpred_none'] for z in Z['sq']]

        def fn_mr(ix, YA=YA, PA=PA, PB=PB):
            return float(np.mean([macro_recall(y[ix][hd[ix]], pa[ix][hd[ix]], IGN) - macro_recall(y[ix][hd[ix]], pb[ix][hd[ix]], IGN)
                                  for y, pa, pb in zip(YA, PA, PB)]))
        dmr = fn_mr(ar); lo_mr, hi_mr = ci(cluster_boot(groups, fn_mr, n_boot=2000, seed=1))
        S['macro_recall_diff'] = dict(d=dmr, lo=lo_mr, hi=hi_mr)
        base = mname(ds, 'edt', 'EdtDet', 'SqDet', 'macro')
        macros += [(base, '%+.3f' % dmr), (base + 'Lo', '%+.3f' % lo_mr), (base + 'Hi', '%+.3f' % hi_mr)]
        # constant floor
        if 'const_diag' in z0:
            cst = float(np.mean([z['const_diag'][hd].mean() for z in Z['sq']]))
            cmr = float(np.mean([macro_recall(z['diag_true'][hd], z['const_dpred'][hd], IGN) for z in Z['sq']]))
        else:
            cst = cmr = float('nan')
        S['mean']['const/diag'] = cst; S['macro_recall']['const'] = cmr
        macros += [(mname(ds, 'edt', 'const'), '%.3f' % cst), (mname(ds, 'edt', 'constMacro'), '%.3f' % cmr)]
        # paired differences
        for (a, b) in PAIRS:
            for met, _ in METS:
                m = mask_for(z0, met)
                XA = [arr(z, a[1], met) for z in Z[a[0]]]; XB = [arr(z, b[1], met) for z in Z[b[0]]]

                def fn(ix, XA=XA, XB=XB, m=m):
                    return float(np.mean([(xa[ix][m[ix]] - xb[ix][m[ix]]).mean() for xa, xb in zip(XA, XB)]))
                d = fn(ar); lo, hi = ci(cluster_boot(groups, fn, n_boot=2000, seed=1))
                per_seed = [float((xa[m] - xb[m]).mean()) for xa, xb in zip(XA, XB)]
                diffs[(ds, a, b, met)] = (d, lo, hi, per_seed)
                S['diff'][f'{a[0]}/{a[1]}-{b[0]}/{b[1]}/{met}'] = dict(d=d, lo=lo, hi=hi, per_seed=per_seed)
                base = mname(ds, 'edt', pk(*a), pk(*b), met)
                macros += [(base, '%+.3f' % d), (base + 'Lo', '%+.3f' % lo), (base + 'Hi', '%+.3f' % hi),
                           (base + 'Seeds', ', '.join('%+.3f' % x for x in per_seed)),
                           (base + 'Signs', '%d/%d' % (sum(x > 0 for x in per_seed), len(per_seed)))]
        # interaction: (oracle - detector) under sq minus under the variant, per recording and seed
        for v in INTER:
            GS = [arr(z, 'Orc', 'diag') - arr(z, 'Det', 'diag') for z in Z['sq']]
            GV = [arr(z, 'Orc', 'diag') - arr(z, 'Det', 'diag') for z in Z[v]]

            def fn(ix, GS=GS, GV=GV):
                return float(np.mean([(gs[ix][hd[ix]] - gv[ix][hd[ix]]).mean() for gs, gv in zip(GS, GV)]))
            d = fn(ar); lo, hi = ci(cluster_boot(groups, fn, n_boot=2000, seed=1))
            per_seed = [float((gs[hd] - gv[hd]).mean()) for gs, gv in zip(GS, GV)]
            inter[(ds, v)] = (d, lo, hi, per_seed)
            S['interaction'][v] = dict(d=d, lo=lo, hi=hi, per_seed=per_seed)
            base = mname(ds, 'edt', v, 'interaction')
            macros += [(base, '%+.3f' % d), (base + 'Lo', '%+.3f' % lo), (base + 'Hi', '%+.3f' % hi),
                       (base + 'Seeds', ', '.join('%+.3f' % x for x in per_seed))]
        # search-space accuracy: per recording, mean correctness over the 30 non-detector candidates (identical
        # cycle sets for every head within a seed); worst family; majority vote over all 31 candidates (A12)
        nd = z0['cand_kind'] != 0
        CM = {v: [z['cand_diag'][:, nd].mean(1) for z in Z[v]] for v in CAND_VARIANTS}
        S['cand'] = {}
        for v in CAND_VARIANTS:
            cm = float(np.mean([x[hd].mean() for x in CM[v]]))
            fam = [float(np.mean([z['cand_diag'][hd][:, z0['cand_kind'] == ki].mean() for z in Z[v]]))
                   for ki in range(1, len(KIND_NAMES)) if (z0['cand_kind'] == ki).any()]
            S['cand'][v] = dict(mean=cm, worst=min(fam))
            macros += [(mname(ds, 'edt', v, 'candMean'), '%.3f' % cm), (mname(ds, 'edt', v, 'candWorst'), '%.3f' % min(fam))]
        for a, b in CAND_PAIRS:
            XA, XB = CM[a], CM[b]

            def fnc(ix, XA=XA, XB=XB):
                return float(np.mean([(xa[ix][hd[ix]] - xb[ix][hd[ix]]).mean() for xa, xb in zip(XA, XB)]))
            d = fnc(ar); lo, hi = ci(cluster_boot(groups, fnc, n_boot=2000, seed=1))
            per_seed = [float((xa[hd] - xb[hd]).mean()) for xa, xb in zip(XA, XB)]
            candiffs[(ds, a, b)] = (d, lo, hi, per_seed)
            S['cand'][f'{a}-{b}'] = dict(d=d, lo=lo, hi=hi, per_seed=per_seed)
            base = mname(ds, 'edt', 'cand', a, b)
            macros += [(base, '%+.3f' % d), (base + 'Lo', '%+.3f' % lo), (base + 'Hi', '%+.3f' % hi),
                       (base + 'Seeds', ', '.join('%+.3f' % x for x in per_seed)),
                       (base + 'Signs', '%d/%d' % (sum(x > 0 for x in per_seed), len(per_seed)))]

        def vote_correct(z):
            cp = z['cand_dpred']
            maj = np.array([np.bincount(row[row >= 0]).argmax() if (row >= 0).any() else -1 for row in cp])
            return (maj == z['diag_true']).astype(float)
        VO = {v: [vote_correct(z) for z in Z[v]] for v in CAND_VARIANTS}
        SQD_ = [arr(z, 'Det', 'diag') for z in Z['sq']]
        S['vote'] = {}
        for v in CAND_VARIANTS:
            vm = float(np.mean([x[hd].mean() for x in VO[v]]))
            S['vote'][v] = vm
            macros.append((mname(ds, 'edt', v, 'vote'), '%.3f' % vm))
        for v in ('sq', 'edt'):
            XA = VO[v]

            def fnv(ix, XA=XA):
                return float(np.mean([(xa[ix][hd[ix]] - xb[ix][hd[ix]]).mean() for xa, xb in zip(XA, SQD_)]))
            d = fnv(ar); lo, hi = ci(cluster_boot(groups, fnv, n_boot=2000, seed=1))
            S['vote'][f'{v}-sqDet'] = dict(d=d, lo=lo, hi=hi)
            base = mname(ds, 'edt', 'vote', v, 'SqDet')
            macros += [(base, '%+.3f' % d), (base + 'Lo', '%+.3f' % lo), (base + 'Hi', '%+.3f' % hi)]
        # per variant: gap, E*, unanimity, per-kind accuracy, held-out family accuracy
        sides = load_side(root, ds, backbone, sub)
        for v in VARIANTS:
            gap = means[(ds, v, 'Orc', 'diag')] - means[(ds, v, 'Det', 'diag')]
            S['gap'][v] = gap
            macros.append((mname(ds, 'edt', v, 'gap'), '%+.3f' % gap))
            ep = os.path.join(root, 'out', f'estar_{ds}_{backbone}_{v}.json' if v != 'sq' else f'estar_{ds}_{backbone}.json')
            es = json.load(open(ep)).get('e_star') if os.path.exists(ep) else None
            macros.append((mname(ds, 'edt', v, 'estar'), ('%d' % es + ('*' if es == 30 else '')) if es is not None else '--'))
            if 'cand_dpred' not in Z[v][0]:
                raise SystemExit('%s/%s: the npz has no cand_dpred (per-candidate predicted labels); re-run run_edt.py eval' % (ds, v))
            un = float(np.mean([(z['cand_dpred'][hd] == z['cand_dpred'][hd][:, :1]).all(1).mean() for z in Z[v]]))
            S['unanimity'][v] = un
            macros.append((mname(ds, 'edt', v, 'unanim'), '%.2f' % un))
            for ki, kn in enumerate(KIND_NAMES):
                km = z0['cand_kind'] == ki
                acc = float(np.mean([z['cand_diag'][hd][:, km].mean() for z in Z[v]])) if km.any() else float('nan')
                S['per_kind'][f'{v}/{kn}'] = acc
                macros.append((mname(ds, 'edt', v, 'kind', kn), '%.3f' % acc))
            ho = float(np.mean([s_['heldout'][v] for s_ in sides])) if sides and all(v in s_['heldout'] for s_ in sides) else float('nan')
            macros.append((mname(ds, 'edt', v, 'heldout'), '%.3f' % ho))
            S['mean'][f'{v}/heldout'] = ho
            if v == 'jit' and os.path.exists(ep):
                info = json.load(open(ep)); jm = info.get('jit_match', {})
                macros += [(mname(ds, 'edt', 'jitSigma'), '%.2f' % info['sigma']),
                           (mname(ds, 'edt', 'jitTarget'), '%.3f' % jm.get('target', float('nan'))),
                           (mname(ds, 'edt', 'jitAchieved'), '%.3f' % jm.get('achieved', float('nan')))]
                S['jit_match'] = jm
            if v == 'grid' and os.path.exists(ep):
                macros.append((mname(ds, 'edt', 'gridK'), str(json.load(open(ep))['K'])))
        if sides:
            gg = float(np.mean([s_['geometry_floor']['acc_gold'] for s_ in sides]))
            gd = float(np.mean([s_['geometry_floor']['acc_det'] for s_ in sides]))
        else:
            gg = gd = float('nan')
        S['geometry_floor'] = dict(acc_gold=gg, acc_det=gd)
        macros += [(mname(ds, 'edt', 'geomGold'), '%.3f' % gg), (mname(ds, 'edt', 'geomDet'), '%.3f' % gd)]
        # reading strings
        d, lo, hi, _ = diffs[(ds, ('edt', 'Det'), ('det', 'Det'), 'diag')]
        r2b = reading(d, lo, hi, T['band'], 'the candidate family matters for the diagnosis',
                      'plain jackknifing beats the candidate family', 'plain jackknifing suffices for the diagnosis')
        d, lo, hi, _ = diffs[(ds, ('edt', 'Det'), ('grid', 'Det'), 'diag')]
        r7 = reading(d, lo, hi, T['band'], 'cycles still matter for the diagnosis', 'the fixed grid beats the trained heads',
                     'the diagnosis does not need cycles')
        d, lo, hi, _ = diffs[(ds, ('edt', 'Det'), ('jit', 'Det'), 'diag')]
        r2d = reading(*candiffs[(ds, 'edt', 'jit')][:3], T['band'], 'the candidate family beats matched jitter over the search space',
                      'matched jitter beats the candidate family over the search space',
                      'matched boundary noise gives the same invariance over the search space')
        r2c = reading(d, lo, hi, T['band'], 'the candidate family helps even on the detector cycles',
                      'matched jitter beats the family on the detector cycles',
                      'on the detector cycles matched boundary noise suffices; invariance over the search space needs the candidate family')
        S['readings'] = dict(E2b=r2b, E2c=r2c, E2d=r2d, E7=r7)
        macros += [(mname(ds, 'edt', 'eTwoBRead'), r2b), (mname(ds, 'edt', 'eTwoCRead'), r2c), (mname(ds, 'edt', 'eTwoDRead'), r2d),
                   (mname(ds, 'edt', 'eSevenRead'), r7)]
    if not present:
        raise SystemExit('no complete head-variant files under %s/%s' % (root, sub))
    complete = all(ds in present for ds in HYP_DS)
    if sub == 'test' and not complete:
        raise SystemExit('test scoring needs all of %s; found %s' % (HYP_DS, present))
    if not complete:
        print('WARNING: incomplete dataset set %s; hypotheses are scored as FAIL' % present)
    from pv3.edt import view_weights
    vw = view_weights()
    macros += [('EdtViewGold', '%.0f' % (100 * vw['gold'])), ('EdtViewDetector', '%.1f' % (100 * vw['detector'])),
               ('EdtViewPerturb', '%.1f' % (100 * vw['perturb'])), ('EdtViewGrid', '%.1f' % (100 * vw['grid']))]

    # ---- table
    L = table_header()
    for v, k, label in DISP:
        row = []
        for ds, _ in DS:
            for met, _ in TAB_METS:
                if v == 'const':
                    row.append('--' if met in ('deliv', 'df1') else ('%.3f' % summary[ds]['mean']['const/diag'] if ds in summary else '--'))
                else:
                    row.append('%.3f' % means[(ds, v, k, met)] if (ds, v, k, met) in means else '--')
        L.append('%s & %s \\\\' % (label, ' & '.join(row)))
    L += [r'\bottomrule', r'\end{tabular}']
    open(os.path.join(out, 'tab_edt.tex'), 'w').write('\n'.join(L) + '\n')

    # ---- dev: thresholds and statuses to freeze; test: read
    if sub == 'dev' and os.environ.get('PV3_DEV_ALLSEEDS') == '1':
        print('PV3_DEV_ALLSEEDS=1: multi-seed development summary only; edt_thresholds.json NOT written (seed 42 sets it)')
    elif sub == 'dev':
        thr = {'circor_e6_confirmatory': None}
        if 'circor' in present:
            d, lo, hi, _ = diffs[('circor', ('edt', 'ScG'), ('sq', 'ScG'), 'deliv')]
            thr.update(circor_e6_confirmatory=bool(lo > 0), circor_dev=dict(d=d, lo=lo, hi=hi))
        thr['jit_match'] = {ds: summary[ds].get('jit_match', {}) for ds in present}
        json.dump(thr, open(thr_path, 'w'), indent=1)
        print('Part 4 freeze values (copy into PREREGISTRATION.md Part 4):', json.dumps({k: v for k, v in thr.items() if k != 'jit_match'}))

    # ---- hypotheses E1-E6 (text frozen in PREREGISTRATION.md Part 4); E2b and E7 are readings
    def D(ds, a, b, met):
        return diffs[(ds, a, b, met)]
    ED, SQD, JD, DD, GD = ('edt', 'Det'), ('sq', 'Det'), ('jit', 'Det'), ('det', 'Det'), ('grid', 'Det')
    EO, SQO, ESC, EG, SG = ('edt', 'Orc'), ('sq', 'Orc'), ('edt', 'Sc'), ('edt', 'ScG'), ('sq', 'ScG')
    oks, obs = {}, {}
    if complete:
        d, lo, hi, ps = D('sprsound', ED, SQD, 'diag')
        mrd = summary['sprsound']['macro_recall_diff']
        jm = summary['sprsound'].get('jit_match') or {}
        if not jm:
            msg = 'no jitter-match record for SPRSound (edt_train.bat writes it to out/estar_sprsound_%s_jit.json)' % backbone
            if sub == 'test':
                raise SystemExit('refusing to score the test split: ' + msg)
            print('WARNING: ' + msg + '; E2 treated as exploratory')
        if jm and not ('achieved' in jm and 'target' in jm):
            if sub == 'test':
                raise SystemExit('refusing to score the test split: the jitter-match record lacks achieved/target')
            jm = {}
        jit_ok = bool(jm) and abs(jm['achieved'] - jm['target']) <= 0.05
        oks['E1'] = d >= T['e1'] and lo > 0 and all(x > 0 for x in ps) and mrd['d'] >= T['e1_guard']
        obs['E1'] = '%+.3f [%+.3f, %+.3f], seeds %d/%d $>0$, macro %+.3f [%+.3f, %+.3f]' % (d, lo, hi, sum(x > 0 for x in ps), len(ps), mrd['d'], mrd['lo'], mrd['hi'])
        d, lo, hi, ps = candiffs[('sprsound', 'edt', 'det')]
        d_det = D('sprsound', ED, DD, 'diag')[0]
        oks['E2'] = d >= T['e2a'] and lo > 0 and all(x > 0 for x in ps) and d_det >= T['e2_det']
        obs['E2'] = '%+.3f [%+.3f, %+.3f], seeds %d/%d; detector %+.3f%s' % (d, lo, hi, sum(x > 0 for x in ps), len(ps), d_det, '' if jit_ok else ' (jitter match off: exploratory, not counted)')
        oks['E3'] = all(D(ds, EO, SQO, met)[0] >= T['e3'] and D(ds, EO, SQO, met)[1] >= T['e3_lo'] for ds in HYP_DS for met in ('diag', 'df1'))
        obs['E3'] = ', '.join('%+.3f/%+.3f' % (D(ds, EO, SQO, 'diag')[0], D(ds, EO, SQO, 'df1')[0]) for ds in HYP_DS)
        oks['E5'] = all(D(ds, ESC, ED, 'diag')[0] >= T['e5'] and D(ds, ESC, ED, 'diag')[1] >= T['e5_lo'] for ds in HYP_DS)
        obs['E5'] = ', '.join('%+.3f' % D(ds, ESC, ED, 'diag')[0] for ds in HYP_DS)
    else:
        jit_ok = True
        for h, _ in HYP_TEXT:
            oks[h] = False; obs[h] = 'incomplete'
    scored = {h: ok for h, ok in oks.items() if not (h == 'E2' and not jit_ok)}      # an exploratory E2 is printed, not counted
    hyp_rows = list(HYP_TEXT)
    sp_ok = 'sprsound' in present
    reads = {'E2b': ('%+.3f [%+.3f, %+.3f]: %s' % (D('sprsound', ED, DD, 'diag')[:3] + (summary['sprsound']['readings']['E2b'],))) if sp_ok else 'n/a',
             'E2c': ('%+.3f [%+.3f, %+.3f]: %s' % (D('sprsound', ED, JD, 'diag')[:3] + (summary['sprsound']['readings']['E2c'],))) if sp_ok else 'n/a',
             'E2d': ('%+.3f [%+.3f, %+.3f]: %s' % (candiffs[('sprsound', 'edt', 'jit')][:3] + (summary['sprsound']['readings']['E2d'],))) if sp_ok else 'n/a',
             'E4': ('%+.3f [%+.3f, %+.3f]; residual gap %+.3f' % (inter[('sprsound', 'edt')][:3] + (summary['sprsound']['gap']['edt'],))) if sp_ok else 'n/a',
             'E6': (', '.join('%+.3f [%+.3f, %+.3f]' % D(ds_, EG, SG, 'df1')[:3] for ds_ in ('sprsound', 'circor') if ds_ in present)) if sp_ok else 'n/a',
             'E7': ('%+.3f [%+.3f, %+.3f]: %s' % (D('sprsound', ED, GD, 'diag')[:3] + (summary['sprsound']['readings']['E7'],))) if sp_ok else 'n/a'}
    rows = ['%s & %s & %s & %s \\\\' % (h, t, obs[h], (r'\checkmark' if oks[h] else r'$\times$') if h in scored else 'expl.') for h, t in hyp_rows]
    rows += ['%s & %s & %s & -- \\\\' % (h, t, reads[h]) for h, t in READ_TEXT]
    open(os.path.join(out, 'prereg_edt_rows.tex'), 'w').write('%% mode=%s\n' % sub + '\n'.join(rows) + '\n')
    for h, t in hyp_rows:
        print('%-3s %s | %s' % (h, ('PASS' if oks[h] else 'FAIL') if h in scored else 'EXPLORATORY', obs[h]))
    for h, t in READ_TEXT:
        print('%-3s READ | %s' % (h, reads[h]))
    macros += [('EdtHypPass', str(sum(scored.values()))), ('EdtHypTotal', str(len(scored)))]
    summary['hypotheses'] = [dict(h=h, text=t, observed=obs[h], ok=bool(oks[h]), counted=(h in scored)) for h, t in hyp_rows]
    summary['readings'] = reads; summary['thresholds'] = T; summary['mode'] = sub
    seen, lines = set(), []
    for k, v in macros:
        if k in seen:
            continue
        seen.add(k); lines.append('\\newcommand{\\%s}{%s}' % (k, v))
    open(os.path.join(out, 'numbers_edt.tex'), 'w').write('\n'.join(lines) + '\n')
    json.dump(summary, open(os.path.join(out, 'edt_summary.json'), 'w'), indent=1)
    print('wrote tab_edt.tex, %d macros (%s)' % (len(lines), sub))


if __name__ == '__main__':
    main()
