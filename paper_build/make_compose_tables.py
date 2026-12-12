"""Score Part 6 (the composed cascade) from run_compose.py outputs.

  python make_compose_tables.py <out_dir> dev     validation: prints every contrast, writes compose_thresholds.json
                                                  (refused once Part 6 reads FROZEN)
  python make_compose_tables.py <out_dir> test    test: needs the five pre-registered seeds, the thresholds file and
                                                  a Part-6 text that carries this script's scoring hash; writes
                                                  compose_summary.json, numbers_compose.tex, prereg_compose_rows.tex

Every difference is paired within seed on the same recordings, averaged over seeds, with a 95% interval from a
bootstrap that resamples patients (2000 replicates), as in Parts 3-5.
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
from layout import locate  # noqa: E402
import glob
import hashlib
import json
import math
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pv3.metrics import patient_groups, cluster_boot, ci   # noqa: E402

IGN = -100
TEST_SEEDS = [42, 123, 456, 789, 1234]
DS = [('icbhi', 'Icbhi'), ('sprsound', 'Sprsound'), ('circor', 'Circor')]
MARGIN = {'C1': 0.10, 'C2': 0.05, 'C3': 0.05}
NONINF = (-0.03, -0.08)  # C5: point and lower 95% bound of composed minus search-trained heads (as E3, E5)
GUARD_C3 = -0.02        # C3: macro recall, composed minus status quo (point)
DIGITS = dict(zip('0123456789', ['Zero', 'One', 'Two', 'Three', 'Four', 'Five', 'Six', 'Seven', 'Eight', 'Nine']))
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def mname(*parts):
    s = 'Cc' + ''.join(p[:1].upper() + p[1:] for p in parts)
    return ''.join(DIGITS.get(ch, ch) for ch in s)


HASHED = ('make_compose_tables.py', 'run_compose.py', 'pv3/lseg.py', 'pv3/repair.py', 'pv3/data.py', 'pv3/metrics.py',
          'pv3/clf.py', 'pv3/edt.py')


def scoring_hash(base=HERE):
    """Hash of every file the Part-6 method and its scoring depend on (line endings normalised)."""
    h = hashlib.sha256()
    for f in HASHED:
        h.update(f.encode()); h.update(open(locate(base, f), 'rb').read().replace(bytes([13, 10]), bytes([10])))
    return h.hexdigest()[:12]


def macro_recall(y, p):
    cls = [c for c in np.unique(y) if c != IGN]
    return float(np.mean([(p[y == c] == c).mean() for c in cls])) if cls else float('nan')


def load(root, sub, ds):
    files = sorted(glob.glob(os.path.join(root, sub, f'compose_{ds}_seed*.npz')),
                   key=lambda f: int(re.search(r'seed(\d+)', f).group(1)))
    seeds = [int(re.search(r'seed(\d+)', f).group(1)) for f in files]
    return [dict(np.load(f, allow_pickle=True)) for f in files], seeds


def load_sc(root, sub, ds, seeds, idx):
    """Part-3 SC repair findings F1 under status-quo heads: the Part-3 file, else (dev, where Part 3 ran one seed)
    the status-quo variant file of the Part-4 evaluation, which executes the same scorer cells and heads.
    Returns (per-seed arrays, positions in `seeds` they belong to); dev uses the seeds that exist, test needs all."""
    out, pos = [], []
    for j, s in enumerate(seeds):
        f = os.path.join(root, sub, f'method_{ds}_audioset_seed{s}.npz')
        if not os.path.exists(f) and sub != 'test':                 # the Part-4 sq file stands in on dev only
            f = os.path.join(root, sub, f'method_{ds}_audioset-sq_seed{s}.npz')
        if not os.path.exists(f):
            continue
        z = np.load(f, allow_pickle=True)
        if not (z['idx'] == idx).all():
            raise SystemExit('recording order differs between %s and the compose files' % f)
        out.append(z['SC_df1']); pos.append(j)
    return out, pos


def paired(groups, XA, XB, mask):
    ar = np.arange(len(mask))

    def fn(ix):
        return float(np.mean([(a[ix][mask[ix]] - b[ix][mask[ix]]).mean() for a, b in zip(XA, XB)]))
    d = fn(ar); lo, hi = ci(cluster_boot(groups, fn, n_boot=2000, seed=1))
    per = [float((a[mask] - b[mask]).mean()) for a, b in zip(XA, XB)]
    return dict(d=d, lo=lo, hi=hi, per_seed=per)


def paired_macro(groups, y, PA, PB, mask):
    ar = np.arange(len(mask))

    def fn(ix):
        return float(np.mean([macro_recall(y[ix][mask[ix]], a[ix][mask[ix]]) - macro_recall(y[ix][mask[ix]], b[ix][mask[ix]])
                              for a, b in zip(PA, PB)]))
    d = fn(ar); lo, hi = ci(cluster_boot(groups, fn, n_boot=2000, seed=1))
    return dict(d=d, lo=lo, hi=hi)


def prereg_text():
    p = os.environ.get('PV3_PREREG') or os.path.join(HERE, 'docs', 'PREREGISTRATION.md')
    return open(p, encoding='utf-8').read() if os.path.exists(p) else ''


def main():
    """Threshold rule (pre-declared, as Part 3): a hypothesis qualifies if its five-seed validation difference is
    positive with an interval above zero; its threshold is min(margin, 0.5 x the validation point, floored to 0.01);
    a hypothesis that does not qualify is reported only."""
    out, sub = sys.argv[1], sys.argv[2]
    if sub not in ('dev', 'test'):
        raise SystemExit('mode must be dev or test')
    root = os.environ.get('PV3_ROOT', r'C:\Projects\PhaseChainV3')
    os.makedirs(out, exist_ok=True)
    thr_path = os.path.join(out, 'compose_thresholds.json')
    text = prereg_text()
    frozen = '# Part 6 (FROZEN' in text
    if sub == 'dev' and frozen:
        raise SystemExit('Part 6 is FROZEN: the dev mode would rewrite the thresholds; refused.')
    if sub == 'test':
        if not frozen:
            raise SystemExit('refusing to score the test split: Part 6 is not FROZEN.')
        if not os.path.exists(thr_path):
            raise SystemExit('refusing to score the test split: %s is missing.' % thr_path)
        h = scoring_hash()
        if h not in text:
            raise SystemExit('refusing to score the test split: scoring hash %s is not in the Part-6 text '
                             '(the scoring code changed after the freeze).' % h)
        thr = json.load(open(thr_path))
    summary, macros, rows, thr_new = {}, [], [], {}
    for ds, D in DS:
        Z, seeds = load(root, sub, ds)
        if not Z:
            if sub == 'test':
                raise SystemExit('refusing to score the test split: no compose files for %s' % ds)
            print('no %s compose files for %s' % (sub, ds)); continue
        if sub == 'test' and seeds != TEST_SEEDS:
            raise SystemExit('refusing to score %s: seeds %s, the pre-registration needs %s' % (ds, seeds, TEST_SEEDS))
        z0 = Z[0]
        for z in Z:
            assert (z['idx'] == z0['idx']).all(), 'recording order differs across seeds'
        groups = patient_groups(z0['patient'])
        hf = z0['has_find'].astype(bool); y = z0['y']; hd = y != IGN
        comp = bool(z0['composable']); mapok = bool(z0['map_ok'])     # mapok without comp: composed outputs are exploratory
        S = summary[ds] = dict(n=int(len(y)), n_patients=len(groups), seeds=seeds, composable=comp, exploratory_composition=mapok and not comp,
                               acc_map=float(z0['acc_map']), acc_maj=float(z0['acc_maj']), mixed=float(z0['mixed']),
                               mean={}, diff={}, reading={})
        macros += [(mname(D, 'n'), str(len(y))), (mname(D, 'npat'), str(len(groups))),
                   (mname(D, 'gateMap'), '%.3f' % S['acc_map']), (mname(D, 'gateMaj'), '%.3f' % S['acc_maj']),
                   (mname(D, 'gateMixed'), '%.0f' % (100 * S['mixed']))]
        F = {k: [z[k].astype(float) for z in Z] for k in ('cc_f1', 'sq_det_f1', 'edt_det_f1', 'sq_orc_f1', 'tag_orc_f1',
                                                           'cc_rec', 'cc_prec', 'sq_det_rec', 'sq_det_prec')}
        for k, v in F.items():
            S['mean'][k] = float(np.mean([x[hf].mean() for x in v]))
            macros.append((mname(D, k.replace('_', ' ').title().replace(' ', '')), '%.3f' % S['mean'][k]))
        sc, pos = load_sc(root, sub, ds, seeds, z0['idx'])
        if sub == 'test' and len(pos) != len(seeds):
            raise SystemExit('refusing to score %s: Part-3 SC files exist for %d of %d seeds' % (ds, len(pos), len(seeds)))
        tests = {'C1': paired(groups, F['cc_f1'], F['sq_det_f1'], hf)}
        if sc:
            tests['C2'] = paired(groups, [F['cc_f1'][j] for j in pos], [x.astype(float) for x in sc], hf)
            tests['C2']['seeds_used'] = [seeds[j] for j in pos]
            S['mean']['sc_f1'] = float(np.mean([x[hf].mean() for x in sc]))
            macros.append((mname(D, 'ScFOne'), '%.3f' % S['mean']['sc_f1']))
        gap = [(c[hf].mean() - b[hf].mean()) / (o[hf].mean() - b[hf].mean()) if o[hf].mean() - b[hf].mean() > 0.01 else np.nan
               for c, b, o in zip(F['cc_f1'], F['sq_det_f1'], F['sq_orc_f1'])]
        S['reading']['findings_gap_closed'] = float(np.nanmean(gap)) if np.isfinite(gap).any() else float('nan')
        macros.append((mname(D, 'gapClosed'), '%.2f' % S['reading']['findings_gap_closed']))
        if mapok:
            P = {k: [z[k] for z in Z] for k in ('cc_diag', 'onto_diag', 'sq_det_diag', 'edt_det_diag', 'sq_orc_diag',
                                                 'cc_diag_goldseg', 'cc_diag_annot')}
            P['const'] = [np.full(len(y), int(z['const'])) for z in Z]
            A = {k: [(p == y).astype(float) for p in v] for k, v in P.items()}
            for k in A:
                S['mean'][k + '_acc'] = float(np.mean([a[hd].mean() for a in A[k]]))
                S['mean'][k + '_macro'] = float(np.mean([macro_recall(y[hd], p[hd]) for p in P[k]]))
                nm = k.replace('_', ' ').title().replace(' ', '')
                macros += [(mname(D, nm, 'acc'), '%.3f' % S['mean'][k + '_acc']), (mname(D, nm, 'macro'), '%.3f' % S['mean'][k + '_macro'])]
            tests['C3'] = paired(groups, A['cc_diag'], A['sq_det_diag'], hd)
            tests['C3']['guard'] = paired_macro(groups, y, P['cc_diag'], P['sq_det_diag'], hd)
            tests['C4'] = paired(groups, A['cc_diag'], A['const'], hd)
            tests['C5'] = paired(groups, A['cc_diag'], A['edt_det_diag'], hd)
            tests['C6'] = paired(groups, A['cc_diag'], A['onto_diag'], hd)
            # C7: executed blame of each composed error (pooled over seeds): fixed by annotated units with the
            # tagger's labels -> segmentation; else fixed by annotated presence -> labelling; else -> the rule
            wrong = seg = lab = 0
            for a, g, n in zip(A['cc_diag'], A['cc_diag_goldseg'], A['cc_diag_annot']):
                w = hd & (a == 0)
                wrong += int(w.sum()); seg += int((w & (g == 1)).sum()); lab += int((w & (g == 0) & (n == 1)).sum())
            # same, with the annotation rule (not the consumer fitted on soft presence) for the last substitution
            lab2 = sum(int((hd & (a == 0) & (g == 0) & (o == y)).sum()) for a, g, o in zip(A['cc_diag'], A['cc_diag_goldseg'],
                                                                                        [z['onto_diag_annot'] for z in Z]))
            S['reading']['blame'] = dict(errors=wrong, segmentation=seg / max(wrong, 1), labelling=lab / max(wrong, 1),
                                         rule=(wrong - seg - lab) / max(wrong, 1), labelling_annotation_rule=lab2 / max(wrong, 1),
                                         rule_annotation_rule=(wrong - seg - lab2) / max(wrong, 1))
            for k in ('segmentation', 'labelling', 'rule'):
                macros.append((mname(D, 'blame', k), '%.0f' % (100 * S['reading']['blame'][k])))
        for h, r in tests.items():
            S['diff'][h] = r
            base = mname(D, h)
            macros += [(base, '%+.3f' % r['d']), (base + 'Lo', '%+.3f' % r['lo']), (base + 'Hi', '%+.3f' % r['hi'])]
            if 'per_seed' in r:
                macros += [(base + 'Seeds', ', '.join('%+.3f' % x for x in r['per_seed'])),
                           (base + 'Signs', '%d/%d' % (sum(x > 0 for x in r['per_seed']), len(r['per_seed'])))]
            if 'guard' in r:
                macros += [(base + 'Guard', '%+.3f' % r['guard']['d'])]
        # thresholds (dev) / verdicts (test)
        for h in ('C1', 'C2', 'C3'):
            if h not in tests or (h == 'C3' and not comp):
                continue
            r = tests[h]
            if sub == 'dev':
                q = r['d'] > 0 and r['lo'] > 0
                t = min(MARGIN[h], math.floor(50 * r['d']) / 100) if q else None
                thr_new[f'{ds}/{h}'] = dict(qualifies=q, t=t, dev_point=r['d'], dev_lo=r['lo'])
            else:
                spec = thr.get(f'{ds}/{h}')
                if spec is None or not spec['qualifies']:
                    verdict = 'reported'
                else:
                    ok = r['d'] >= spec['t'] and r['lo'] > 0
                    if h in ('C1', 'C3'):
                        ok = ok and all(x > 0 for x in r['per_seed'])
                    if h == 'C3':
                        ok = ok and r['guard']['d'] >= GUARD_C3
                    verdict = 'PASS' if ok else 'FAIL'
                r['verdict'] = verdict
                rows.append((h, ds, verdict, r))
        if sub == 'test' and comp:
            for h, ok in (('C4', tests['C4']['lo'] > 0),
                          ('C5', tests['C5']['d'] >= NONINF[0] and tests['C5']['lo'] >= NONINF[1])):
                tests[h]['verdict'] = 'PASS' if ok else 'FAIL'
                rows.append((h, ds, tests[h]['verdict'], tests[h]))
        print('\n=== %s (%s, %d recordings, %d patients, seeds %s) composable=%s%s (map %.3f vs majority %.3f, mixed %.3f)'
              % (ds, sub, len(y), len(groups), seeds, comp, ' [composition exploratory]' if mapok and not comp else '',
                 S['acc_map'], S['acc_maj'], S['mixed']))
        print('  findings F1: composed %.3f | sq det %.3f | edt det %.3f | sq orc %.3f | tagger on annotated units %.3f | gap closed %.2f'
              % (S['mean']['cc_f1'], S['mean']['sq_det_f1'], S['mean']['edt_det_f1'], S['mean']['sq_orc_f1'], S['mean']['tag_orc_f1'],
                 S['reading']['findings_gap_closed']) + (' | SC %.3f' % S['mean']['sc_f1'] if 'sc_f1' in S['mean'] else ''))
        if mapok:
            print('  diagnosis acc/macroR: ' + ' | '.join('%s %.3f/%.3f' % (k, S['mean'][k + '_acc'], S['mean'][k + '_macro'])
                                                         for k in ('cc_diag', 'onto_diag', 'const', 'sq_det_diag', 'edt_det_diag',
                                                                   'sq_orc_diag', 'cc_diag_goldseg', 'cc_diag_annot')))
            print('  blame of composed errors: %s' % json.dumps({k: (round(v, 3) if isinstance(v, float) else v)
                                                                 for k, v in S['reading']['blame'].items()}))
        for h, r in tests.items():
            print('  %s %+.3f [%+.3f, %+.3f]%s%s%s' % (h, r['d'], r['lo'], r['hi'],
                  ' seeds ' + ' '.join('%+.3f' % x for x in r['per_seed']) if 'per_seed' in r else '',
                  ' guard %+.3f [%+.3f, %+.3f]' % (r['guard']['d'], r['guard']['lo'], r['guard']['hi']) if 'guard' in r else '',
                  ('  -> ' + r['verdict']) if 'verdict' in r else ''))
    if sub == 'dev':
        json.dump(thr_new, open(thr_path, 'w'), indent=1)
        print('\nthresholds written to %s:\n%s' % (thr_path, json.dumps(thr_new, indent=1)))
        print('scoring hash (for the Part-6 text): %s' % scoring_hash())
        return
    H = []                                   # one scorecard entry per hypothesis: passes iff every scored dataset passes
    for h in ('C1', 'C2', 'C3', 'C4', 'C5'):
        vs = [(ds, v) for hh, ds, v, _ in rows if hh == h and v != 'reported']
        if vs:
            H.append(dict(h=h, ok=all(v == 'PASS' for _, v in vs), datasets={ds: v for ds, v in vs}))
    summary['hypotheses'] = H
    json.dump(summary, open(os.path.join(out, 'compose_summary.json'), 'w'), indent=1)
    with open(os.path.join(out, 'numbers_compose.tex'), 'w') as f:
        for k, v in macros:
            f.write('\\newcommand{\\%s}{%s}\n' % (k, v))
    with open(os.path.join(out, 'prereg_compose_rows.tex'), 'w') as f:
        for h, ds, verdict, r in rows:
            f.write('%s & %s & %+.3f [%+.3f, %+.3f] & %s \\\\\n' % (h, ds, r['d'], r['lo'], r['hi'], verdict))
    print('\nPart 6 verdicts:', ', '.join('%s/%s %s' % (h, ds, v) for h, ds, v, _ in rows))


if __name__ == '__main__':
    main()
