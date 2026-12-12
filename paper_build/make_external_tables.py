"""Score Part 7 (external replication of the frozen Part-6 cascade on SPRSound BioCAS 2023/2024/2025).

  python make_external_tables.py <out_dir>
      Needs ext/external_seed{42,123,456,789,1234}.npz, Part 7 FROZEN and its hash in the Part-7 text.
      Writes external_summary.json, numbers_external.tex (prefix Ext), prereg_external_rows.tex.

Thresholds are fixed in the Part-7 text (no development data exists for these sets): X1 findings F1 composed minus
status quo >= +0.10, CI > 0, five seeds > 0, on EACH set; X2 2023 diagnosis accuracy composed minus status quo
>= +0.05, CI > 0, five seeds > 0, macro-recall guard >= -0.02; X3 2023 composed minus the majority constant, CI > 0;
X4 2023 composed minus search-trained heads, point >= -0.03 and lower bound >= -0.08.
Pairing, seed averaging and the 2000-replicate patient-cluster bootstrap are those of make_compose_tables.py,
applied within each external set.
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import glob
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pv3.metrics import patient_groups                               # noqa: E402
from make_compose_tables import paired, paired_macro, macro_recall   # noqa: E402
from run_external import external_hash, HERE                         # noqa: E402

IGN = -100
TEST_SEEDS = [42, 123, 456, 789, 1234]
SETS = ['2023', '2024', '2025']
T_X1, T_X2, GUARD, NONINF = 0.10, 0.05, -0.02, (-0.03, -0.08)
DIGITS = dict(zip('0123456789', ['Zero', 'One', 'Two', 'Three', 'Four', 'Five', 'Six', 'Seven', 'Eight', 'Nine']))


def mname(*parts):
    s = 'Ext' + ''.join(p[:1].upper() + p[1:] for p in parts)
    return ''.join(DIGITS.get(ch, ch) for ch in s)


def main():
    out = sys.argv[1]
    root = os.environ.get('PV3_ROOT', r'C:\Projects\PhaseChainV3')
    prereg = os.environ.get('PV3_PREREG') or os.path.join(HERE, 'docs', 'PREREGISTRATION.md')
    text = open(prereg, encoding='utf-8').read()
    m = re.search(r'# Part 7 \(FROZEN', text)
    if m is None or external_hash() not in text[m.start():]:
        raise SystemExit('refusing to score: Part 7 not FROZEN or hash %s not in its text' % external_hash())
    files = sorted(glob.glob(os.path.join(root, 'ext', 'external_seed*.npz')), key=lambda f: int(re.search(r'seed(\d+)', f).group(1)))
    seeds = [int(re.search(r'seed(\d+)', f).group(1)) for f in files]
    if seeds != TEST_SEEDS:
        raise SystemExit('refusing to score: seeds %s, need %s' % (seeds, TEST_SEEDS))
    Z = [dict(np.load(f, allow_pickle=True)) for f in files]
    for z in Z:
        assert (z['idx'] == Z[0]['idx']).all()
    os.makedirs(out, exist_ok=True)
    summary, macros, rows = {}, [], []
    for yr in SETS:
        sel = Z[0]['ext_set'] == yr
        if not sel.any():
            raise SystemExit('no recordings for set %s' % yr)
        Zs = [{k: (v[sel] if isinstance(v, np.ndarray) and v.shape[:1] == sel.shape else v) for k, v in z.items()} for z in Z]
        z0 = Zs[0]
        groups = patient_groups(z0['patient'])
        hf = z0['has_find'].astype(bool); y = z0['y']; hd = y != IGN
        S = summary[yr] = dict(n=int(sel.sum()), n_patients=len(groups), n_find=int(hf.sum()), n_diag=int(hd.sum()),
                               mean={}, diff={}, reading={})
        macros += [(mname(yr, 'n'), str(int(sel.sum()))), (mname(yr, 'npat'), str(len(groups))),
                   (mname(yr, 'nfind'), str(int(hf.sum()))), (mname(yr, 'ndiag'), str(int(hd.sum())))]
        F = {k: [z[k].astype(float) for z in Zs] for k in ('cc_f1', 'sq_det_f1', 'edt_det_f1', 'sq_orc_f1', 'tag_orc_f1')}
        for k, v in F.items():
            S['mean'][k] = float(np.mean([x[hf].mean() for x in v]))
            macros.append((mname(yr, k.replace('_', ' ').title().replace(' ', '')), '%.3f' % S['mean'][k]))
        tests = {'X1': paired(groups, F['cc_f1'], F['sq_det_f1'], hf)}
        r = tests['X1']
        r['verdict'] = 'PASS' if (r['d'] >= T_X1 and r['lo'] > 0 and all(x > 0 for x in r['per_seed'])) else 'FAIL'
        if hd.sum() > 0:
            P = {k: [z[k] for z in Zs] for k in ('cc_diag', 'onto_diag', 'sq_det_diag', 'edt_det_diag', 'sq_orc_diag',
                                                  'cc_diag_goldseg', 'cc_diag_annot', 'onto_diag_annot')}
            P['const'] = [np.full(len(y), int(z['const'])) for z in Zs]
            A = {k: [(p == y).astype(float) for p in v] for k, v in P.items()}
            for k in A:
                S['mean'][k + '_acc'] = float(np.mean([a[hd].mean() for a in A[k]]))
                S['mean'][k + '_macro'] = float(np.mean([macro_recall(y[hd], p[hd]) for p in P[k]]))
                nm = k.replace('_', ' ').title().replace(' ', '')
                macros += [(mname(yr, nm, 'acc'), '%.3f' % S['mean'][k + '_acc']), (mname(yr, nm, 'macro'), '%.3f' % S['mean'][k + '_macro'])]
            tests['X2'] = paired(groups, A['cc_diag'], A['sq_det_diag'], hd)
            tests['X2']['guard'] = paired_macro(groups, y, P['cc_diag'], P['sq_det_diag'], hd)
            tests['X3'] = paired(groups, A['cc_diag'], A['const'], hd)
            tests['X4'] = paired(groups, A['cc_diag'], A['edt_det_diag'], hd)
            tests['X5'] = paired(groups, A['cc_diag'], A['onto_diag'], hd)                 # reading (as C6)
            r = tests['X2']
            r['verdict'] = 'PASS' if (r['d'] >= T_X2 and r['lo'] > 0 and all(x > 0 for x in r['per_seed'])
                                      and r['guard']['d'] >= GUARD) else 'FAIL'
            tests['X3']['verdict'] = 'PASS' if tests['X3']['lo'] > 0 else 'FAIL'
            tests['X4']['verdict'] = 'PASS' if (tests['X4']['d'] >= NONINF[0] and tests['X4']['lo'] >= NONINF[1]) else 'FAIL'
            wrong = seg = lab = lab2 = 0
            for a, g, n, o in zip(A['cc_diag'], A['cc_diag_goldseg'], A['cc_diag_annot'], A['onto_diag_annot']):
                w = hd & (a == 0)
                wrong += int(w.sum()); seg += int((w & (g == 1)).sum())
                lab += int((w & (g == 0) & (n == 1)).sum()); lab2 += int((w & (g == 0) & (o == 1)).sum())
            S['reading']['blame'] = dict(errors=wrong, segmentation=seg / max(wrong, 1), labelling=lab / max(wrong, 1),
                                         rule=(wrong - seg - lab) / max(wrong, 1), labelling_annotation_rule=lab2 / max(wrong, 1),
                                         rule_annotation_rule=(wrong - seg - lab2) / max(wrong, 1))
            for k in ('errors', 'segmentation', 'labelling', 'rule', 'rule_annotation_rule'):
                v = S['reading']['blame'][k]
                macros.append((mname(yr, 'blame', k.replace('_', ' ').title().replace(' ', '')), str(v) if k == 'errors' else '%.0f' % (100 * v)))
        for h, r in tests.items():
            S['diff'][h] = r
            base = mname(yr, h)
            macros += [(base, '%+.3f' % r['d']), (base + 'Lo', '%+.3f' % r['lo']), (base + 'Hi', '%+.3f' % r['hi'])]
            if 'per_seed' in r:
                macros += [(base + 'Seeds', ', '.join('%+.3f' % x for x in r['per_seed'])),
                           (base + 'Signs', '%d/%d' % (sum(x > 0 for x in r['per_seed']), len(r['per_seed'])))]
            if 'guard' in r:
                macros += [(base + 'Guard', '%+.3f' % r['guard']['d']), (base + 'GuardLo', '%+.3f' % r['guard']['lo']),
                           (base + 'GuardHi', '%+.3f' % r['guard']['hi'])]
            if 'verdict' in r:
                rows.append((h, yr, r['verdict'], r))
        print('\n=== BioCAS %s: %d recordings, %d patients (findings %d, record-labelled %d)' % (yr, sel.sum(), len(groups), hf.sum(), hd.sum()))
        print('  findings F1: composed %.3f | sq det %.3f | edt det %.3f | sq annotated %.3f | tagger on annotated units %.3f'
              % tuple(S['mean'][k] for k in ('cc_f1', 'sq_det_f1', 'edt_det_f1', 'sq_orc_f1', 'tag_orc_f1')))
        if hd.sum() > 0:
            print('  diagnosis acc/macroR: ' + ' | '.join('%s %.3f/%.3f' % (k, S['mean'][k + '_acc'], S['mean'][k + '_macro'])
                                                         for k in ('cc_diag', 'onto_diag', 'const', 'sq_det_diag', 'edt_det_diag',
                                                                   'sq_orc_diag', 'cc_diag_goldseg', 'cc_diag_annot')))
            print('  blame: %s' % json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in S['reading']['blame'].items()}))
        for h, r in tests.items():
            print('  %s %+.3f [%+.3f, %+.3f] seeds %s%s%s' % (h, r['d'], r['lo'], r['hi'], ' '.join('%+.3f' % x for x in r['per_seed']),
                  ' guard %+.3f [%+.3f, %+.3f]' % (r['guard']['d'], r['guard']['lo'], r['guard']['hi']) if 'guard' in r else '',
                  '  -> ' + r['verdict'] if 'verdict' in r else ''))
    H = []
    for h in ('X1', 'X2', 'X3', 'X4'):
        vs = [(yr, v) for hh, yr, v, _ in rows if hh == h]
        H.append(dict(h=h, ok=bool(vs) and all(v == 'PASS' for _, v in vs), sets={yr: v for yr, v in vs}))
    summary['hypotheses'] = H
    json.dump(summary, open(os.path.join(out, 'external_summary.json'), 'w'), indent=1)
    with open(os.path.join(out, 'numbers_external.tex'), 'w') as f:
        for k, v in macros:
            f.write('\\newcommand{\\%s}{%s}\n' % (k, v))
    with open(os.path.join(out, 'prereg_external_rows.tex'), 'w') as f:
        for h, yr, verdict, r in rows:
            f.write('%s & BioCAS %s & %+.3f [%+.3f, %+.3f] & %s \\\\\n' % (h, yr, r['d'], r['lo'], r['hi'], verdict))
    print('\nPart 7 verdicts:', ', '.join('%s %s' % (h['h'], 'PASS' if h['ok'] else 'FAIL') for h in H))


if __name__ == '__main__':
    main()
