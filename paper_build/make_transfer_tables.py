"""Score Part 9 (PhaseChain against a strong whole-recording classifier; cross-dataset transfer as readings).

  python make_transfer_tables.py dev    validation targets: prints every contrast, writes transfer/paper_out/
                                        transfer_thresholds.json by the pre-declared rule (refused once Part 9 is FROZEN)
  python make_transfer_tables.py test   test targets (SPRSound 2022 inter-patient test, SPRSound BioCAS 2023 test, HF_Lung
                                        test): needs Part 9 FROZEN with this Part's hash, five seeds; writes
                                        transfer_summary.json, numbers_transfer.tex (prefix Tr), prereg_transfer_rows.tex

Hypotheses (in-domain, record-label accuracy, PhaseChain minus the clip classifier, both trained on the target's own FIT):
  B-HF   on the HF_Lung test           B-SPR22 on the SPRSound 2022 test     B-SPR23 on the SPRSound 2023 test
Rule (pre-declared): if the five-seed validation difference on the matching validation target (HF VAL for B-HF, SPRSound
VAL for both SPRSound tests) is positive with CI > 0, the test hypothesis is superiority (CI > 0); otherwise it is
non-inferiority (point >= -0.03 and lower 95% bound >= -0.08), as E3/E5/C5.
Readings: macro recall of every arm; transfer (models trained on the other dataset) for PhaseChain, clip, status quo and
the source constant, in accuracy and macro recall; PhaseChain transfer minus clip transfer with intervals.
Pairing within seed; 2000-replicate bootstrap over the target's patients (clusters on HF_Lung).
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

IGN = -100
TEST_SEEDS = [42, 123, 456, 789, 1234]
TR = os.environ.get('PV3_TR_ROOT', r'C:\Projects\PhaseChainV3\transfer')
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEV2TEST = {'hfval': ['hf'], 'sprval': ['spr2022', 'spr2023']}
V3 = r'C:\Projects\PhaseChainV3'


def earlier_pc(t, seed):
    """PhaseChain's own-dataset test predictions from Parts 6-8 (same models, seeds and FIT), for the reproduction check."""
    try:
        if t == 'spr2022':
            return np.load(os.path.join(V3, 'test', f'compose_sprsound_seed{seed}.npz'))['cc_diag']
        if t == 'spr2023':
            z = np.load(os.path.join(V3, 'ext', f'external_seed{seed}.npz'), allow_pickle=True)
            return z['cc_diag'][z['ext_set'] == '2023']
        if t == 'hf':
            return np.load(os.path.join(V3, 'hf', 'test', f'hf_seed{seed}.npz'))['cc_diag']
    except FileNotFoundError:
        return None
    return None
NAMES = {'hf': 'BHF', 'spr2022': 'BSPRTwentyTwo', 'spr2023': 'BSPRTwentyThree'}
NONINF = (-0.03, -0.08)
DIG = dict(zip('0123456789', ['Zero', 'One', 'Two', 'Three', 'Four', 'Five', 'Six', 'Seven', 'Eight', 'Nine']))


def mname(*p):
    s = 'Tr' + ''.join(x[:1].upper() + x[1:] for x in p)
    return ''.join(c for c in ''.join(DIG.get(ch, ch) for ch in s) if c.isalpha() and c.isascii())


def main():
    sub = sys.argv[1]
    if sub not in ('dev', 'test'):
        raise SystemExit('mode must be dev or test')
    import run_transfer as RT
    out = os.path.join(TR, 'paper_out'); os.makedirs(out, exist_ok=True)
    thr_path = os.path.join(out, 'transfer_thresholds.json')
    text = open(os.environ.get('PV3_PREREG') or os.path.join(HERE, 'docs', 'PREREGISTRATION.md'), encoding='utf-8').read()
    m9 = re.search(r'# Part 9 \(FROZEN', text)
    if sub == 'dev' and m9:
        raise SystemExit('Part 9 is FROZEN: the dev mode would rewrite the thresholds; refused.')
    if sub == 'test':
        if not m9 or RT.part9_hash() not in text[m9.start():]:
            raise SystemExit('refusing to score: Part 9 not FROZEN or hash %s not in its text' % RT.part9_hash())
        thr = json.load(open(thr_path))
    fs = sorted(glob.glob(os.path.join(TR, sub, 'tr_seed*.npz')), key=lambda f: int(re.search(r'seed(\d+)', f).group(1)))
    seeds = [int(re.search(r'seed(\d+)', f).group(1)) for f in fs]
    if sub == 'test' and seeds != TEST_SEEDS:
        raise SystemExit('refusing to score: seeds %s' % seeds)
    Z = [dict(np.load(f, allow_pickle=True)) for f in fs]
    targets = sorted({k[:-2] for k in Z[0] if k.endswith('_y')})
    if sub == 'test':
        if set(targets) != set(NAMES):
            raise SystemExit('refusing to score: targets %s' % targets)
        for z in Z:
            if str(z.get('part9_hash', '')) != RT.part9_hash():
                raise SystemExit('refusing to score: an output was written under another Part-9 hash')
    S, mac, rows, thr_new = {}, [], [], {}
    for t in targets:
        y = Z[0][f'{t}_y']; ok = y != IGN
        for z in Z:
            assert (z[f'{t}_y'] == y).all() and (z[f'{t}_idx'] == Z[0][f'{t}_idx']).all()
        groups = patient_groups(Z[0][f'{t}_patient'])
        P = {a: [z[f'{t}_{a}'] for z in Z] for a in ('pc', 'clip', 'sq', 'const', 'pc_own', 'clip_own', 'const_own')}
        A = {a: [(p == y).astype(float) for p in v] for a, v in P.items()}
        T = S[t] = dict(n=int(ok.sum()), n_clusters=len(groups), mean={}, diff={})
        for a in P:
            T['mean'][a + '_acc'] = float(np.mean([x[ok].mean() for x in A[a]]))
            T['mean'][a + '_macro'] = float(np.mean([macro_recall(y[ok], p[ok]) for p in P[a]]))
        if sub == 'test':                                       # reproduction of PhaseChain's earlier test predictions
            agree = []
            for z, s_ in zip(Z, seeds):
                e = earlier_pc(t, s_)
                if e is not None and len(e) == len(y):
                    agree.append(float((e == z[f'{t}_pc_own']).mean()))
            T['reproduction_agreement'] = agree
            mac.append((mname(NAMES[t], 'reproduced'), '%.3f' % (np.mean(agree) if agree else float('nan'))))
        T['diff']['B'] = paired(groups, A['pc_own'], A['clip_own'], ok)
        T['diff']['B']['macro'] = paired_macro(groups, y, P['pc_own'], P['clip_own'], ok)
        T['diff']['transfer_pc_clip'] = paired(groups, A['pc'], A['clip'], ok)
        T['diff']['transfer_pc_clip']['macro'] = paired_macro(groups, y, P['pc'], P['clip'], ok)
        tn = NAMES.get(t, t)
        for a in P:
            nm = a.replace('_', ' ').title().replace(' ', '')
            mac += [(mname(tn, nm, 'acc'), '%.3f' % T['mean'][a + '_acc']), (mname(tn, nm, 'macro'), '%.3f' % T['mean'][a + '_macro'])]
        for k, r in T['diff'].items():
            base = mname(tn, 'transfer' if k.startswith('transfer') else 'own')
            mac += [(base, '%+.3f' % r['d']), (base + 'Lo', '%+.3f' % r['lo']), (base + 'Hi', '%+.3f' % r['hi']),
                    (base + 'Signs', '%d/%d' % (sum(x > 0 for x in r['per_seed']), len(r['per_seed']))),
                    (base + 'Macro', '%+.3f' % r['macro']['d']), (base + 'MacroLo', '%+.3f' % r['macro']['lo']),
                    (base + 'MacroHi', '%+.3f' % r['macro']['hi'])]
        if sub == 'dev' and t in DEV2TEST:
            r = T['diff']['B']; sup = r['d'] > 0 and r['lo'] > 0
            for tt in DEV2TEST[t]:
                thr_new[tt] = dict(kind='superiority' if sup else 'non-inferiority', dev_target=t, dev=r['d'], dev_lo=r['lo'], dev_hi=r['hi'])
        if sub == 'test':
            spec = thr[t]; r = T['diff']['B']
            ok_ = r['lo'] > 0 if spec['kind'] == 'superiority' else (r['d'] >= NONINF[0] and r['lo'] >= NONINF[1])
            r['verdict'] = 'PASS' if ok_ else 'FAIL'; r['kind'] = spec['kind']
            rows.append((NAMES[t], t, r))
        print('\n=== %s (%s): %d recordings, %d clusters' % (t, sub, ok.sum(), len(groups)))
        print('  acc/macroR: ' + ' | '.join('%s %.3f/%.3f' % (a, T['mean'][a + '_acc'], T['mean'][a + '_macro']) for a in P))
        for k, r in T['diff'].items():
            print('  %s %+.3f [%+.3f, %+.3f] seeds %s | macro %+.3f [%+.3f, %+.3f]%s' % (
                k, r['d'], r['lo'], r['hi'], ' '.join('%+.3f' % x for x in r['per_seed']), r['macro']['d'], r['macro']['lo'],
                r['macro']['hi'], ('  -> %s (%s)' % (r['verdict'], r['kind'])) if 'verdict' in r else ''))
    if sub == 'dev':
        json.dump(thr_new, open(thr_path, 'w'), indent=1)
        print('\nthresholds -> %s\n%s\nPart-9 hash: %s' % (thr_path, json.dumps(thr_new, indent=1), RT.part9_hash()))
        return
    S['hypotheses'] = [dict(h=n, ok=r['verdict'] == 'PASS', kind=r['kind']) for n, _, r in rows]
    S['part9_hash'] = RT.part9_hash()
    json.dump(S, open(os.path.join(out, 'transfer_summary.json'), 'w'), indent=1)
    with open(os.path.join(out, 'numbers_transfer.tex'), 'w') as f:
        for k, v in mac:
            f.write(chr(92) + 'newcommand{' + chr(92) + '%s}{%s}\n' % (k, v))
    with open(os.path.join(out, 'prereg_transfer_rows.tex'), 'w') as f:
        for n, t, r in rows:
            f.write('%s & %s & %+.3f [%+.3f, %+.3f] & %s \\\\\n' % (n, t, r['d'], r['lo'], r['hi'], r['verdict']))
    print('\nPart 9 verdicts:', ', '.join('%s %s (%s)' % (n, r['verdict'], r['kind']) for n, _, r in rows))


if __name__ == '__main__':
    main()
