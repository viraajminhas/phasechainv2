"""Score Part 8 (PhaseChain on HF_Lung_V1) from run_hf.py and anchor_hf.py outputs.

  python make_hf_tables.py dev     validation: prints every contrast, writes hf/paper_out/hf_thresholds.json (refused once
                                   Part 8 reads FROZEN)
  python make_hf_tables.py test    test: needs Part 8 FROZEN with this Part's hash, the thresholds file and five seeds;
                                   writes hf/paper_out/hf_summary.json, numbers_hf.tex (prefix Hf), prereg_hf_rows.tex

Paired within seed on the same recordings, averaged over seeds; 95% intervals from 2000 bootstrap replicates that resample
CLUSTERS (recording date x device, the dataset's only subject proxy). Hypotheses (thresholds by the Part-3 rule from the
five-seed validation run where marked t; otherwise fixed):
  P1 (co-primary)  per recording, the detector's local error (share of annotated units reached by no detector cycle at
                   IoU >= 0.5) is a poor predictor of whether executed substitution (detector cycles -> annotated units,
                   status-quo heads) changes the record label: the seed-averaged AUROC's 95% interval lies inside
                   (0.25, 0.75) (two-sided: neither a strong positive nor a strong inverse link)
  P2 (co-primary)  record-label accuracy, PhaseChain (composed) minus status quo (det): point >= t, CI > 0, 5/5 seeds > 0;
                   guard: macro recall difference >= -0.02 (point)
  P3 (co-primary)  PhaseChain minus the majority constant: CI > 0
  P4 (secondary)   inhalation event F1 (HF_Lung_V2 rule) >= t, lower bound > 0; t = min(0.80, validation point - 0.05,
                   floored to 0.01) (not the Part-3 rule)
  P5 (secondary)   PhaseChain minus the audio-blind geometry twin: CI > 0
  P6 (secondary)   findings F1, PhaseChain minus status quo (det): point >= t, CI > 0
  P7 (secondary)   PhaseChain minus status-quo heads on the learned units (lrn): CI > 0 (the consumer, same units)
Readings: local-vs-consequence shares; signed two-step Shapley blame (annotation rule as consumer) with errors fixed and
introduced; ordered executed blame (Part 6 C7); oracle gap; macro recall of every arm; event and segment F1 of every class
against the published values; Littmann-only (steth_) sign agreement of P2 and P3.
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import glob
import json
import math
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pv3.metrics import patient_groups, cluster_boot, ci, auroc       # noqa: E402
from make_compose_tables import paired, paired_macro, macro_recall   # noqa: E402

IGN = -100
TEST_SEEDS = [42, 123, 456, 789, 1234]
MARGIN = {'P2': 0.05, 'P4': 0.80, 'P6': 0.10}
GUARD, AUC_MAX = -0.02, 0.75
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HFR = os.environ.get('PV3_HF_ROOT', r'C:\Projects\PhaseChainV3\hf')
PUBLISHED = {'I': (0.856, 0.822), 'E': (0.671, 0.656), 'CAS': (0.522, 0.625), 'DAS': (0.595, 0.711)}   # V2 on V1 test: event, segment
DIG = dict(zip('0123456789', ['Zero', 'One', 'Two', 'Three', 'Four', 'Five', 'Six', 'Seven', 'Eight', 'Nine']))


def mname(*p):
    s = 'Hf' + ''.join(x[:1].upper() + x[1:] for x in p)
    s = ''.join(DIG.get(c, c) for c in s)
    return ''.join(c for c in s if c.isalpha() and c.isascii())          # LaTeX macro names: letters only


def load(sub, stem):
    fs = sorted(glob.glob(os.path.join(HFR, sub, f'{stem}_seed*.npz')), key=lambda f: int(re.search(r'seed(\d+)', f).group(1)))
    return [dict(np.load(f, allow_pickle=True)) for f in fs], [int(re.search(r'seed(\d+)', f).group(1)) for f in fs]


def main():
    sub = sys.argv[1]
    if sub not in ('dev', 'test'):
        raise SystemExit('mode must be dev or test')
    import run_hf
    out = os.path.join(HFR, 'paper_out'); os.makedirs(out, exist_ok=True)
    thr_path = os.path.join(out, 'hf_thresholds.json')
    text = open(os.environ.get('PV3_PREREG') or os.path.join(HERE, 'docs', 'PREREGISTRATION.md'), encoding='utf-8').read()
    m8 = re.search(r'# Part 8 \(FROZEN', text)
    if sub == 'dev' and m8:
        raise SystemExit('Part 8 is FROZEN: the dev mode would rewrite the thresholds; refused.')
    if sub == 'test':
        if not m8 or run_hf.part8_hash() not in text[m8.start():]:
            raise SystemExit('refusing to score: Part 8 not FROZEN or hash %s not in its text' % run_hf.part8_hash())
        thr = json.load(open(thr_path))
    Z, seeds = load(sub, 'hf'); A, aseeds = load(sub, 'anchor')
    if sub == 'test' and (seeds != TEST_SEEDS or aseeds != TEST_SEEDS):
        raise SystemExit('refusing to score: seeds %s / %s' % (seeds, aseeds))
    z0 = Z[0]
    for z in Z:
        assert (z['idx'] == z0['idx']).all() and (z['y'] == z0['y']).all(), 'recordings or labels differ across seeds'
    for a in A:
        assert (a['idx'] == z0['idx']).all(), 'anchor and runner evaluated different recordings'
    groups = patient_groups(z0['patient']); y = z0['y']; hd = y != IGN; hf = z0['has_find'].astype(bool)
    n = len(y); ar = np.arange(n)
    S = dict(n=int(n), n_clusters=len(groups), seeds=seeds, mean={}, diff={}, reading={})
    mac = [(mname('n'), str(n)), (mname('nclusters'), str(len(groups)))]
    arms = ('cc', 'det', 'lrn', 'orc', 'geo')
    P = {a: [z[f'{a}_diag'] for z in Z] for a in arms}
    P['const'] = [np.full(n, int(z['const'])) for z in Z]
    Acc = {a: [(p == y).astype(float) for p in v] for a, v in P.items()}
    for a in Acc:
        S['mean'][a + '_acc'] = float(np.mean([x[hd].mean() for x in Acc[a]]))
        S['mean'][a + '_macro'] = float(np.mean([macro_recall(y[hd], p[hd]) for p in P[a]]))
        mac += [(mname(a, 'acc'), '%.3f' % S['mean'][a + '_acc']), (mname(a, 'macro'), '%.3f' % S['mean'][a + '_macro'])]
    for a in ('cc', 'det', 'lrn', 'orc'):
        S['mean'][a + '_f1'] = float(np.mean([z[f'{a}_f1'][hf].mean() for z in Z]))
        mac.append((mname(a, 'fOne'), '%.3f' % S['mean'][a + '_f1']))
    T = {}
    # P1: AUROC of local error for 'label changed by executed substitution'
    LE = z0['det_unreached']; okl = np.isfinite(LE) & hd
    CH = [(z['det_diag'] != z['orc_diag']).astype(float) for z in Z]

    def fn_auc(ix):
        ix = ix[okl[ix]]
        return float(np.nanmean([auroc(c[ix], LE[ix]) for c in CH]))
    a1 = fn_auc(ar); lo1, hi1 = ci(cluster_boot(groups, fn_auc, n_boot=2000, seed=1))
    T['P1'] = dict(d=a1, lo=lo1, hi=hi1, n_changed=float(np.mean([c[okl].sum() for c in CH])))
    S['reading']['local_vs_consequence'] = dict(unreached=float(np.nanmean(LE[okl])), changed=float(np.mean([c[okl].mean() for c in CH])))
    mac += [(mname('unreachedPct'), '%.0f' % (100 * S['reading']['local_vs_consequence']['unreached'])),
            (mname('changedPct'), '%.0f' % (100 * S['reading']['local_vs_consequence']['changed']))]
    T['P2'] = paired(groups, Acc['cc'], Acc['det'], hd); T['P2']['guard'] = paired_macro(groups, y, P['cc'], P['det'], hd)
    T['P3'] = paired(groups, Acc['cc'], Acc['const'], hd)
    T['P5'] = paired(groups, Acc['cc'], Acc['geo'], hd)
    F1 = {a: [z[f'{a}_f1'].astype(float) for z in Z] for a in ('cc', 'det')}
    T['P6'] = paired(groups, F1['cc'], F1['det'], hf)
    T['P7'] = paired(groups, Acc['cc'], Acc['lrn'], hd)
    T['oracle_gap'] = paired(groups, Acc['orc'], Acc['det'], hd)
    # P4: anchor event F1 per class (pooled counts), cluster bootstrap on the seed-averaged F1
    agroups = patient_groups(A[0]['patient'])
    S['anchor'] = {}
    for k, c in enumerate(['I', 'E', 'CAS', 'DAS']):
        def fn_f1(ix, k=k):
            vals = []
            for a in A:
                sc = a['scope'][ix, k]; tp, fp, fn = a['counts'][ix][sc, k].sum(0)
                vals.append(2 * tp / max(2 * tp + fp + fn, 1))
            return float(np.mean(vals))

        def fn_seg(ix, k=k):
            vals = []
            for a in A:
                sc = a['scope'][ix, k]
                tp, fp, fn = a['seg_tp'][ix][sc, k].sum(), a['seg_fp'][ix][sc, k].sum(), a['seg_fn'][ix][sc, k].sum()
                vals.append(2 * tp / max(2 * tp + fp + fn, 1))
            return float(np.mean(vals))
        aa = np.arange(len(A[0]['idx']))
        e1 = fn_f1(aa); lo, hi = ci(cluster_boot(agroups, fn_f1, n_boot=2000, seed=1))
        S['anchor'][c] = dict(event_f1=e1, lo=lo, hi=hi, segment_f1=fn_seg(aa), published_event=PUBLISHED[c][0],
                              published_segment=PUBLISHED[c][1])
        mac += [(mname('anchor', c, 'event'), '%.3f' % e1), (mname('anchor', c, 'eventLo'), '%.3f' % lo),
                (mname('anchor', c, 'eventHi'), '%.3f' % hi), (mname('anchor', c, 'segment'), '%.3f' % S['anchor'][c]['segment_f1']),
                (mname('pub', c, 'event'), '%.3f' % PUBLISHED[c][0]), (mname('pub', c, 'segment'), '%.3f' % PUBLISHED[c][1])]
    T['P4'] = dict(d=S['anchor']['I']['event_f1'], lo=S['anchor']['I']['lo'], hi=S['anchor']['I']['hi'])
    # readings: Shapley signed blame (annotation rule), ordered blame (composer)
    fixed = {'seg': 0, 'lab': 0}; intro = {'seg': 0, 'lab': 0}; shap = {'seg': 0.0, 'lab': 0.0}
    wrong = seg = lab = 0
    for z in Z:
        c = {k: (z[k] == y) & hd for k in ('v00', 'v10', 'v01', 'v11')}
        for step, pairs in (('seg', (('v00', 'v10'), ('v01', 'v11'))), ('lab', (('v00', 'v01'), ('v10', 'v11')))):
            for a_, b_ in pairs:
                fixed[step] += int((~c[a_] & c[b_]).sum()); intro[step] += int((c[a_] & ~c[b_]).sum())
                shap[step] += 0.5 * (c[b_].sum() - c[a_].sum())
        a_ = (z['cc_diag'] == y) & hd; g_ = (z['cc_diag_goldseg'] == y) & hd; n_ = (z['cc_diag_annot'] == y) & hd
        w = hd & ~a_; wrong += int(w.sum()); seg += int((w & g_).sum()); lab += int((w & ~g_ & n_).sum())
    nseed = len(Z); nd = hd.sum()
    S['reading']['shapley'] = {k: dict(net=shap[k] / nseed / nd, fixed=fixed[k] / 2 / nseed / nd, introduced=intro[k] / 2 / nseed / nd)
                               for k in shap}
    S['reading']['shapley']['v00'] = float(np.mean([((z['v00'] == y) & hd).sum() / nd for z in Z]))
    S['reading']['shapley']['v11'] = float(np.mean([((z['v11'] == y) & hd).sum() / nd for z in Z]))
    S['reading']['ordered_blame'] = dict(errors=wrong, segmentation=seg / max(wrong, 1), labelling=lab / max(wrong, 1),
                                         rule=(wrong - seg - lab) / max(wrong, 1))
    for k in ('seg', 'lab'):
        for q in ('net', 'fixed', 'introduced'):
            mac.append((mname('shap', k, q), '%.3f' % S['reading']['shapley'][k][q]))
    for k in ('segmentation', 'labelling', 'rule'):
        mac.append((mname('blame', k), '%.0f' % (100 * S['reading']['ordered_blame'][k])))
    # Littmann-only sign check
    steth = np.array([str(r).startswith('hf_steth') for r in z0['rid']])
    sg = patient_groups(z0['patient'][steth]) if steth.any() else []
    sub_acc = lambda arm: [a[steth] for a in Acc[arm]]
    if steth.any():
        S['reading']['steth_only'] = dict(n=int(steth.sum()),
                                          P2=paired(sg, sub_acc('cc'), sub_acc('det'), hd[steth])['d'],
                                          P3=paired(sg, sub_acc('cc'), sub_acc('const'), hd[steth])['d'])
        mac += [(mname('stethPTwo'), '%+.3f' % S['reading']['steth_only']['P2']), (mname('stethPThree'), '%+.3f' % S['reading']['steth_only']['P3'])]
    rows, thr_new = [], {}
    for h, r in T.items():
        S['diff'][h] = r
        base = mname(h)
        mac += [(base, '%+.3f' % r['d'] if h not in ('P1', 'P4') else '%.3f' % r['d']), (base + 'Lo', '%.3f' % r['lo']), (base + 'Hi', '%.3f' % r['hi'])]
        if 'per_seed' in r:
            mac += [(base + 'Seeds', ', '.join('%+.3f' % x for x in r['per_seed'])),
                    (base + 'Signs', '%d/%d' % (sum(x > 0 for x in r['per_seed']), len(r['per_seed'])))]
        if 'guard' in r:
            mac += [(base + 'Guard', '%+.3f' % r['guard']['d'])]
    if sub == 'dev':
        for h in ('P2', 'P6'):
            r = T[h]; q = r['d'] > 0 and r['lo'] > 0
            thr_new[h] = dict(qualifies=q, t=min(MARGIN[h], math.floor(50 * r['d']) / 100) if q else None, dev=r['d'], dev_lo=r['lo'])
        r = T['P4']; thr_new['P4'] = dict(qualifies=True, t=min(MARGIN['P4'], math.floor(100 * (r['d'] - 0.05)) / 100), dev=r['d'])
        thr_new['P1'] = dict(n_changed_dev=T['P1']['n_changed'], is_hypothesis=T['P1']['n_changed'] >= 40)
        json.dump(thr_new, open(thr_path, 'w'), indent=1)
    else:
        def verdict(h):
            r = T[h]
            if len(groups) < 10:                       # pre-registered: too few clusters for the cluster bootstrap
                return 'reported'
            if h == 'P1':
                if not thr['P1']['is_hypothesis']:
                    return 'reported'
                return 'PASS' if (r['hi'] < AUC_MAX and r['lo'] > 1 - AUC_MAX) else 'FAIL'    # two-sided: no strong inverse link either
            if h in ('P2', 'P6'):
                sp = thr[h]
                if not sp['qualifies']:
                    return 'reported'
                ok = r['d'] >= sp['t'] and r['lo'] > 0
                if h == 'P2':
                    ok = ok and all(x > 0 for x in r['per_seed']) and r['guard']['d'] >= GUARD
                return 'PASS' if ok else 'FAIL'
            if h == 'P4':
                return 'PASS' if r['d'] >= thr['P4']['t'] and r['lo'] > 0 else 'FAIL'
            return 'PASS' if r['lo'] > 0 else 'FAIL'
        for h in ('P1', 'P2', 'P3', 'P4', 'P5', 'P6', 'P7'):
            T[h]['verdict'] = verdict(h); rows.append((h, T[h]['verdict'], T[h]))
        S['hypotheses'] = [dict(h=h, ok=v == 'PASS', verdict=v) for h, v, _ in rows if v != 'reported']
    print('HF_Lung %s: %d recordings, %d clusters, seeds %s' % (sub, n, len(groups), seeds))
    print('  record-label acc/macroR: ' + ' | '.join('%s %.3f/%.3f' % (a, S['mean'][a + '_acc'], S['mean'][a + '_macro']) for a in list(arms) + ['const']))
    print('  findings F1: ' + ' | '.join('%s %.3f' % (a, S['mean'][a + '_f1']) for a in ('cc', 'det', 'lrn', 'orc')))
    print('  local vs consequence: %s' % S['reading']['local_vs_consequence'])
    print('  Shapley (annotation rule): %s' % json.dumps(S['reading']['shapley']))
    print('  ordered blame: %s' % S['reading']['ordered_blame'])
    for c, v in S['anchor'].items():
        print('  anchor %s: event F1 %.3f [%.3f, %.3f] (published %.3f) | segment F1 %.3f (published %.3f)' % (
            c, v['event_f1'], v['lo'], v['hi'], v['published_event'], v['segment_f1'], v['published_segment']))
    for h, r in T.items():
        print('  %s %.3f [%.3f, %.3f]%s%s%s' % (h, r['d'], r['lo'], r['hi'],
              ' seeds ' + ' '.join('%+.3f' % x for x in r['per_seed']) if 'per_seed' in r else '',
              ' guard %+.3f' % r['guard']['d'] if 'guard' in r else '', '  -> ' + r['verdict'] if 'verdict' in r else ''))
    if sub == 'dev':
        print('thresholds -> %s\n%s\nPart-8 hash (for the text): %s' % (thr_path, json.dumps(thr_new, indent=1), run_hf.part8_hash()))
        return
    json.dump(S, open(os.path.join(out, 'hf_summary.json'), 'w'), indent=1)
    with open(os.path.join(out, 'numbers_hf.tex'), 'w') as f:
        for k, v in mac:
            f.write('\\newcommand{\\%s}{%s}\n' % (k, v))
    with open(os.path.join(out, 'prereg_hf_rows.tex'), 'w') as f:
        for h, v, r in rows:
            f.write('%s & HF\\_Lung & %.3f [%.3f, %.3f] & %s \\\\\n' % (h, r['d'], r['lo'], r['hi'], v))
    print('Part 8 verdicts:', ', '.join('%s %s' % (h, v) for h, v, _ in rows))


if __name__ == '__main__':
    main()
