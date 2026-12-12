"""Tables, macros and the M1-M5 outcome rows for guarded repair, from method_{ds}_{backbone}_seed*.npz.

usage: python make_method_tables.py <out_dir> [dev|test|placeholder]
writes: tab_method.tex, numbers_method.tex, prereg_method_rows.tex, method_summary.json
  dev          : validation files; ALSO writes method_thresholds.json (the M5 freeze step)
  test         : test files; READS method_thresholds.json from <out_dir> (refuses to run without it)
  placeholder  : no data; every macro and table cell is a visible '??' so the paper compiles
                 before the GPU run. The macro set is identical to the real modes.
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import glob
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pv3.metrics import patient_groups, cluster_boot, ci   # noqa: E402
from pv3.method import macro_recall                        # noqa: E402

DS = [('icbhi', 'ICBHI'), ('sprsound', 'SPRSound'), ('circor', 'CirCor')]
IGN = -100
# display arms in the paper table: (macro key, segmentation arm, guard, label)
DISP = [('Det', 'detector', 'none', 'detector'),
        ('Rnd', 'random', 'none', 'random candidate'),
        ('Zw', 'ZW', 'none', '$ZW$ search (Part 2)'),
        ('ZwG', 'ZW', 'sites', '$ZW$ search + guard'),
        ('Sc', 'SC', 'none', 'SC search, no guard'),
        ('ScGeom', 'SCgeom', 'none', 'SC geometry twin'),
        ('ScG', 'SC', 'sites', 'SC search + guard (method)'),
        ('ScP', 'SC', 'placebo', 'SC search + placebo guard'),
        ('Orc', 'oracle', 'none', 'oracle cycles')]
# macro-only arms (mechanism cells and exploratory guards)
EXTRA = [('Zwc', 'ZWc', 'none'), ('Scb', 'SCb', 'none'), ('ScC', 'SC', 'cons'), ('ScSC', 'SC', 'sitescons'),
         ('ScH', 'SC', 'hard'), ('OrcG', 'oracle', 'sites')]
ALL = [(k, a, g) for k, a, g, _ in DISP] + EXTRA
METS = [('iou', 'agreement'), ('deliv', 'delivered'), ('df1', 'findings F1'), ('diag', 'diag. acc.')]
PAIRS = [('ScG', 'Det'), ('ScG', 'Zw'), ('Sc', 'Zw'), ('Sc', 'ScGeom'), ('ScG', 'Sc'), ('ScG', 'ScP'), ('ZwG', 'Zw'),
         ('Zw', 'Det'), ('Sc', 'Det'), ('Scb', 'Zw'), ('Zwc', 'Zw'), ('Sc', 'Scb'), ('Sc', 'Zwc'), ('ScC', 'Det'),
         ('ScSC', 'Det'), ('Orc', 'Det'), ('ScP', 'Det'), ('ZwG', 'Det'), ('ScGeom', 'Zw')]
MR_ARMS = ['Det', 'Zw', 'ZwG', 'Sc', 'ScG', 'ScP', 'Orc']          # macro recall of the diagnosis
HYP_DS = ['icbhi', 'sprsound', 'circor']


def cap(s):
    return s[0].upper() + s[1:]


DIGIT_WORDS = (('0', 'Zero'), ('1', 'One'), ('2', 'Two'), ('3', 'Three'), ('4', 'Four'), ('5', 'Five'),
               ('6', 'Six'), ('7', 'Seven'), ('8', 'Eight'), ('9', 'Nine'))


def mname(*parts):
    s = ''.join(cap(p) for p in parts)
    for a, b in DIGIT_WORDS:             # LaTeX control sequences cannot contain digits ('df1' -> 'DfOne')
        s = s.replace(a, b)
    return s


def all_macro_names():
    """Every macro the real modes can emit (used by the placeholder mode and the tests)."""
    names = []
    for ds, _ in DS:
        for key, _, _ in ALL:
            for met, _ in METS:
                names.append(mname(ds, 'method', key, met))
            names.append(mname(ds, 'method', key, 'grid'))
            names.append(mname(ds, 'method', key, 'cyc'))
        for a, b in PAIRS:
            for met, _ in METS:
                base = mname(ds, 'method', a, b, met)
                names += [base, base + 'Lo', base + 'Hi']
        for key in MR_ARMS:
            names.append(mname(ds, 'method', key, 'macro'))
        names += [mname(ds, 'method', k) for k in ('n', 'npat', 'gapPct', 'gapPctZw', 'candOrcIou', 'candOrcDeliv',
                                                   'switch', 'hasSib', 'lowerZw', 'lowerSc', 'zeroCyc',
                                                   'scGZwDiagSeeds', 'scGDetDiagSeeds', 'scGScPDiagSeeds',
                                                   'zwGZwDiagSeeds', 'mFiveT')]
    names += ['MethodNCand', 'MethodHypPass', 'MethodHypTotal']
    return names


DEV_SEED = 42       # the pre-registered development seed: dev-mode thresholds come from this seed only
TEST_SEEDS = (42, 123, 456, 789, 1234)   # the pre-registered test seeds (tests may override)


def load(root, ds, backbone, sub):
    files = sorted(glob.glob(os.path.join(root, sub, f'method_{ds}_{backbone}_seed*.npz')))
    if sub == 'dev':
        files = [f for f in files if f.endswith(f'seed{DEV_SEED}.npz')]
    files = sorted(files, key=lambda f: int(f.rsplit('seed', 1)[1][:-4]))     # seed order 42, 123, 456, 789, 1234
    return [np.load(f) for f in files]


def arr(z, key, met):
    _, arm, guard = [(k, a, g) for k, a, g in ALL if k == key][0]
    if met == 'diag':
        return z[f'{arm}_diag_{guard}'].astype(float)
    return z[f'{arm}_{met}'].astype(float)


def mask_for(z, met):
    n = len(z['idx'])
    return z['has_find'] if met in ('deliv', 'df1') else (z['has_diag'] if met == 'diag' else np.ones(n, bool))


FINDINGS_MET = 'df1'   # findings hypotheses are scored on the precision-aware F1 (amendment before the freeze); recall reported
M5_QUALIFY = 0.02   # amended freeze rule (B4): a dataset is scored only if its validation SC - ZW point is >= +0.02


def thresholds_from_validation(diffs):
    """M5 freeze rule (amended before the freeze): a dataset qualifies if its validation point of SC - ZW on
    delivered findings is >= +0.02; then t_ds = min(0.03, floor_to_0.01(0.5 x point)); CI > 0 is required on
    the test split where the validation CI lay entirely above 0. Non-qualifying datasets are reported only."""
    out = {}
    for ds in HYP_DS:
        if (ds, 'Sc', 'Zw', FINDINGS_MET) not in diffs:
            continue
        d, lo, hi = diffs[(ds, 'Sc', 'Zw', FINDINGS_MET)]
        q = bool(d >= M5_QUALIFY - 1e-12)
        t = math.floor(0.5 * d * 100 + 1e-9) / 100.0
        out[ds] = dict(qualifies=q, t=float(min(0.03, t)) if q else None, ci_required=bool(q and lo > 0),
                       val_point=float(d), val_lo=float(lo), val_hi=float(hi))
    return out


def check_frozen_thresholds(thr):
    """Test mode: the thresholds in method_thresholds.json must equal the values written into the
    FROZEN Part 3 of PREREGISTRATION.md ('ICBHI t = 0.02' etc.). Refuses on a mismatch; warns if the
    document cannot be found or parsed."""
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cands = [os.environ.get('PV3_PREREG', ''), os.path.join(here, 'docs', 'PREREGISTRATION.md'),
             os.path.join(here, 'PREREGISTRATION.md')]
    prereg = next((p for p in cands if p and os.path.exists(p)), None)
    if prereg is None:
        raise SystemExit('refusing to score the test split: PREREGISTRATION.md not found (set PV3_PREREG)')
    text = open(prereg, encoding='utf-8').read()
    if '# Part 3 (FROZEN' not in text:
        raise SystemExit('refusing to score the test split: Part 3 of %s is not marked FROZEN' % prereg)
    import re
    for ds, name in DS:
        if ds not in thr:
            raise SystemExit('refusing to score the test split: method_thresholds.json has no entry for %s' % name)
        if thr[ds].get('qualifies'):
            m = re.search(name + r'\s+t\s*=\s*(0\.\d\d)\s*\(CI required:\s*(yes|no)\)', text)
            if m is None:
                raise SystemExit('refusing to score the test split: no frozen "%s t = 0.xx (CI required: yes|no)" in %s' % (name, prereg))
            if abs(float(m.group(1)) - thr[ds]['t']) > 1e-9 or (m.group(2) == 'yes') != thr[ds]['ci_required']:
                raise SystemExit('M5 mismatch for %s: frozen text %s / CI %s vs method_thresholds.json %.2f / %s'
                                 % (name, m.group(1), m.group(2), thr[ds]['t'], thr[ds]['ci_required']))
        elif re.search(name + r'\s+M5\s*:\s*reported', text) is None:
            raise SystemExit('refusing to score the test split: the frozen text must state "%s M5: reported" '
                             '(validation point below +0.02)' % name)


def write_placeholder(out):
    names = all_macro_names()
    lines = ['\\newcommand{\\%s}{\\textbf{??}}' % n for n in names]
    open(os.path.join(out, 'numbers_method.tex'), 'w').write('\n'.join(lines) + '\n')
    L = table_header()
    for _, _, _, label in DISP:
        L.append('%s & %s \\\\' % (label, ' & '.join(['??'] * (3 * len(METS)))))
    L += [r'\bottomrule', r'\end{tabular}']
    open(os.path.join(out, 'tab_method.tex'), 'w').write('\n'.join(L) + '\n')
    rows = [('M1', 'no harm: diagnosis method$-$detector $\\ge-0.02$, all data'),
            ('M2', 'SPRSound diagnosis: method$-ZW$ search $\\ge+0.06$, CI$>0$'),
            ('M3', 'delivered findings method$-$detector $\\ge+0.05$, CI$>0$, all data'),
            ('M4', 'delivered: SC$-$geometry twin $>0$, CI$>0$, all data'),
            ('M5', 'delivered: SC$-ZW$ $\\ge t$ (set on validation), all data')]
    open(os.path.join(out, 'prereg_method_rows.tex'), 'w').write(
        '% mode=placeholder\n' + '\n'.join('%s & %s & ?? & ? \\\\' % (h, t) for h, t in rows) + '\n')
    json.dump({'placeholder': True}, open(os.path.join(out, 'method_summary.json'), 'w'), indent=1)
    print('wrote PLACEHOLDER tab_method.tex and %d macros' % len(lines))


def table_header():
    return [r'\begin{tabular}{@{}l' + 'c' * (3 * len(METS)) + '@{}}', r'\toprule',
            'arm & ' + ' & '.join(r'\multicolumn{3}{c}{%s}' % dn for _, dn in DS) + r' \\',
            r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}',
            ' & ' + ' & '.join(m for _ in DS for _, m in METS) + r' \\', r'\midrule']


def main(argv=None):
    argv = argv if argv is not None else sys.argv[1:]
    out = argv[0]
    sub = argv[1] if len(argv) > 1 else 'test'
    root = os.environ.get('PV3_ROOT', r'C:\Projects\PhaseChainV3')
    backbone = os.environ.get('PV3_BACKBONE', 'audioset')
    os.makedirs(out, exist_ok=True)
    if sub == 'placeholder':
        write_placeholder(out)
        return
    thr_path = os.path.join(out, 'method_thresholds.json')
    if sub == 'test' and not os.path.exists(thr_path):
        raise SystemExit('refusing to score the test split: %s is missing. Run the dev mode first '
                         '(python make_method_tables.py %s dev) and freeze Part 3.' % (thr_path, out))
    macros, summary, diffs, means = [], {}, {}, {}
    cells = {}
    for ds, dname in DS:
        Z = load(root, ds, backbone, sub)
        if not Z:
            print('no method files for', ds, 'in', sub)
            continue
        z0 = Z[0]
        if sub == 'test':
            seeds = sorted(int(f.rsplit('seed', 1)[1][:-4]) for f in
                           glob.glob(os.path.join(root, sub, f'method_{ds}_{backbone}_seed*.npz')))
            if seeds != sorted(TEST_SEEDS):
                raise SystemExit('refusing to score the test split for %s: seeds %s, the pre-registration needs %s'
                                 % (ds, seeds, sorted(TEST_SEEDS)))
        for z in Z:
            assert (z['idx'] == z0['idx']).all(), 'recording order differs across seeds for %s' % ds
        groups = patient_groups(z0['patient'])
        n = len(z0['idx'])
        ar = np.arange(n)
        summary[ds] = {'n': int(n), 'n_patients': len(groups), 'seeds': len(Z), 'mean': {}, 'diff': {}, 'macro_recall': {}}
        for key, arm, guard in ALL:
            if f'{arm}_iou' not in z0:
                continue
            for met, _ in METS:
                m = mask_for(z0, met)
                v = float(np.mean([arr(z, key, met)[m].mean() for z in Z]))
                means[(ds, key, met)] = v
                summary[ds]['mean'][f'{key}/{met}'] = v
                macros.append((mname(ds, 'method', key, met), '%.3f' % v))
            grid = float(np.mean([(z[f'{arm}_kind'] == 4).mean() for z in Z])) if arm != 'oracle' else 0.0
            okc = z0['oracle_ncyc'] > 0                                  # cycles per annotated cycle, where any exist
            cyc = float(np.mean([(z[f'{arm}_ncyc'][okc] / z['oracle_ncyc'][okc]).mean() for z in Z])) if okc.any() else float('nan')
            macros.append((mname(ds, 'method', key, 'grid'), '%.0f' % (100 * grid)))
            macros.append((mname(ds, 'method', key, 'cyc'), '%.2f' % cyc))
            summary[ds]['mean'][f'{key}/grid'] = grid; summary[ds]['mean'][f'{key}/cyc'] = cyc
        for a, b in PAIRS:
            if (ds, a, 'iou') not in means or (ds, b, 'iou') not in means:
                continue
            for met, _ in METS:
                m = mask_for(z0, met)
                XA = [arr(z, a, met) for z in Z]; XB = [arr(z, b, met) for z in Z]

                def fn(ix, XA=XA, XB=XB, m=m):
                    return float(np.mean([(xa[ix][m[ix]] - xb[ix][m[ix]]).mean() for xa, xb in zip(XA, XB)]))
                d = fn(ar)
                lo, hi = ci(cluster_boot(groups, fn, n_boot=2000, seed=1))
                diffs[(ds, a, b, met)] = (d, lo, hi)
                summary[ds]['diff'][f'{a}-{b}/{met}'] = dict(d=d, lo=lo, hi=hi,
                                                             per_seed=[float((xa[m] - xb[m]).mean()) for xa, xb in zip(XA, XB)])
                base = mname(ds, 'method', a, b, met)
                macros += [(base, '%+.3f' % d), (base + 'Lo', '%+.3f' % lo), (base + 'Hi', '%+.3f' % hi)]
        hd = z0['has_diag']
        for key in MR_ARMS:
            if (ds, key, 'diag') not in means:
                continue
            _, arm, guard = [(k, a, g) for k, a, g in ALL if k == key][0]
            mr = float(np.mean([macro_recall(z['diag_true'][hd], z[f'{arm}_dpred_{guard}'][hd], IGN) for z in Z]))
            summary[ds]['macro_recall'][key] = mr
            macros.append((mname(ds, 'method', key, 'macro'), '%.3f' % mr))
        # bounds and descriptive macros
        hf = z0['has_find']
        gap = means[(ds, 'Orc', 'deliv')] - means[(ds, 'Det', 'deliv')]
        closed = (means[(ds, 'Sc', 'deliv')] - means[(ds, 'Det', 'deliv')]) / gap if gap > 0 else float('nan')
        closed_zw = (means[(ds, 'Zw', 'deliv')] - means[(ds, 'Det', 'deliv')]) / gap if gap > 0 else float('nan')
        co_iou = float(np.mean([z['cand_deliv'][ar, z['cand_iou'].argmax(1)][hf].mean() for z in Z]))
        co_del = float(np.mean([z['cand_deliv'].max(1)[hf].mean() for z in Z]))
        switch = float(np.mean([(z['SC_dpred_sites'] != z['detector_dpred'])[hd].mean() for z in Z]))
        has_sib = float((z0['n_sib'] > 0).mean())
        lower_zw = float(np.mean([(z['ZW_iou'] < z['detector_iou'] - 1e-9).mean() for z in Z]))
        lower_sc = float(np.mean([(z['SC_iou'] < z['detector_iou'] - 1e-9).mean() for z in Z]))
        zero = int((z0['detector_ncyc'] == 0).sum())
        seeds_zg = summary[ds]['diff']['ScG-Zw/diag']['per_seed']
        seeds_zd = summary[ds]['diff']['ScG-Det/diag']['per_seed']
        seeds_zp = summary[ds]['diff']['ScG-ScP/diag']['per_seed']
        seeds_gz = summary[ds]['diff']['ZwG-Zw/diag']['per_seed']
        summary[ds].update(gap_closed=closed, gap_closed_zw=closed_zw, cand_oracle_iou=co_iou, cand_oracle_deliv=co_del,
                           switch_rate=switch, has_sib=has_sib, lower_zw=lower_zw, lower_sc=lower_sc, zero_cycles=zero)
        macros += [(mname(ds, 'method', 'n'), str(n)), (mname(ds, 'method', 'npat'), str(len(groups))),
                   (mname(ds, 'method', 'gapPct'), '%.0f' % (100 * closed)), (mname(ds, 'method', 'gapPctZw'), '%.0f' % (100 * closed_zw)),
                   (mname(ds, 'method', 'candOrcIou'), '%.3f' % co_iou), (mname(ds, 'method', 'candOrcDeliv'), '%.3f' % co_del),
                   (mname(ds, 'method', 'switch'), '%.1f' % (100 * switch)), (mname(ds, 'method', 'hasSib'), '%.0f' % (100 * has_sib)),
                   (mname(ds, 'method', 'lowerZw'), '%.0f' % (100 * lower_zw)), (mname(ds, 'method', 'lowerSc'), '%.0f' % (100 * lower_sc)),
                   (mname(ds, 'method', 'zeroCyc'), str(zero)),
                   (mname(ds, 'method', 'scGZwDiagSeeds'), ', '.join('%+.3f' % v for v in seeds_zg)),
                   (mname(ds, 'method', 'scGDetDiagSeeds'), ', '.join('%+.3f' % v for v in seeds_zd)),
                   (mname(ds, 'method', 'scGScPDiagSeeds'), ', '.join('%+.3f' % v for v in seeds_zp)),
                   (mname(ds, 'method', 'zwGZwDiagSeeds'), ', '.join('%+.3f' % v for v in seeds_gz))]
        cells[ds] = True
    if not cells:
        raise SystemExit('no method files found under %s/%s' % (root, sub))
    present = [ds for ds, _ in DS if ds in cells]
    z_any = load(root, present[0], backbone, sub)[0]
    macros.append(('MethodNCand', str(int(z_any['n_cand']))))

    # ---- table
    L = table_header()
    for key, _, _, label in DISP:
        row = []
        for ds, _ in DS:
            for met, _ in METS:
                row.append('%.3f' % means[(ds, key, met)] if (ds, key, met) in means else '--')
        L.append('%s & %s \\\\' % (label, ' & '.join(row)))
    L += [r'\bottomrule', r'\end{tabular}']
    open(os.path.join(out, 'tab_method.tex'), 'w').write('\n'.join(L) + '\n')

    # ---- M5 thresholds: dev writes, test reads
    if sub == 'dev':
        thr = thresholds_from_validation(diffs)
        json.dump(thr, open(thr_path, 'w'), indent=1)
        print('M5 thresholds from validation (copy into PREREGISTRATION.md Part 3 and freeze):', json.dumps(thr))
    else:
        thr = json.load(open(thr_path))
        check_frozen_thresholds(thr)
    for ds in present:
        if ds in thr:
            macros.append((mname(ds, 'method', 'mFiveT'), ('%.2f' % thr[ds]['t']) if thr[ds].get('t') is not None else 'reported'))

    # ---- hypotheses M1-M5 (text frozen in PREREGISTRATION.md Part 3). "Every dataset" means all three:
    # a missing dataset can never make a hypothesis pass, and test scoring refuses an incomplete set.
    complete = all(ds in present for ds in HYP_DS)
    if sub == 'test' and not complete:
        raise SystemExit('test scoring needs all of %s; found %s' % (HYP_DS, present))
    if not complete:
        print('WARNING: incomplete dataset set %s; hypotheses are scored as FAIL' % present)

    def D(ds, a, b, met):
        return diffs[(ds, a, b, met)]
    m1 = complete and all(D(ds, 'ScG', 'Det', 'diag')[0] >= -0.02 and D(ds, 'ScG', 'Det', 'diag')[1] >= -0.05 for ds in HYP_DS)
    FM = FINDINGS_MET
    m3 = complete and all(D(ds, 'ScG', 'Det', FM)[0] >= 0.05 and D(ds, 'ScG', 'Det', FM)[1] > 0 for ds in HYP_DS)
    m4 = complete and all(D(ds, 'Sc', 'ScGeom', FM)[0] > 0 and D(ds, 'Sc', 'ScGeom', FM)[1] > 0 for ds in HYP_DS)
    q5 = [ds for ds in HYP_DS if ds in thr and thr[ds].get('qualifies')]
    m5 = complete and bool(q5) and all(D(ds, 'Sc', 'Zw', FM)[0] >= thr[ds]['t']
                                       and (D(ds, 'Sc', 'Zw', FM)[1] > 0 or not thr[ds]['ci_required']) for ds in q5)
    fmt = lambda a, b, met, dss: ', '.join('%+.3f' % D(ds, a, b, met)[0] for ds in dss)
    m5_text = 'findings F1: SC$-ZW$ $\\ge t$ on %s (t set on validation: %s)' % (
        ', '.join(n for d_, n in DS if d_ in q5) or 'none', ', '.join('%.2f' % thr[d_]['t'] for d_ in q5) or '--')
    rows = [('M1', 'no harm: diagnosis method$-$detector $\\ge-0.02$ (lower $\\ge-0.05$), all data', fmt('ScG', 'Det', 'diag', present), m1),
            ('M3', 'findings F1: SC search$-$detector $\\ge+0.05$, CI$>0$, all data', fmt('ScG', 'Det', FM, present), m3),
            ('M4', 'findings F1: SC$-$geometry twin $>0$, CI$>0$, all data', fmt('Sc', 'ScGeom', FM, present), m4)]
    if q5:
        rows.append(('M5', m5_text, fmt('Sc', 'Zw', FM, q5), m5))
    m2_obs = ('%+.3f [%+.3f, %+.3f]' % D('sprsound', 'ScG', 'Zw', 'diag')) if 'sprsound' in present else 'n/a'
    summary['m2_reported'] = m2_obs
    open(os.path.join(out, 'prereg_method_rows.tex'), 'w').write(
        '%% mode=%s\n' % sub + '\n'.join('%s & %s & %s & %s \\\\' % (h, t, o, r'\checkmark' if k else r'$\times$') for h, t, o, k in rows) + '\n')
    for h, t, o, k in rows:
        print('%-3s %s | %s' % (h, 'PASS' if k else 'FAIL', o))
    macros += [('MethodHypPass', str(sum(k for _, _, _, k in rows))), ('MethodHypTotal', str(len(rows)))]
    summary['hypotheses'] = [dict(h=h, text=t, observed=o, ok=bool(k)) for h, t, o, k in rows]
    summary['thresholds'] = thr
    summary['mode'] = sub

    seen, lines = set(), []
    for k, v in macros:
        if k in seen:
            continue
        seen.add(k)
        lines.append('\\newcommand{\\%s}{%s}' % (k, v))
    open(os.path.join(out, 'numbers_method.tex'), 'w').write('\n'.join(lines) + '\n')
    json.dump(summary, open(os.path.join(out, 'method_summary.json'), 'w'), indent=1)
    print('wrote tab_method.tex, %d macros (%s)' % (len(lines), sub))


if __name__ == '__main__':
    main()
