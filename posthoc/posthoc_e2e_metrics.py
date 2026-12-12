"""POST HOC (2026-10-25, after every read; not pre-registered): the pipeline against the end-to-end model in three metrics on
the same held-out recordings: accuracy, macro recall (mean recall over the classes present in a file's outcome rows) and
sensitivity to abnormal records (share of records with y != 0 predicted as any abnormal class), plus specificity.
Lung: four transfers (Part 12 and 13 files paired with the Part 16 frozen-feature and Part 21 fine-tuned end-to-end files by
recording index; labelled recordings only), pipeline states transferred / findings re-annotated (W2) / both re-annotated (W3).
ECG: six natural directions (Parts 15 and 20), pipeline states transferred (pr_v00) and the steps retrained on all target
patients (decisions v00[all, all] and v00[src, all]). Equal-weight mean over files of a direction; 95% crossed bootstrap
(patients x seeds). Writes paper_v17/numbers_posthoc_e2e.tex (the paper's macros) and artifacts/posthoc_e2e_metrics.json.
  python posthoc/posthoc_e2e_metrics.py [B]
"""
import json
import os
import sys

import numpy as np

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
B = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
SEEDS = (42, 123, 456, 789, 1234)
GROUPS = (0, 1, 2, 3, 4)
METRICS = ('acc', 'macroR', 'sensAbn', 'spec')


def per_patient(y, pred, patient, C):
    pats = sorted(set(patient.tolist()))
    pid = {p: i for i, p in enumerate(pats)}
    ix = np.array([pid[p] for p in patient])
    n = np.zeros((len(pats), C)); h = np.zeros((len(pats), C)); nb = np.zeros((len(pats), 2)); hb = np.zeros((len(pats), 2))
    hit = (pred == y).astype(float)
    np.add.at(n, (ix, y), 1); np.add.at(h, (ix, y), hit)
    ab = (y != 0).astype(int)
    np.add.at(nb, (ix, ab), 1); np.add.at(hb, (ix, ab), ((pred != 0).astype(int) == ab).astype(float))
    return pats, n, h, nb, hb


def direction_stats(files, C, B, rng):
    pats = sorted(set(np.concatenate([f[3] for f in files]).tolist()))
    pid = {p: i for i, p in enumerate(pats)}
    seeds = sorted({f[0] for f in files})
    methods = list(files[0][2])
    P, F = len(pats), len(files)
    N = np.zeros((F, P, C)); H = np.zeros((len(methods), F, P, C)); NB = np.zeros((F, P, 2)); HB = np.zeros((len(methods), F, P, 2))
    cs = np.array([seeds.index(f[0]) for f in files])
    for fi, (s, y, preds, patient) in enumerate(files):
        for mi, m in enumerate(methods):
            ps, n, h, nb, hb = per_patient(y, preds[m], patient, C)
            ix = np.array([pid[p] for p in ps])
            if mi == 0:
                N[fi, ix] = n; NB[fi, ix] = nb
            H[mi, fi, ix] = h; HB[mi, fi, ix] = hb

    def stats(wp, ws):
        n = (N * wp[None, :, None]).sum(1)
        nb = (NB * wp[None, :, None]).sum(1)
        w = ws[cs]; w = w / max(w.sum(), 1e-9)
        out = np.zeros((len(methods), len(METRICS)))
        for mi in range(len(methods)):
            h = (H[mi] * wp[None, :, None]).sum(1); hb = (HB[mi] * wp[None, :, None]).sum(1)
            acc = h.sum(1) / np.maximum(n.sum(1), 1e-9)
            with np.errstate(invalid='ignore'):
                rec = np.where(n > 0, h / np.maximum(n, 1e-9), np.nan)
                macro = np.array([np.nanmean(r) if np.isfinite(r).any() else 0.0 for r in rec])
            sens = hb[:, 1] / np.maximum(nb[:, 1], 1e-9)
            spec = hb[:, 0] / np.maximum(nb[:, 0], 1e-9)
            out[mi] = [(acc * w).sum(), (macro * w).sum(), (sens * w).sum(), (spec * w).sum()]
        return out
    point = stats(np.ones(P), np.ones(len(seeds)))
    draws = np.empty((B,) + point.shape)
    for b in range(B):
        wp = np.bincount(rng.integers(P, size=P), minlength=P).astype(float)
        ws = np.bincount(rng.integers(len(seeds), size=len(seeds)), minlength=len(seeds)).astype(float)
        draws[b] = stats(wp, ws)
    return methods, point, draws, P


def report(label, Z, C, B, rng):
    per = {d: direction_stats(Z[d], C, B, rng) for d in Z}
    dirs = list(Z); methods = per[dirs[0]][0]
    point = np.mean([per[d][1] for d in dirs], 0); draws = np.mean([per[d][2] for d in dirs], 0)
    print('\n=== %s (%d directions; patients %s)' % (label, len(dirs), {d: per[d][3] for d in dirs}))
    res = {}
    for k, met in enumerate(METRICS):
        print('--- %s: pooled [95%%]; per direction %s' % (met, dirs))
        for mi, m in enumerate(methods):
            res['%s|%s' % (m, met)] = dict(T=float(point[mi, k]), lo=float(np.percentile(draws[:, mi, k], 2.5)), hi=float(np.percentile(draws[:, mi, k], 97.5)),
                                           per_dir={d: float(per[d][1][mi, k]) for d in dirs})
            print('   %-18s %.3f [%.3f, %.3f]   %s' % (m, point[mi, k], res['%s|%s' % (m, met)]['lo'], res['%s|%s' % (m, met)]['hi'],
                                                      '  '.join('%.3f' % per[d][1][mi, k] for d in dirs)))
        for mi, m in enumerate(methods):
            if m == 'e2e':
                continue
            dd = draws[:, mi, k] - draws[:, 0, k]
            p = (1 + (dd <= 0).sum()) / (B + 1)
            perd = {d: float(per[d][1][mi, k] - per[d][1][0, k]) for d in dirs}
            res['%s-e2e|%s' % (m, met)] = dict(T=float(point[mi, k] - point[0, k]), lo=float(np.percentile(dd, 2.5)), hi=float(np.percentile(dd, 97.5)), p=float(p), per_dir=perd)
            print('   %-18s minus e2e %+.4f [%+.4f, %+.4f] p=%.4f %s  %s' % (m, point[mi, k] - point[0, k], np.percentile(dd, 2.5), np.percentile(dd, 97.5), p,
                                                                             'ALL>0' if all(v > 0 for v in perd.values()) else '     ', '  '.join('%+.3f' % v for v in perd.values())))
    return res


LUNG = {'hf2spr': ('part12', 'crosspop', 'sprsound'), 'spr2hf': ('part12', 'crosspop', 'hflung'),
        'hf2icbhi': ('part13', 'mca', 'icbhi_rec'), 'spr2icbhi': ('part13', 'mca', 'icbhi_rec')}


def lung(e2e_part, e2e_prefix, label, rng):
    Z = {}
    for d, (part, prefix, target) in LUNG.items():
        Z[d] = []
        for s in SEEDS:
            for g in GROUPS:
                zp = np.load(os.path.join(R, 'artifacts', part, prefix, 'cf', '%s_%s_s%d_g%d_out.npz' % (prefix, d, s, g)))
                ze = np.load(os.path.join(R, 'artifacts', e2e_part, e2e_prefix, 'cf', '%s_%s_s%d_g%d.npz' % (e2e_prefix, target, s, g)))
                if part == 'part12':
                    oS = oL = [str(o) for o in zp['opts']]
                else:
                    oS, oL = [str(o) for o in zp['opts_S']], [str(o) for o in zp['opts_L']]
                pos = {int(k): n for n, k in enumerate(ze['idx'])}
                sel = np.array([pos[int(k)] for k in zp['idx']])
                assert np.array_equal(ze['y'][sel], zp['y'])
                preds = {'e2e': ze['e2e'][sel],
                         'transferred': zp['v00'][oS.index('src'), oL.index('src')],
                         'findings(W2)': zp['v00'][oS.index('src'), oL.index('1')],
                         'both(W3)': zp['v00'][oS.index('1'), oL.index('1')]}
                keep = zp['y'] >= 0          # labelled recordings only (unlabelled rows carry y = -100)
                Z[d].append((s, zp['y'][keep], {k: v[keep] for k, v in preds.items()}, zp['patient'][keep]))
    return report('LUNG vs %s' % label, Z, 4, B, rng)


def ecg(rng):
    DIRS = (('part15', 'ecg15', 'mit2sv'), ('part15', 'ecg15', 'sv2mit'), ('part20', 'ecg20', 'mit2inc'), ('part20', 'ecg20', 'sv2inc'),
            ('part20', 'ecg20', 'inc2mit'), ('part20', 'ecg20', 'inc2sv'))
    Z = {}
    for part, sub, d in DIRS:
        Z[d] = []
        for s in SEEDS:
            for g in GROUPS:
                z = np.load(os.path.join(R, 'artifacts', part, sub, 'cf', '%s_%s_s%d_g%d_out.npz' % (sub, d, s, g)))
                opts = [str(o) for o in z['opts']]
                a = len(opts) - 1
                preds = {'e2e': z['e2e'], 'transferred': z['pr_v00'].argmax(1), 'both retrained': z['v00'][a, a], 'findings retrained': z['v00'][0, a]}
                keep = z['y'] >= 0
                Z[d].append((s, z['y'][keep], {k: v[keep] for k, v in preds.items()}, z['patient'][keep]))
    return report('ECG vs end-to-end CNN', Z, 4, B, rng)


def fmt(x):
    return ('%+.3f' % x).replace('-', '\\textminus{}')


def main():
    rng = np.random.default_rng(20261025)
    res = {'lung_frozen': lung('part16', 'e2e16', 'frozen-feature end-to-end (Part 16)', rng),
           'lung_ft': lung('part21', 'e2e21', 'fine-tuned end-to-end (Part 21)', rng),
           'ecg': ecg(rng)}
    json.dump(dict(B=B, results=res), open(os.path.join(R, 'artifacts', 'posthoc_e2e_metrics.json'), 'w'), indent=1)
    M = []
    def put(name, key, block):
        r = res[block][key]
        M.append((name, fmt(r['T']))); M.append((name + 'Lo', fmt(r['lo']))); M.append((name + 'Hi', fmt(r['hi'])))
    put('PxMacroWThreeFrozen', 'both(W3)-e2e|macroR', 'lung_frozen')
    put('PxMacroWThreeFt', 'both(W3)-e2e|macroR', 'lung_ft')
    put('PxMacroWThreeFrozenSH', 'both(W3)-e2e|macroR', 'lung_frozen'); M[-3] = ('PxMacroWThreeFrozenSH', fmt(res['lung_frozen']['both(W3)-e2e|macroR']['per_dir']['spr2hf'])); M.pop(); M.pop()
    M.append(('PxMacroWThreeFtSH', fmt(res['lung_ft']['both(W3)-e2e|macroR']['per_dir']['spr2hf'])))
    put('PxSensEcgBoth', 'both retrained-e2e|sensAbn', 'ecg')
    put('PxSpecEcgBoth', 'both retrained-e2e|spec', 'ecg')
    put('PxAccWThreeFrozen', 'both(W3)-e2e|acc', 'lung_frozen')
    put('PxAccWThreeFt', 'both(W3)-e2e|acc', 'lung_ft')
    M.append(('PxMacroEtoEFrozenHS', '%.3f' % res['lung_frozen']['e2e|macroR']['per_dir']['hf2spr']))
    M.append(('PxMacroWThreeHS', '%.3f' % res['lung_frozen']['both(W3)|macroR']['per_dir']['hf2spr']))
    M.append(('PxBoot', '{:,}'.format(B)))
    out = os.path.join(R, 'paper_v17', 'numbers_posthoc_e2e.tex')
    open(out, 'w', encoding='utf-8', newline='\n').write('% POST HOC readings of posthoc/posthoc_e2e_metrics.py (2026-10-25), generated; not pre-registered\n'
                                                      + '\n'.join('\\newcommand{\\%s}{%s}' % m for m in M) + '\n')
    print('wrote', out, len(M), 'macros')


if __name__ == '__main__':
    main()
