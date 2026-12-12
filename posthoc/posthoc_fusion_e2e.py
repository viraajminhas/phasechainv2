"""POST HOC (2026-10-25, after every read; not pre-registered): can the pipeline, combined with the end-to-end model's own
decision, beat the end-to-end model alone on held-out patients? The saved end-to-end outputs hold hard decisions only, so
every combination here is a fixed rule with no trained weights:
  defer(t): the pipeline consumer's label if its highest class probability is at least t, else the end-to-end decision;
  vote:     majority of {end-to-end, matched consumer, annotation-trained consumer (status quo)}; no majority -> end-to-end.
Pipeline states: ECG (Parts 15/20 files): transferred state only (probabilities of other states were not saved);
lung (Part 12 and Part 13 files paired with the Part 16 frozen-feature and Part 21 fine-tuned end-to-end files by recording
index): transferred, findings re-annotated on all target patients (source segmenter kept; the paper's W2 state), both
steps re-annotated (W3 state).
Accuracy per file; equal-weight mean over the 25 files of a direction; 95% crossed bootstrap (patients x seeds) per direction
and pooled. Everything printed; nothing is selected.
  python posthoc/posthoc_fusion_e2e.py [B]
"""
import json
import os
import sys

import numpy as np

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, R)
import score_part23 as SC   # noqa: E402  (tables / means: per-patient sums and crossed-bootstrap means)

B = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
SEEDS = (42, 123, 456, 789, 1234)
GROUPS = (0, 1, 2, 3, 4)
TAUS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)


def rules(y, e2e, P_matched, P_sq):
    out = {}
    out['e2e'] = (e2e == y)
    lab_m = P_matched.argmax(1); conf_m = P_matched.max(1)
    out['pipe'] = (lab_m == y)
    for t in TAUS:
        fused = np.where(conf_m >= t, lab_m, e2e)
        out['defer%.2f' % t] = (fused == y)
    if P_sq is not None:
        lab_s = P_sq.argmax(1)
        out['sq'] = (lab_s == y)
        out['vote'] = (np.where(lab_m == lab_s, lab_m, e2e) == y)
    return out


def summarize(Z, names, B, rng, label):
    per = {}
    for d in Z:
        T = SC.tables(Z[d])
        P, ns = T['n_pat'], T['n_seeds']
        m0 = SC.means(T, np.ones(P), np.ones(ns))
        draws = np.empty((B, len(names)))
        for b in range(B):
            wp = np.bincount(rng.integers(P, size=P), minlength=P).astype(float)
            ws = np.bincount(rng.integers(ns, size=ns), minlength=ns).astype(float)
            draws[b] = SC.means(T, wp, ws)
        per[d] = (m0, draws, P)
    dirs = list(Z)
    pooled0 = np.mean([per[d][0] for d in dirs], 0)
    pooledD = np.mean([per[d][1] for d in dirs], 0)
    ie = names.index('e2e')
    print('\n=== %s: %d directions, patients per direction %s' % (label, len(dirs), {d: per[d][2] for d in dirs}))
    print('%-10s %-26s %s' % ('method', 'pooled acc [95%]', '  '.join('%-8s' % d for d in dirs)))
    for i, n in enumerate(names):
        print('%-10s %.3f [%.3f, %.3f]      %s' % (n, pooled0[i], np.percentile(pooledD[:, i], 2.5), np.percentile(pooledD[:, i], 97.5),
                                                  '  '.join('%.3f   ' % per[d][0][i] for d in dirs)))
    print('--- minus e2e (pooled [95%]; one-sided p; per direction):')
    res = {}
    for i, n in enumerate(names):
        if n == 'e2e':
            continue
        diff0 = pooled0[i] - pooled0[ie]
        dd = pooledD[:, i] - pooledD[:, ie]
        p = (1 + (dd <= 0).sum()) / (B + 1)
        perd = {d: float(per[d][0][i] - per[d][0][ie]) for d in dirs}
        guard = all(v > 0 for v in perd.values())
        res[n] = dict(T=float(diff0), lo=float(np.percentile(dd, 2.5)), hi=float(np.percentile(dd, 97.5)), p=float(p), per_dir=perd, guard=bool(guard))
        print('%-10s %+.4f [%+.4f, %+.4f] p=%.4f %s  %s' % (n, diff0, res[n]['lo'], res[n]['hi'], p, 'ALL>0' if guard else '     ',
                                                           '  '.join('%+.3f ' % perd[d] for d in dirs)))
    return res


def ecg(rng):
    DIRS = (('part15', 'ecg15', 'mit2sv'), ('part15', 'ecg15', 'sv2mit'), ('part20', 'ecg20', 'mit2inc'), ('part20', 'ecg20', 'sv2inc'),
            ('part20', 'ecg20', 'inc2mit'), ('part20', 'ecg20', 'inc2sv'))
    Z, names = {}, None
    for part, sub, d in DIRS:
        Z[d] = []
        for s in SEEDS:
            for g in GROUPS:
                z = np.load(os.path.join(R, 'artifacts', part, sub, 'cf', '%s_%s_s%d_g%d_out.npz' % (sub, d, s, g)))
                out = rules(z['y'], z['e2e'], z['pr_v00'], z['pr_v01r_own'])
                names = list(out)
                Z[d].append((s, np.array([out[n] for n in names], float), z['patient']))
    return summarize(Z, names, B, rng, 'ECG, transferred pipeline (no target annotation) + end-to-end CNN decision')


# lung directions: (pipeline part, file prefix, e2e target name)
LUNG = {'hf2spr': ('part12', 'crosspop', 'sprsound'), 'spr2hf': ('part12', 'crosspop', 'hflung'),
        'hf2icbhi': ('part13', 'mca', 'icbhi_rec'), 'spr2icbhi': ('part13', 'mca', 'icbhi_rec')}
STATES = {'transferred': ('src', 'src'), 'findings re-annotated (W2)': ('src', '1'), 'both re-annotated (W3)': ('1', '1')}


def load_pipe(part, prefix, d, s, g):
    sub = 'crosspop' if part == 'part12' else 'mca'
    z = np.load(os.path.join(R, 'artifacts', part, sub, 'cf', '%s_%s_s%d_g%d_out.npz' % (prefix, d, s, g)))
    if part == 'part12':
        oS = oL = [str(o) for o in z['opts']]
    else:
        oS, oL = [str(o) for o in z['opts_S']], [str(o) for o in z['opts_L']]
    return z, oS, oL


def lung(rng, e2e_part, e2e_prefix, label):
    results = {}
    for state_name, (sS, sL) in STATES.items():
        Z, names = {}, None
        for d, (part, prefix, target) in LUNG.items():
            Z[d] = []
            for s in SEEDS:
                for g in GROUPS:
                    zp, oS, oL = load_pipe(part, prefix, d, s, g)
                    ze = np.load(os.path.join(R, 'artifacts', e2e_part, e2e_prefix, 'cf', '%s_%s_s%d_g%d.npz' % (e2e_prefix, target, s, g)))
                    pos = {int(k): n for n, k in enumerate(ze['idx'])}
                    sel = np.array([pos[int(k)] for k in zp['idx']])
                    assert np.array_equal(ze['y'][sel], zp['y']), 'label mismatch %s s%d g%d' % (d, s, g)
                    P = zp['p00'][oS.index(sS), oL.index(sL)]
                    out = rules(zp['y'], ze['e2e'][sel], P, None)
                    names = list(out)
                    Z[d].append((s, np.array([out[n] for n in names], float), zp['patient']))
        results[state_name] = summarize(Z, names, B, rng, 'LUNG four transfers vs %s, pipeline state: %s' % (label, state_name))
    return results


def main():
    rng = np.random.default_rng(20261025)
    res = {'ecg': ecg(rng)}
    res['lung_vs_frozen_e2e'] = lung(rng, 'part16', 'e2e16', 'frozen-feature end-to-end (Part 16)')
    res['lung_vs_finetuned_e2e'] = lung(rng, 'part21', 'e2e21', 'fine-tuned end-to-end (Part 21)')
    json.dump(res, open(os.path.join(R, 'artifacts', 'posthoc_fusion_e2e.json'), 'w'), indent=1, default=float)


if __name__ == '__main__':
    main()
