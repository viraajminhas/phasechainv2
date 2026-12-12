"""POST HOC: per-direction intervals for macro recall and per-class recall, annotated pipeline (W3, W2) vs the end-to-end models."""
import os, sys
import numpy as np
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
B = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
SEEDS = (42, 123, 456, 789, 1234)
LUNG = {'hf2spr': ('part12', 'crosspop', 'sprsound'), 'spr2hf': ('part12', 'crosspop', 'hflung'),
        'hf2icbhi': ('part13', 'mca', 'icbhi_rec'), 'spr2icbhi': ('part13', 'mca', 'icbhi_rec')}
rng = np.random.default_rng(7)
for e2e_part, e2e_prefix, lab in (('part16', 'e2e16', 'frozen'), ('part21', 'e2e21', 'fine-tuned')):
    print('\n=====', lab, 'end-to-end')
    for d, (part, prefix, target) in LUNG.items():
        files = []
        for s in SEEDS:
            for g in range(5):
                zp = np.load(os.path.join(R, 'artifacts', part, prefix, 'cf', '%s_%s_s%d_g%d_out.npz' % (prefix, d, s, g)))
                ze = np.load(os.path.join(R, 'artifacts', e2e_part, e2e_prefix, 'cf', '%s_%s_s%d_g%d.npz' % (e2e_prefix, target, s, g)))
                oS, oL = ([str(o) for o in zp['opts']],) * 2 if part == 'part12' else ([str(o) for o in zp['opts_S']], [str(o) for o in zp['opts_L']])
                pos = {int(k): n for n, k in enumerate(ze['idx'])}; sel = np.array([pos[int(k)] for k in zp['idx']])
                keep = zp['y'] >= 0
                files.append((s, zp['y'][keep], ze['e2e'][sel][keep], zp['v00'][oS.index('1'), oL.index('1')][keep], zp['v00'][oS.index('src'), oL.index('1')][keep], zp['patient'][keep]))
        pats = sorted(set(np.concatenate([f[5] for f in files]).tolist())); pid = {p: i for i, p in enumerate(pats)}
        P, F = len(pats), len(files); cs = np.array([SEEDS.index(f[0]) for f in files])
        N = np.zeros((F, P, 4)); H = np.zeros((3, F, P, 4))
        for fi, (s, y, e, w3, w2, pat) in enumerate(files):
            ix = np.array([pid[p] for p in pat])
            np.add.at(N[fi], (ix, y), 1)
            for mi, pred in enumerate((e, w3, w2)):
                np.add.at(H[mi, fi], (ix, y), (pred == y).astype(float))
        def stat(wp, ws):
            n = (N * wp[None, :, None]).sum(1); w = ws[cs]; w = w / w.sum()
            out = np.zeros((3, 5))
            for mi in range(3):
                h = (H[mi] * wp[None, :, None]).sum(1)
                with np.errstate(invalid='ignore', divide='ignore'):
                    rec = np.where(n > 0, h / n, np.nan)
                macro = np.array([np.nanmean(r) for r in rec])
                out[mi, 0] = (macro * w).sum()
                for c in range(4):
                    rc = np.nan_to_num(rec[:, c]); wc = w * (n[:, c] > 0); out[mi, 1 + c] = (rc * wc).sum() / max(wc.sum(), 1e-9)
            return out
        p0 = stat(np.ones(P), np.ones(5)); dr = np.empty((B, 3, 5))
        for b in range(B):
            wp = np.bincount(rng.integers(P, size=P), minlength=P).astype(float); ws = np.bincount(rng.integers(5, size=5), minlength=5).astype(float)
            dr[b] = stat(wp, ws)
        names = ('macroR', 'rec0', 'rec1', 'rec2', 'rec3')
        print('--- %-9s (%d patients)  %s' % (d, P, '  '.join('%-24s' % n for n in names)))
        for mi, m in enumerate(('e2e', 'pipeW3', 'pipeW2')):
            print('   %-7s %s' % (m, '  '.join('%.3f [%.3f, %.3f]     ' % (p0[mi, k], np.percentile(dr[:, mi, k], 2.5), np.percentile(dr[:, mi, k], 97.5)) for k in range(5))))
        for mi, m in ((1, 'W3-e2e'), (2, 'W2-e2e')):
            dd = dr[:, mi] - dr[:, 0]; d0 = p0[mi] - p0[0]
            print('   %-7s %s' % (m, '  '.join('%+.3f [%+.3f, %+.3f] p=%.3f' % (d0[k], np.percentile(dd[:, k], 2.5), np.percentile(dd[:, k], 97.5), (1 + (dd[:, k] <= 0).sum()) / (B + 1)) for k in range(5))))
