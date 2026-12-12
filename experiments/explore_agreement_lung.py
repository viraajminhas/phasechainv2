"""EXPLORATION (development only, target VALIDATION recordings): does agreement between two independently trained copies of
the findings step (labeller) on the new population estimate how reliable that step is there, and does it line up with the
false ceilings of Part 12 (adults to children: large; children to adults: none)?

Per direction and seed: the source segmenter trained on the source's whole FIT (Part 12's seed scheme); labeller copies
trained on two halves of the source FIT patients, split at random (md5('part18half_<p>')) or, for the adult source, by
recording device (HF_Lung cluster prefix: steth vs trunc); every copy applied to the same detected events on the target
VAL recordings; presence features [max P(CAS-type), max P(DAS-type)]; split-half Pearson r and Spearman-Brown 2r/(1+r).
Reference (labels): correlation of the full-FIT labeller's presence with the annotated presence, and the Part 12
rehearsal credits on the same VAL recordings.

  python explore_agreement_lung.py <direction> <seed> [...]"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import run_alloc as RA                                       # noqa: E402
import run_crosspop as CP                                    # noqa: E402
from pv3.data import FIT, VAL, IGN                           # noqa: E402
from pv3 import lseg as L                                    # noqa: E402


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else float('nan')


def sb(r):
    return 2 * r / (1 + r) if r == r and r > -1 else float('nan')


def main():
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    direction = sys.argv[1]; seeds = [int(a) for a in sys.argv[2:]]
    src, tgt, src_ds, tgt_ds = CP.load_pair(direction, 'rehearsal')
    fit = src.idx(FIT); pats = np.asarray(src.patient[fit])
    import hashlib
    h100 = lambda s: int(hashlib.md5(s.encode()).hexdigest(), 16) % 100
    splits = {'random': np.array([h100('part18half_%s' % p) < 50 for p in pats])}
    if src_ds == 'hflung':
        splits['device'] = np.array([str(p).startswith('steth') for p in pats])
    ev = tgt.idx(VAL)
    gold = CP.annotated_presence(tgt, ev, CP.SETS[tgt_ds])[:, :2]
    K = src.cfg['n_find']; sets = CP.SETS[src_ds]
    for seed in seeds:
        S = L.train_tagger(src, fit, seed * 100 + 1, joint=False)
        Lf = L.train_tagger(src, fit, seed * 100 + 2, joint=True)
        Sev = L.predict_probs(S, tgt, ev); s, e, m = L.decode(Sev, tgt)
        pres = lambda lab: CP.feats_on_units(RA.combine(Sev, L.predict_probs(lab, tgt, ev)), s, e, m, K, sets)[:, :2]
        Pf = pres(Lf)
        val = ' '.join('%s %.3f' % (nm, corr(Pf[:, k], gold[:, k])) for k, nm in ((0, 'CAS'), (1, 'DAS')))
        line = ['%s seed %d (%d VAL recs): validity r(full, annotated) %s' % (direction, seed, len(ev), val)]
        for nm, mask in splits.items():
            La = L.train_tagger(src, fit[mask], seed * 100 + 3, joint=True)
            Lb = L.train_tagger(src, fit[~mask], seed * 100 + 4, joint=True)
            Pa, Pb = pres(La), pres(Lb)
            rs = [corr(Pa[:, k], Pb[:, k]) for k in (0, 1)]
            line.append('  %s split (%d/%d patients): split-half r CAS %.3f DAS %.3f -> SB %.3f %.3f'
                        % (nm, mask.sum(), (~mask).sum(), rs[0], rs[1], sb(rs[0]), sb(rs[1])))
            del La, Lb
        print('\n'.join(line), flush=True)
    rd = os.path.join(CP.OUT, 'rehearsal')
    for seed in seeds:
        f = os.path.join(rd, 'crosspop_%s_seed%d.npz' % (direction, seed))
        if os.path.exists(f):
            z = np.load(f); y = z['y']; ok = y != IGN
            a = lambda k: float((z[k][0, 0][ok] == y[ok]).mean())
            print('   rehearsal %s seed %d: textbook credit %+.3f, matched %+.3f, annotation-trained %+.3f'
                  % (direction, seed, a('v01') - a('v00'), a('v01r') - a('v00'), a('v01r') - a('v01r_own')), flush=True)


if __name__ == '__main__':
    main()
