"""Development probe (VALIDATION only): porting an adult pipeline (HF_Lung) to children (SPRSound). Which step must be
re-annotated on the new population, and how much? Decoupled PhaseChain: segmenter S and labeller L from either the
source (trained on all HF_Lung FIT) or the target (trained on a fraction of SPRSound FIT patients); the label model is
always refit on SPRSound FIT record labels (cross-fitted for SPRSound-trained taggers). Record accuracy, macro recall and
abnormal-record recall on SPRSound VAL for every (S, L) combination, the segmenters' event F1 on SPRSound VAL, and the
ceiling credits (annotated-event and annotated-finding substitutions) at every state.
  python probe_crosspop.py <seed> [...]
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import sys
import time

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, r'C:\Projects\PhaseChainV3')
import hf_common as H                                   # noqa: E402
import run_alloc as RA                                  # noqa: E402
import run_compose as RC                                # noqa: E402
from pv3.data import Data, FIT, VAL, IGN                # noqa: E402
from pv3 import lseg as L                               # noqa: E402

FR = (0.0625, 0.25, 1.0)
SPR_TO_HF = np.array([0, 2, 2, 2, 1, 1, 3])              # SPR findings -> HF classes (none, crackle, wheeze-type, both)


def crossfit(data, fit, folds, sub, seed, joint, salt):
    """cross-fitted probs on `fit` and the final model, for the fractions FR (mirrors run_alloc.crossfit_models)."""
    out = {}
    pos = {f: set(sub[f].tolist()) for f in FR}
    for f in FR:
        cf = []
        for k in range(RA.N_FOLDS):
            tr = np.array([j for j in range(len(fit)) if folds[j] != k and j in pos[f]])
            ho = np.flatnonzero(folds == k)
            tag = L.train_tagger(data, fit[tr], seed * 100 + salt + k, joint=joint)
            cf.append((ho, L.predict_probs(tag, data, fit[ho]).cpu())); del tag
        T, C = cf[0][1].shape[1], cf[0][1].shape[2]
        arr = torch.zeros(len(fit), T, C)
        for ho, p in cf:
            arr[torch.as_tensor(ho)] = p
        out[f] = (arr, L.train_tagger(data, fit[sub[f]], seed * 100 + salt + 9, joint=joint))
    return out


def metrics(pred, y):
    ok = y != IGN; p, t = pred[ok], y[ok]
    acc = (p == t).mean()
    mrec = np.mean([(p[t == c] == c).mean() for c in np.unique(t)])
    arec = (p[t != 0] == t[t != 0]).mean()
    return acc, mrec, arec


def main():
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    hf = H.load('hflung'); spr = Data('sprsound', 'audioset')
    fit, ev = spr.idx(FIT), spr.idx(VAL)
    yfit, yev = spr.diag.cpu().numpy()[fit], spr.diag.cpu().numpy()[ev]
    fit_d = yfit != IGN
    it_ev = torch.as_tensor(ev, device=spr.dev)
    gs, ge, gm = spr.gt_s[it_ev], spr.gt_e[it_ev], spr.gt_m[it_ev]
    gold_spr = spr.find.cpu().numpy()                       # [N, G] SPR finding ids
    for seed in [int(x) for x in sys.argv[1:]]:
        t0 = time.time()
        hf_fit = hf.idx(FIT)
        S_hf = L.train_tagger(hf, hf_fit, seed * 100 + 1, joint=False)
        L_hf = L.train_tagger(hf, hf_fit, seed * 100 + 2, joint=True)
        folds = RA.patient_folds(spr.patient[fit], RA.N_FOLDS, seed)
        subA = RA.nested_subsets(spr.patient[fit], RA.SUB_SEED_S + seed)
        subB = RA.nested_subsets(spr.patient[fit], RA.SUB_SEED_L + seed)
        S = crossfit(spr, fit, folds, subA, seed, False, 10)
        Lm = crossfit(spr, fit, folds, subB, seed, True, 50)
        # probabilities on FIT (cross-fitted for SPR models, direct for HF models) and on VAL
        Sfit = {'HF': L.predict_probs(S_hf, spr, fit).cpu()}; Sev = {'HF': L.predict_probs(S_hf, spr, ev)}
        Lfit = {'HF': L.predict_probs(L_hf, spr, fit).cpu()}; Lev = {'HF': L.predict_probs(L_hf, spr, ev)}
        for f in FR:
            Sfit['SPR %.4g' % f] = S[f][0]; Sev['SPR %.4g' % f] = L.predict_probs(S[f][1], spr, ev)
            Lfit['SPR %.4g' % f] = Lm[f][0]; Lev['SPR %.4g' % f] = L.predict_probs(Lm[f][1], spr, ev)
        Kof = lambda name: 4 if name == 'HF' else 7
        # segmenter event F1 on VAL
        for sn, sp in Sev.items():
            s, e, m = L.decode(sp, spr)
            h, npred, nann, _ = RA.match_units(s, e, m, gs, ge, gm)
            print('seed %d  segmenter %-10s event F1 on SPR VAL %.3f (units/rec %.1f; annotated %.1f)' % (
                seed, sn, 2 * h.sum() / max(1, npred.sum() + nann.sum()), npred.mean(), nann.mean()), flush=True)
        print('seed %d  rows: segmenter; cols: labeller. acc / macro recall / abnormal recall | credits seg, lab (acc)' % seed)
        for sn in Sev:
            row = []
            for ln in Lev:
                K = Kof(ln)
                prf = RA.combine(Sfit[sn], Lfit[ln]).to(spr.dev); pre = RA.combine(Sev[sn], Lev[ln])
                sf, ef, mf = L.decode(Sfit[sn].to(spr.dev), spr); se, ee, me = L.decode(Sev[sn], spr)
                Xf = RC.unit_presence(prf, sf, ef, mf, K)[0]
                lr = LogisticRegression(C=RC.LR_C, max_iter=5000).fit(Xf[fit_d], yfit[fit_d])
                X00 = RC.unit_presence(pre, se, ee, me, K)[0]
                a, mr, ar = metrics(lr.predict(X00), yev)
                # ceiling credits on VAL: annotated events (10) and annotated findings on S's events (01)
                X10 = RC.unit_presence(pre, gs, ge, gm, K)[0]
                lab = RA.gold_labels_on(spr, it_ev, se, ee, me)                       # SPR finding ids on S units
                lab_np = lab.cpu().numpy()
                if K == 4:
                    lab = torch.as_tensor(SPR_TO_HF[np.clip(lab_np, 0, 6)], device=spr.dev)
                X01 = RA.presence_from_labels(lab, me, K)
                a10 = metrics(lr.predict(X10), yev)[0]; a01 = metrics(lr.predict(X01), yev)[0]
                row.append('%.3f/%.3f/%.3f|%+.3f,%+.3f' % (a, mr, ar, a10 - a, a01 - a))
            print('  S=%-10s ' % sn + '  '.join('L=%-9s %s' % (ln, v) for ln, v in zip(Lev, row)), flush=True)
        print('seed %d done [%.0fs]; majority on VAL %.3f' % (seed, time.time() - t0, (yev[yev != IGN] == np.bincount(yfit[fit_d]).argmax()).mean()), flush=True)
    print('PROBE_DONE', flush=True)


if __name__ == '__main__':
    main()
