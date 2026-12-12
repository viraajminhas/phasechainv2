"""DEV ONLY (fit -> validation; no test split): a diagnosis COMPOSED from the findings.
On SPRSound and CirCor the recording diagnosis is a function of which finding classes the recording contains
(probe_diag_from_find.py). Here a joint frame tagger (pv3.lseg, joint=True) segments and labels units; each
recording gets per-class presence scores (max unit probability), and a small interpretable consumer maps them
to a diagnosis. Consumers: (a) the ontology rule = tree fitted on ANNOTATED presence (FIT), applied to predicted
presence; (b) tree and (c) logistic regression fitted on the tagger's CROSS-FITTED presence scores on FIT.
Compared with the status-quo (sq) and search-trained (edt) heads executed on the detector's cycles.
usage: python dev_compose.py <dataset> <seed> [<seed> ...]
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import os
import sys
import time

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pv3.data import Data, ROOT, FIT, VAL, IGN          # noqa: E402
from pv3 import repair as R                             # noqa: E402
from pv3 import lseg as L                               # noqa: E402
from pv3 import edt as E                                # noqa: E402
from pv3.clf import patient_folds                       # noqa: E402
from pv3.method import macro_recall                     # noqa: E402
from pv3.metrics import patient_groups, cluster_boot, ci  # noqa: E402


@torch.no_grad()
def presence(data, probs, K):
    """per recording: max unit probability of each finding class [n,K], argmax-unit counts [n,K], units (s,e,m), unit logits."""
    s, e, m = L.decode(probs, data)
    ul = L.unit_logits(probs, s, e, m, K)                     # mean frame log-prob
    up = torch.softmax(ul, -1) * m[..., None]                 # unit distribution, 0 for padding
    maxp = up.max(1).values
    cnt = torch.nn.functional.one_hot(ul.argmax(-1), K).float().mul(m[..., None].float()).sum(1)
    return maxp.cpu().numpy(), cnt.cpu().numpy(), (s, e, m), ul


def crossfit_presence(data, seed, K, n_folds=5):
    fit = data.idx(FIT)
    folds = patient_folds(data.patient[fit], n_folds, seed)
    MP = np.zeros((data.N, K)); CN = np.zeros((data.N, K))
    for k in range(n_folds):
        tag = L.train_tagger(data, fit[folds != k], seed * 10 + k, joint=True)
        ho = fit[folds == k]
        mp, cn, _, _ = presence(data, L.predict_probs(tag, data, ho), K)
        MP[ho], CN[ho] = mp, cn
    return MP, CN


def main():
    ds = sys.argv[1]
    seeds = [int(x) for x in sys.argv[2:]] or [42]
    data = Data(ds, 'audioset')
    K = data.cfg['n_find']
    fit, val = data.idx(FIT), data.idx(VAL)
    it = torch.as_tensor(val, device=data.dev)
    diag = data.diag.cpu().numpy()
    hd = diag[val] != IGN; y = diag[val]
    hf = (data.find_valid[it].sum(1) > 0).cpu().numpy()
    fit_d = fit[diag[fit] != IGN]
    groups = patient_groups(data.patient[val])
    find = data.find.cpu().numpy(); fv = data.find_valid.cpu().numpy()
    gold_pres = np.zeros((data.N, K))
    for i in range(data.N):
        gold_pres[i, find[i][fv[i]]] = 1
    onto = DecisionTreeClassifier(random_state=0).fit(gold_pres[fit_d], diag[fit_d])
    maj = np.bincount(diag[fit_d]).argmax()
    allres = []
    for seed in seeds:
        t0 = time.time()
        MP, CN = crossfit_presence(data, seed, K)
        tag = L.train_tagger(data, fit, seed, joint=True)
        mp, cn, (s, e, m), ul = presence(data, L.predict_probs(tag, data, val), K)
        f1 = R.delivered_prf(data, it, ul, s, e, m)[2].cpu().numpy()
        res = {}
        res['const'] = np.full(len(val), maj)
        res['onto-annot'] = onto.predict(gold_pres[val])                       # upper bound: annotated findings
        res['onto-pred'] = onto.predict((cn > 0).astype(float))
        tree = DecisionTreeClassifier(max_depth=5, min_samples_leaf=5, random_state=seed).fit(MP[fit_d], diag[fit_d])
        res['tree-cf'] = tree.predict(mp)
        lr = LogisticRegression(C=1.0, max_iter=2000).fit(MP[fit_d], diag[fit_d])
        res['lr-cf'] = lr.predict(mp)
        for v in ('sq', 'edt'):
            clf = E.load_variant(data, ROOT, seed, v)
            dp = []
            for i in range(0, len(val), 64):
                sl = slice(i, i + 64)
                dp += R.execute(clf, data, it[sl], data.seg_s[it][sl], data.seg_e[it][sl], data.seg_m[it][sl])[2].argmax(-1).cpu().tolist()
            res[v + '+detector'] = np.array(dp)
        allres.append(res)
        print('\n%s seed %d [%.0fs] | joint-tagger findings F1 %.3f' % (ds, seed, time.time() - t0, f1[hf].mean()))
        print('  %-12s %8s %8s' % ('diagnosis', 'acc', 'macroR'))
        for k, p in res.items():
            print('  %-12s %8.3f %8.3f' % (k, (p[hd] == y[hd]).mean(), macro_recall(y[hd], p[hd], IGN)))
        if ds == 'sprsound' or seed == seeds[0]:
            print('  lr-cf coefficients (class x finding):', np.round(lr.coef_, 2).tolist())
    print('\n%s mean over seeds %s' % (ds, seeds))
    for k in allres[0]:
        print('  %-12s acc %.3f macroR %.3f' % (k, np.mean([(r[k][hd] == y[hd]).mean() for r in allres]),
                                               np.mean([macro_recall(y[hd], r[k][hd], IGN) for r in allres])))
    for a, b in (('lr-cf', 'edt+detector'), ('lr-cf', 'sq+detector'), ('tree-cf', 'edt+detector'), ('onto-pred', 'edt+detector'),
                 ('lr-cf', 'const')):
        A = [(r[a] == y).astype(float) for r in allres]; B = [(r[b] == y).astype(float) for r in allres]

        def fn(ix, A=A, B=B):
            return float(np.mean([(x[ix][hd[ix]] - z[ix][hd[ix]]).mean() for x, z in zip(A, B)]))
        dd = fn(np.arange(len(val))); lo, hi = ci(cluster_boot(groups, fn, n_boot=1000, seed=1))
        per = [float((x[hd] - z[hd]).mean()) for x, z in zip(A, B)]
        print('  %s - %s acc %+.3f [%+.3f, %+.3f] seeds %s' % (a, b, dd, lo, hi, ' '.join('%+.3f' % p for p in per)))
    print('DEV_COMPOSE_DONE')


if __name__ == '__main__':
    main()
