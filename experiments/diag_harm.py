"""Diagnostic (VALIDATION only): why does the verifier-repaired segmentation hurt the SPRSound
diagnosis, and do simple consequence-aware selection rules avoid it?

For every validation recording: generate the 31 candidates, execute ALL of them, and compare
selection rules on executed outcomes (delivered findings, diagnosis accuracy, agreement):
  detector        candidate 0
  ZW              argmax segmentation verifier (the current method)
  ZW+agree        argmax ZW among candidates whose diagnosis agrees with the detector's
  ZW*p_ref        ZW logit + log p(reference diagnosis under the candidate)
  ZW*conf_d       ZW logit + log diagnosis confidence
  chain-LR        logistic regression on chain features trained on FIT candidates to predict
                  "candidate is a good segmentation AND diagnosis correct" (leak-free: fit only)
  oracle          annotated cycles
Also prints, per candidate kind, the executed diagnosis accuracy and the ZW score distribution.

usage: python diag_harm.py <dataset> <backbone> <seed>
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import os
import sys
import time

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pv3.data import Data, ROOT, FIT, VAL, IGN, boundary_iou, IOU_TAU   # noqa: E402
from pv3.outputs import Outputs                                        # noqa: E402
from pv3.clf import Clf                                                # noqa: E402
from pv3 import repair as R                                            # noqa: E402
from pv3 import chain as CH                                            # noqa: E402
from run_repair import train_seg_scorer, N_PERTURB                     # noqa: E402


def run_split(data, clf, scorer, idx, gen, rng):
    model, mu, sd = scorer
    dev = data.dev
    out = dict(feat=[], deliv=[], diag=[], iou=[], kind=[], diag_label=[], has_find=[], has_diag=[], gt_ok=[])
    B = 24
    for i in range(0, len(idx), B):
        ii = idx[i:i + B]
        it = torch.as_tensor(ii, device=dev)
        cands = R.candidates(data, it, gen, n_perturb=N_PERTURB)
        sc = R.score_candidates(model, mu, sd, data, it, cands)                  # [B, C]
        ex = CH.execute_all(clf, data, it, cands)
        feat = CH.chain_features(ex, sc)                                         # [B, C, k]
        diag = data.diag[it]
        C = len(cands)
        deliv = torch.zeros(len(ii), C, device=dev); iou = torch.zeros(len(ii), C, device=dev)
        for c in range(C):
            share, hf = R.delivered(data, it, ex['f'][:, c], ex['s'][:, c], ex['e'][:, c], ex['m'][:, c])
            deliv[:, c] = share
            s, e, m, _ = cands[c]
            iou[:, c] = boundary_iou(s, e, m, data.gt_s[it], data.gt_e[it], data.gt_m[it])
        dg = (ex['d'].argmax(-1) == diag[:, None]).float()
        out['feat'].append(feat.cpu()); out['deliv'].append(deliv.cpu()); out['diag'].append(dg.cpu()); out['iou'].append(iou.cpu())
        out['kind'] = ex['kind'].cpu()
        out['has_find'].append((data.find_valid[it].sum(1) > 0).cpu()); out['has_diag'].append((diag != IGN).cpu())
        # oracle outcome
        q, f, d, s2, e2, m2 = R.execute(clf, data, it, data.gt_s[it], data.gt_e[it], data.gt_m[it])
        share_o, _ = R.delivered(data, it, f, s2, e2, m2)
        out['gt_ok'].append(torch.stack([share_o, (d.argmax(-1) == diag).float()], 1).cpu())
    for k in ('feat', 'deliv', 'diag', 'iou', 'has_find', 'has_diag', 'gt_ok'):
        out[k] = torch.cat(out[k]).numpy()
    out['kind'] = out['kind'].numpy()
    return out


def main():
    ds, backbone, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
    t0 = time.time()
    data = Data(ds, backbone)
    o = Outputs(data, seed)
    dev = data.dev
    fit, val = data.idx(FIT), data.idx(VAL)
    if os.environ.get('PV3_TEST') == '1':       # exploratory look at the already-unblinded test split
        from pv3.data import TEST
        fit, val = np.concatenate([fit, val]), data.idx(TEST)
        print('TEST MODE (exploratory; scorer and chain-LR trained on the training pool)', flush=True)
    clf = Clf(data.cfg).to(dev)
    clf.load_state_dict(torch.load(os.path.join(ROOT, 'out', f'{ds}_{backbone}_seed{seed}_final.pt'), map_location=dev))
    clf.eval()
    scorer = train_seg_scorer(data, o, 'ZW', fit, seed * 100 + 77)
    gen = torch.Generator(device=dev); gen.manual_seed(seed + 5)
    rng = np.random.default_rng(seed)
    # fit split: candidates executed with the FINAL model (in-sample for the classifier, but the
    # chain-LR only learns how chain features relate to candidate quality; validation is the test)
    F_ = run_split(data, clf, scorer, fit, gen, rng)
    V_ = run_split(data, clf, scorer, val, gen, rng)
    print('executed all candidates [%.0fs]' % (time.time() - t0), flush=True)

    hf, hd = V_['has_find'], V_['has_diag']
    C = V_['feat'].shape[1]
    kind = V_['kind']
    print('\n%s/%s seed %d | VALIDATION %d recordings | per-kind executed diagnosis accuracy and mean ZW score' % (ds, backbone, seed, len(val)))
    for k, name in enumerate(['detector', 'perturb', 'merge', 'split', 'grid']):
        cm = kind == k
        if cm.any():
            print('  %-9s n_cand %2d | diag acc %.3f | delivered %.3f | ZW score %.2f' % (name, cm.sum(), V_['diag'][hd][:, cm].mean(), V_['deliv'][hf][:, cm].mean(), V_['feat'][:, cm, 0].mean()))

    # ---- selection rules
    feat = V_['feat']
    zw = feat[..., 0]
    rules = {}
    rules['detector'] = np.zeros(len(val), int)
    rules['ZW'] = zw.argmax(1)
    agree = feat[..., 3] > 0.5
    rules['ZW+agree'] = np.where(agree, zw, -1e9).argmax(1)
    rules['ZW+log p_ref'] = (zw + np.log(feat[..., 4] + 1e-6)).argmax(1)
    rules['ZW+log conf_d'] = (zw + np.log(feat[..., 1] + 1e-6)).argmax(1)
    rules['conf_d only'] = feat[..., 1].argmax(1)
    # chain-LR: trained on FIT candidates; target = candidate's executed diagnosis correct AND symmetric IoU >= 0.5
    Xf = F_['feat'].reshape(-1, F_['feat'].shape[-1]); yf = ((F_['diag'] > 0.5) & (F_['iou'] >= IOU_TAU)).reshape(-1)
    keepf = np.repeat(F_['has_diag'], F_['feat'].shape[1])
    lr = LogisticRegression(max_iter=3000, C=1.0).fit(Xf[keepf], yf[keepf])
    pv = lr.decision_function(feat.reshape(-1, feat.shape[-1])).reshape(len(val), C)
    rules['chain-LR'] = pv.argmax(1)
    # chain-LR with delivered-findings target
    yf2 = (F_['deliv'] >= np.maximum(F_['deliv'][:, :1], 0.01)).reshape(-1) & yf
    lr2 = LogisticRegression(max_iter=3000, C=1.0).fit(Xf[keepf], yf2[keepf])
    rules['chain-LR2'] = lr2.decision_function(feat.reshape(-1, feat.shape[-1])).reshape(len(val), C).argmax(1)
    ar = np.arange(len(val))
    print('\n%-16s %8s %10s %9s' % ('rule', 'sym-IoU', 'delivered', 'diag acc'))
    for name, pick in rules.items():
        print('%-16s %8.3f %10.3f %9.3f' % (name, V_['iou'][ar, pick].mean(), V_['deliv'][ar, pick][hf].mean(), V_['diag'][ar, pick][hd].mean()))
    print('%-16s %8s %10.3f %9.3f' % ('oracle', '1.000', V_['gt_ok'][hf, 0].mean(), V_['gt_ok'][hd, 1].mean()))
    print('chain-LR coefficients (seg, conf_d, ent_d, agree, p_ref, conf_f, ncyc, conf_q):', np.round(lr.coef_[0], 2))
    sub = 'test' if os.environ.get('PV3_TEST') == '1' else 'dev'       # never let a test-mode run overwrite a validation file
    os.makedirs(os.path.join(ROOT, sub), exist_ok=True)
    np.savez(os.path.join(ROOT, sub, f'diag_harm_{ds}_{backbone}_seed{seed}.npz'), **{k: v for k, v in V_.items()})
    print('DIAG_DONE [%.0fs]' % (time.time() - t0))


if __name__ == '__main__':
    main()
