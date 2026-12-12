"""Internal replication of Part 4 on the training pool by patient-grouped cross-fitting.

For every seed and every one of the 5 patient folds of FIT that run_seed uses
(clf.patient_folds(patient[fit], 5, seed)), each head variant is trained with pv3.edt.train_variant on
the other four folds (training seed seed*10+k, the variant's frozen E*), and executed on the held-out
fold on exactly the same cycle sets for every variant:
  gold      the annotated cycles (oracle)
  detector  the detector's cycles (the deployed cascade)
  cand[c]   each of the 31 annotation-free candidates of R.candidates (generated once per fold and
            seed with a fixed generator, shared by all variants)
Nothing here reads the validation or the test split: training and evaluation recordings are both
inside FIT, and the held-out fold's patients are never in the training folds.

Output: crossfit/crossfit_{ds}_{backbone}_seed{s}.npz with, per variant v,
  v_dpred_gold [n], v_dpred_det [n], v_dpred_cand [n, 31]   predicted diagnosis
  v_dl_gold [n], v_dl_det [n], v_df_gold [n], v_df_det [n]  findings recall and precision-aware F1
plus idx, patient, fold, diag, has_diag, has_find, cand_kind [31].

usage: python run_crossfit.py <dataset> <backbone> <seed> [<seed> ...]
       (env PV3_CF_VARIANTS=sq,edt,jit,det to choose variants; default sq,edt,jit,det)
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pv3.data import Data, ROOT, FIT, IGN                          # noqa: E402
from pv3.clf import patient_folds                                  # noqa: E402
from pv3 import edt as E                                           # noqa: E402
from pv3 import repair as R                                        # noqa: E402
from pv3 import chain as CH                                        # noqa: E402

N_PERTURB = 12


def estar_for(ds, backbone, variant):
    if variant == 'sq':
        info = json.load(open(os.path.join(ROOT, 'out', f'estar_{ds}_{backbone}.json')))
        return int(info['e_star']), None
    info = json.load(open(E.estar_path(ROOT, ds, backbone, variant)))
    vp = {k: info[k] for k in ('sigma', 'K') if k in info}
    return int(info['e_star']), (vp or None)


@torch.no_grad()
def execute_fold(clf, data, idx, cands_by_batch, B):
    """Executed outcomes of one head on gold, detector and all candidates for the held-out recordings."""
    clf.eval()
    dp_gold, dp_det, dp_cand, dl_gold, dl_det, df_gold, df_det = [], [], [], [], [], [], []
    for bi, i in enumerate(range(0, len(idx), B)):
        it = torch.as_tensor(idx[i:i + B], device=data.dev)
        q, f, d, s2, e2, m2 = R.execute(clf, data, it, data.gt_s[it], data.gt_e[it], data.gt_m[it])
        sh, _, f1, _ = R.delivered_prf(data, it, f, s2, e2, m2)
        dp_gold.append(d.argmax(-1).cpu()); dl_gold.append(sh.cpu()); df_gold.append(f1.cpu())
        q, f, d, s2, e2, m2 = R.execute(clf, data, it, data.seg_s[it], data.seg_e[it], data.seg_m[it])
        sh, _, f1, _ = R.delivered_prf(data, it, f, s2, e2, m2)
        dp_det.append(d.argmax(-1).cpu()); dl_det.append(sh.cpu()); df_det.append(f1.cpu())
        ex = CH.execute_all(clf, data, it, cands_by_batch[bi])
        dp_cand.append(ex['d'].argmax(-1).cpu())
    cat = lambda xs: torch.cat(xs).numpy()
    return cat(dp_gold), cat(dp_det), cat(dp_cand), cat(dl_gold), cat(dl_det), cat(df_gold), cat(df_det)


def main():
    ds, backbone = sys.argv[1], sys.argv[2]
    seeds = [int(s) for s in sys.argv[3:]] or [42]
    variants = os.environ.get('PV3_CF_VARIANTS', 'sq,edt,jit,det').split(',')
    data = Data(ds, backbone)
    fit = data.idx(FIT)
    out_dir = os.path.join(ROOT, 'crossfit')
    os.makedirs(out_dir, exist_ok=True)
    cfg = {v: estar_for(ds, backbone, v) for v in variants}
    print('%s/%s crossfit on FIT (%d recordings, %d patients); variants %s; E* %s'
          % (ds, backbone, len(fit), len(set(data.patient[fit])), variants, {v: c[0] for v, c in cfg.items()}), flush=True)
    B = 32
    for seed in seeds:
        path = os.path.join(out_dir, f'crossfit_{ds}_{backbone}_seed{seed}.npz')
        if os.path.exists(path):
            print('seed %d: exists, kept (%s)' % (seed, path), flush=True)
            continue
        t0 = time.time()
        folds = patient_folds(data.patient[fit], 5, seed)
        order = np.concatenate([fit[folds == k] for k in range(5)])
        fold_of = np.concatenate([np.full((folds == k).sum(), k) for k in range(5)])
        keys = ('dp_gold', 'dp_det', 'dp_cand', 'dl_gold', 'dl_det', 'df_gold', 'df_det')
        res = {v: {k: [] for k in keys} for v in variants}
        kinds = None
        for k in range(5):
            tr, te = fit[folds != k], fit[folds == k]
            gen = torch.Generator(device=data.dev); gen.manual_seed(seed * 1000 + k)
            cands_by_batch = []
            for i in range(0, len(te), B):
                it = torch.as_tensor(te[i:i + B], device=data.dev)
                cands = R.candidates(data, it, gen, n_perturb=N_PERTURB)
                cands_by_batch.append(cands)
                if kinds is None:
                    kinds = np.array([c[3] for c in cands])
            for v in variants:
                e_star, vp = cfg[v]
                model, _ = E.train_variant(data, tr, seed * 10 + k, e_star, v, vp)
                outs = execute_fold(model, data, te, cands_by_batch, B)
                for key, val in zip(keys, outs):
                    res[v][key].append(val)
                del model
                torch.cuda.empty_cache()
            print('seed %d fold %d done [%.0fs]' % (seed, k, time.time() - t0), flush=True)
        it_all = torch.as_tensor(order, device=data.dev)
        diag = data.diag[it_all].cpu().numpy()
        save = dict(idx=order, patient=data.patient[order], fold=fold_of, diag=diag, has_diag=diag != IGN,
                    has_find=(data.find_valid[it_all].sum(1) > 0).cpu().numpy(), cand_kind=kinds)
        for v in variants:
            for key in res[v]:
                save[f'{v}_{key}'] = np.concatenate(res[v][key])
        np.savez(path, **save)
        hd = save['has_diag']
        line = ' | '.join('%s det %.3f gold %.3f cand %.3f' % (
            v, (save[f'{v}_dp_det'] == diag)[hd].mean(), (save[f'{v}_dp_gold'] == diag)[hd].mean(),
            (save[f'{v}_dp_cand'] == diag[:, None])[hd].mean()) for v in variants)
        print('seed %d saved %s [%.0fs]\n  %s' % (seed, os.path.basename(path), time.time() - t0, line), flush=True)
    print('CROSSFIT_DONE', ds, backbone, flush=True)


if __name__ == '__main__':
    main()
