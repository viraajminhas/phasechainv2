"""Upstream-perturbation consistency as a label-free diagnosis-error detector (VALIDATION only).

For each recording, execute the classifier on the 31 annotation-free candidate segmentations
(detector, perturbations, merge, split, periodicity grids) and summarise how stable the
recording-level outputs are. Scores (higher = diagnosis more likely correct):
  consist     share of candidates whose diagnosis equals the detector-cycle diagnosis
  consist_g   the same over grid candidates only
  p_ref       mean probability the candidates assign to the detector-cycle diagnosis
  conf        max softmax under the detector's cycles (baseline, same classifier)
  ens         5-model ensemble probability of the predicted class (Outputs baseline)
  sites       same-patient agreement (Outputs label-free check)
Also for the FINDING step (recording level): mean per-cycle agreement is not defined across
candidates (cycles differ), so we report the stability of the recording-level finding histogram
(cosine similarity of the candidate's finding histogram with the detector's).

usage: python consistency_check.py <dataset> <backbone> <seed> [<seed> ...]
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pv3.data import Data, ROOT, VAL, IGN           # noqa: E402
from pv3.outputs import Outputs                    # noqa: E402
from pv3.clf import Clf                            # noqa: E402
from pv3 import repair as R                        # noqa: E402
from pv3 import chain as CH                        # noqa: E402
from pv3.metrics import auroc                      # noqa: E402
from run_repair import N_PERTURB                   # noqa: E402


@torch.no_grad()
def scores_for(data, clf, idx, gen):
    dev = data.dev
    out = {k: [] for k in ('consist', 'consist_g', 'p_ref', 'conf', 'hist_sim', 'ok', 'has', 'find_ok', 'find_has')}
    nf = data.cfg['n_find']
    B = 24
    for i in range(0, len(idx), B):
        ii = idx[i:i + B]
        it = torch.as_tensor(ii, device=dev)
        cands = R.candidates(data, it, gen, n_perturb=N_PERTURB)
        ex = CH.execute_all(clf, data, it, cands)
        pd = ex['d'].softmax(-1)
        ref = ex['d'][:, 0].argmax(-1)
        agree = (ex['d'].argmax(-1) == ref[:, None]).float()
        out['consist'].append(agree.mean(1).cpu())
        out['consist_g'].append(agree[:, -16:].mean(1).cpu())
        out['p_ref'].append(pd.gather(-1, ref[:, None, None].expand(-1, pd.shape[1], 1))[..., 0].mean(1).cpu())
        out['conf'].append(pd[:, 0].max(-1).values.cpu())
        # finding histogram stability
        fh = torch.nn.functional.one_hot(ex['f'].argmax(-1), nf).float() * ex['m'][..., None].float()
        hist = fh.sum(2) / ex['m'].float().sum(2, keepdim=True).clamp(min=1)                # [B,C,nf]
        h0 = hist[:, :1]
        cos = torch.nn.functional.cosine_similarity(hist, h0.expand_as(hist), dim=-1)      # [B,C]
        out['hist_sim'].append(cos.mean(1).cpu())
        diag = data.diag[it]
        out['ok'].append((ref == diag).cpu()); out['has'].append((diag != IGN).cpu())
    return {k: torch.cat(v).numpy() for k, v in out.items() if len(v)}


def main():
    ds, backbone = sys.argv[1], sys.argv[2]
    seeds = [int(s) for s in sys.argv[3:]] or [42]
    t0 = time.time()
    data = Data(ds, backbone)
    val = data.idx(VAL)
    it = torch.as_tensor(val, device=data.dev)
    rows = []
    for seed in seeds:
        o = Outputs(data, seed)
        clf = Clf(data.cfg).to(data.dev)
        clf.load_state_dict(torch.load(os.path.join(ROOT, 'out', f'{ds}_{backbone}_seed{seed}_final.pt'), map_location=data.dev))
        clf.eval()
        gen = torch.Generator(device=data.dev); gen.manual_seed(seed + 5)
        S = scores_for(data, clf, val, gen)
        m = S['has'].astype(bool)
        # baselines must be computed on the EXECUTED cascade (detector cycles): use the saved d_seg
        # outputs of every seed's final model (run_clf.py writes them) rather than the annotated-cycle outputs
        d_seg = {s: np.load(os.path.join(ROOT, 'out', f'{ds}_{backbone}_seed{s}.npz'))['d_seg'][val] for s in (42, 123, 456, 789, 1234)}
        ok_saved = d_seg[seed].argmax(-1) == data.diag[it].cpu().numpy()
        assert (ok_saved[m] == S['ok'][m]).mean() > 0.98, 'executed chain disagrees with saved detector-cycle outputs'
        p = {s: torch.as_tensor(v).float().softmax(-1).numpy() for s, v in d_seg.items()}
        ref = d_seg[seed].argmax(-1)
        ens = np.mean([p[s][np.arange(len(val)), ref] for s in p], 0)
        pat = data.patient[val]
        sites = np.array([p[seed][(pat == pat[j]) & (np.arange(len(val)) != j), ref[j]].mean()
                          if ((pat == pat[j]).sum() > 1) else p[seed][j, ref[j]] for j in range(len(val))])
        y = S['ok'][m]
        r = dict(seed=seed, n=int(m.sum()), err=int((~y).sum()),
                 conf=auroc(y, S['conf'][m]), ens=auroc(y, ens[m]), sites=auroc(y, sites[m]),
                 consist=auroc(y, S['consist'][m]), consist_g=auroc(y, S['consist_g'][m]), p_ref=auroc(y, S['p_ref'][m]),
                 conf_x_consist=auroc(y, S['conf'][m] * S['consist'][m]), p_ref_x_sites=auroc(y, S['p_ref'][m] * sites[m]))
        rows.append(r)
        print('seed %d | n %d err %d | conf %.3f ens %.3f sites %.3f | consist %.3f grid %.3f p_ref %.3f | conf*consist %.3f p_ref*sites %.3f  [%.0fs]'
              % (seed, r['n'], r['err'], r['conf'], r['ens'], r['sites'], r['consist'], r['consist_g'], r['p_ref'], r['conf_x_consist'], r['p_ref_x_sites'], time.time() - t0), flush=True)
    keys = ['conf', 'ens', 'sites', 'consist', 'consist_g', 'p_ref', 'conf_x_consist', 'p_ref_x_sites']
    print('\n%s/%s VALIDATION diagnosis-error AUROC, mean over %d seeds:' % (ds, backbone, len(rows)))
    print('  ' + ' '.join('%s %.3f' % (k, np.nanmean([r[k] for r in rows])) for k in keys))
    os.makedirs(os.path.join(ROOT, 'dev'), exist_ok=True)
    np.save(os.path.join(ROOT, 'dev', f'consistency_{ds}_{backbone}.npy'), rows, allow_pickle=True)
    print('CONSIST_DONE', ds)


if __name__ == '__main__':
    main()
