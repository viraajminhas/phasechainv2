"""Verifier-guided re-segmentation ("verify, then repair").

Development mode (default): scorers trained on the FIT split, evaluated on VALIDATION; the
classifier is the seed's final model (trained on fit, never saw validation).
Test mode (PV3_TEST=1): scorers trained on the TRAINING POOL (fit + validation), evaluated on the
official TEST split, same final model. Run once per dataset after PREREGISTRATION.md Part 2 is
frozen.

For every evaluated recording we generate candidates, pick the best by each scorer, execute the
classifier on the chosen cycles and compare executed outcomes with the detector's cycles (status
quo), a random candidate (floor) and the annotated cycles (oracle).

usage: python run_repair.py <dataset> <backbone> <seed> [<seed> ...]
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pv3.data import Data, ROOT, FIT, VAL, TEST, IGN, boundary_iou   # noqa: E402
from pv3.outputs import Outputs                                      # noqa: E402
from pv3.clf import Clf                                              # noqa: E402
from pv3 import verifier as V                                        # noqa: E402
from pv3 import repair as R                                          # noqa: E402
from pv3.metrics import patient_groups, cluster_boot, ci             # noqa: E402

N_PERTURB = 12
ARMS = ('detector', 'random', 'geom', 'ZW', 'oracle')


def train_seg_scorer(data, o, arm, tr, seed):
    """Train a step-2 verifier on `tr` and return (model, mu, sd) for scoring arbitrary cycles."""
    dev = data.dev
    tr = np.asarray(tr)
    tr = tr[o.defd[torch.as_tensor(tr, device=dev), 1].cpu().numpy()]
    tr_t = torch.as_tensor(tr, device=dev)
    model = V.SegNet(True).to(dev)
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    st_all = V.seg_stats(data.seg_s[tr_t], data.seg_e[tr_t], data.seg_m[tr_t])
    mu, sd = st_all.mean(0, keepdim=True), st_all.std(0, keepdim=True) + 1e-6
    T = data.T

    def step_fn(b):
        bt = tr_t[torch.as_tensor(b, device=dev)]
        s, e, m, y = [data.seg_s[bt]], [data.seg_e[bt]], [data.seg_m[bt]], [data.y2[bt]]
        for _ in range(V.HP_SEG['syn_per_real']):
            ps, pe, pm, py = V.perturb(data, bt, gen)
            s.append(ps); e.append(pe); m.append(pm); y.append(py)
        s, e, m, y = torch.cat(s), torch.cat(e), torch.cat(m), torch.cat(y)
        rep = 1 + V.HP_SEG['syn_per_real']
        frames = data.F[bt].repeat(rep, 1, 1)
        if arm == 'geom':
            frames = torch.zeros_like(frames)
        return V._bce(model((V.seg_stats(s, e, m) - mu) / sd, frames, V.boundary_channels(s, e, m, T)), y)
    V._loop(model, len(tr), step_fn, seed, V.HP_SEG)
    return model, mu, sd


def run_seed(data, seed, train_idx, eval_idx, out_path):
    dev = data.dev
    t0 = time.time()
    o = Outputs(data, seed)
    clf = Clf(data.cfg).to(dev)
    clf.load_state_dict(torch.load(os.path.join(ROOT, 'out', f'{data.ds}_{data.backbone}_seed{seed}_final.pt'),
                                   map_location=dev))
    clf.eval()
    scorers = {arm: train_seg_scorer(data, o, arm, train_idx, seed * 100 + 77) for arm in ('ZW', 'geom')}
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed + 5)
    rng = np.random.default_rng(seed)
    res = {k: dict(iou=[], deliv=[], df1=[], dprec=[], diag=[], kind=[]) for k in ARMS}
    has_find, has_diag = [], []
    B = 32
    P = data.cfg['max_seg']
    for i in range(0, len(eval_idx), B):
        idx = eval_idx[i:i + B]
        it = torch.as_tensor(idx, device=dev)
        cands = R.candidates(data, it, gen, n_perturb=N_PERTURB)
        picks = {'detector': cands[0][:3]}
        for arm, (model, mu, sd) in scorers.items():
            sc = R.score_candidates(model, mu, sd, data, it, cands, zero_audio=(arm == 'geom'))
            s, e, m, k = R.choose(cands, sc)
            picks[arm] = (s, e, m)
            res[arm]['kind'] += k.tolist()
        rc = torch.as_tensor(rng.integers(0, len(cands), len(idx)), device=dev)
        S = torch.stack([c[0] for c in cands], 1); E = torch.stack([c[1] for c in cands], 1)
        M = torch.stack([c[2] for c in cands], 1)
        ar = torch.arange(len(idx), device=dev)
        picks['random'] = (S[ar, rc], E[ar, rc], M[ar, rc])
        picks['oracle'] = (data.gt_s[it], data.gt_e[it], data.gt_m[it])
        diag = data.diag[it]
        for k, (s, e, m) in picks.items():
            q, f, d, s2, e2, m2 = R.execute(clf, data, it, s, e, m)
            share, prec, f1, hf = R.delivered_prf(data, it, f, s2, e2, m2)
            iou = boundary_iou(s, e, m, data.gt_s[it], data.gt_e[it], data.gt_m[it])
            res[k]['iou'] += iou.cpu().tolist()
            res[k]['deliv'] += share.cpu().tolist()
            res[k]['df1'] += f1.cpu().tolist()
            res[k]['dprec'] += prec.cpu().tolist()
            res[k]['diag'] += (d.argmax(-1) == diag).cpu().tolist()
            if k == 'detector':
                has_find += hf.cpu().tolist()
                has_diag += (diag != IGN).cpu().tolist()
    has_find, has_diag = np.array(has_find), np.array(has_diag)
    np.savez(out_path, idx=eval_idx, patient=data.patient[eval_idx], has_find=has_find, has_diag=has_diag,
             n_cand=1 + N_PERTURB + 2 + 16,
             **{f'{k}_{m}': np.array(v) for k, dct in res.items() for m, v in dct.items() if len(v)})
    print('seed %d saved -> %s  [%.0fs]' % (seed, os.path.basename(out_path), time.time() - t0), flush=True)
    return res, has_find, has_diag


def summarize(data, eval_idx, res, has_find, has_diag, label):
    groups = patient_groups(data.patient[eval_idx])
    print('\n%s/%s | %s %d recordings, %d patients' % (data.ds, data.backbone, label, len(eval_idx), len(groups)))
    print('%-9s %8s %10s %9s | chosen kinds (0 det,1 perturb,2 merge,3 split,4 grid)' % ('arm', 'sym-IoU', 'delivered', 'diag acc'))
    for k in ARMS:
        iou = np.array(res[k]['iou']); dl = np.array(res[k]['deliv']); dg = np.array(res[k]['diag'], float)
        kinds = np.bincount(np.array(res[k]['kind'], int), minlength=5).tolist() if res[k]['kind'] else ''
        print('%-9s %8.3f %10.3f %9.3f | %s' % (k, iou.mean(), dl[has_find].mean(), dg[has_diag].mean(), kinds))
    for a, b in (('ZW', 'detector'), ('ZW', 'geom'), ('ZW', 'random'), ('geom', 'detector')):
        for met, mask in (('deliv', has_find), ('diag', has_diag), ('iou', np.ones(len(eval_idx), bool))):
            xa, xb = np.array(res[a][met], float), np.array(res[b][met], float)

            def fn(ix, xa=xa, xb=xb, mask=mask):
                return (xa[ix][mask[ix]] - xb[ix][mask[ix]]).mean()
            d = fn(np.arange(len(eval_idx)))
            lo, hi = ci(cluster_boot(groups, fn, n_boot=1000, seed=1))
            print('  %-5s - %-8s %-6s %+.3f [%+.3f, %+.3f]%s' % (a, b, met, d, lo, hi, ' *' if (lo > 0 or hi < 0) else ''))


def main():
    ds, backbone = sys.argv[1], sys.argv[2]
    seeds = [int(s) for s in sys.argv[3:]] or [42]
    test_mode = os.environ.get('PV3_TEST') == '1'
    data = Data(ds, backbone)
    if test_mode:
        train_idx = np.concatenate([data.idx(FIT), data.idx(VAL)]); eval_idx = data.idx(TEST)
        out_dir, label = os.path.join(ROOT, os.environ.get('PV3_OUT_SUB', 'test')), 'TEST'
    else:
        train_idx, eval_idx = data.idx(FIT), data.idx(VAL)
        out_dir, label = os.path.join(ROOT, 'dev'), 'VALIDATION'
    os.makedirs(out_dir, exist_ok=True)
    print('%s mode: scorers trained on %d recordings, evaluated on %d' % (label, len(train_idx), len(eval_idx)), flush=True)
    for seed in seeds:
        res, hf, hd = run_seed(data, seed, train_idx, eval_idx, os.path.join(out_dir, f'repair_{ds}_{backbone}_seed{seed}.npz'))
        summarize(data, eval_idx, res, hf, hd, label)
    print('REPAIR_DONE', ds, backbone, label, flush=True)


if __name__ == '__main__':
    main()
