"""PRE-REGISTERED TEST EVALUATION. Run ONCE per dataset after PREREGISTRATION.md is frozen.

Every verifier arm is trained on the full training pool (fit + validation) and scored on the
official test split. Nothing here is tuned; the recipes are frozen in pv3/verifier.py.

usage: python run_test.py <dataset> <backbone> <seed> [<seed> ...]
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pv3.data import Data, ROOT, FIT, VAL, TEST, IGN
from pv3.outputs import Outputs
from pv3 import verifier as V
from run_ladder import blind_feats, lr_fit_score


def main():
    ds, backbone = sys.argv[1], sys.argv[2]
    seeds = [int(s) for s in sys.argv[3:]] or [42]
    data = Data(ds, backbone)
    dry = os.environ.get('PV3_DRYRUN') == '1'          # rehearsal: train on fit, score VALIDATION; test untouched
    if dry:
        pool, test = data.idx(FIT), data.idx(VAL)
    else:
        pool = np.concatenate([data.idx(FIT), data.idx(VAL)]); test = data.idx(TEST)
    prefix = 'dry_' if dry else 'test_'
    print('%s %s/%s | pool %d | scored split %d recordings' % ('DRY RUN (validation)' if dry else 'TEST', ds, backbone, len(pool), len(test)), flush=True)
    pt, tt = torch.as_tensor(pool, device=data.dev), torch.as_tensor(test, device=data.dev)
    G = data.cfg['max_gt']
    os.makedirs(os.path.join(ROOT, 'test'), exist_ok=True)
    for seed in seeds:
        t0 = time.time()
        o = Outputs(data, seed)
        S, C = {}, {}
        for nm, sc in list(o.base.items()) + list(o.free.items()):
            S[nm] = sc[tt].cpu().numpy()
        for nm, sc in o.base_cyc.items():
            C[nm] = sc[tt].cpu().numpy()
        y_p, d_p = o.y[pt].cpu().numpy(), o.defd[pt].cpu().numpy()
        cv_p, cok_p = data.find_valid[pt].cpu().numpy(), o.cyc_ok[pt].cpu().numpy()
        b1p, b3p, bcp, b4p = [x.cpu().numpy() for x in blind_feats(data, o, pt)]
        b1t, b3t, bct, b4t = [x.cpu().numpy() for x in blind_feats(data, o, tt)]
        cv_t = data.find_valid[tt].cpu().numpy()
        S['blind'] = np.full((len(test), 4), np.nan); C['blind'] = np.full((len(test), G), np.nan)
        S['blind'][:, 0] = lr_fit_score(b1p, y_p[:, 0], b1t)
        S['blind'][:, 2] = lr_fit_score(b3p[d_p[:, 2]], y_p[d_p[:, 2], 2], b3t)
        S['blind'][:, 3] = lr_fit_score(b4p[d_p[:, 3]], y_p[d_p[:, 3], 3], b4t)
        C['blind'][cv_t] = lr_fit_score(bcp[cv_p], cok_p[cv_p], bct[cv_t])
        fs = seed * 100 + 9
        for arm in ('Z', 'ZW', 'placebo', 'geom'):
            S[arm] = np.full((len(test), 4), np.nan)
            S[arm][:, 1] = V.fit_score_seg(data, o, arm, pool, test, fs)
            if arm == 'geom':
                continue
            S[arm][:, 0] = V.fit_score_rec(data, o, 1, arm, pool, test, fs)
            c, r = V.fit_score_cyc(data, o, arm, pool, test, fs)
            C[arm] = c; S[arm][:, 2] = r
            S[arm][:, 3] = V.fit_score_rec(data, o, 4, arm, pool, test, fs)
        S['blind'][:, 1] = S['Z'][:, 1]
        z = np.load(os.path.join(ROOT, 'out', f'{ds}_{backbone}_seed{seed}.npz'))
        np.savez(os.path.join(ROOT, 'test', f'{prefix}{ds}_{backbone}_seed{seed}.npz'), test=test, patient=data.patient[test],
                 y=o.y[tt].cpu().numpy(), dfd=o.defd[tt].cpu().numpy(), cv=cv_t, cok=o.cyc_ok[tt].cpu().numpy(),
                 diag=data.diag[tt].cpu().numpy(), qual=data.qual[tt].cpu().numpy(), y2=data.y2[tt].cpu().numpy(),
                 y2_def=data.y2_def[tt].cpu().numpy(), find=data.find[tt].cpu().numpy(), find_valid=cv_t,
                 d=z['d'][test], d_seg=z['d_seg'][test], q=z['q'][test], q_seg=z['q_seg'][test],
                 f=z['f'][test], f_seg=z['f_seg'][test],
                 gt_s=data.gt_s[tt].cpu().numpy(), gt_e=data.gt_e[tt].cpu().numpy(), gt_m=data.gt_m[tt].cpu().numpy(),
                 seg_s=data.seg_s[tt].cpu().numpy(), seg_e=data.seg_e[tt].cpu().numpy(), seg_m=data.seg_m[tt].cpu().numpy(),
                 **{'S_' + k: v for k, v in S.items()}, **{'C_' + k: v for k, v in C.items()})
        print('%s seed %d saved  [%.0fs]' % (prefix[:-1].upper(), seed, time.time() - t0), flush=True)
    print('%s_DONE' % prefix[:-1].upper(), ds, backbone, flush=True)


if __name__ == '__main__':
    main()
