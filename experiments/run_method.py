"""Guarded repair with a search-consistent scorer (Part 3 method; docs/METHOD_PLAN.md).

Development mode (default): scorers trained on the FIT split, evaluated on VALIDATION; the
classifier is the seed's final model (trained on fit, never saw validation). Writes
dev/method_{ds}_{backbone}_seed{seed}.npz.
Test mode (PV3_TEST=1): scorers trained on the TRAINING POOL (fit + validation), evaluated on the
official TEST split, same final model. Run ONCE per dataset after PREREGISTRATION.md Part 3 is
frozen. Writes test/method_{ds}_{backbone}_seed{seed}.npz.

Per evaluated recording: the 31 annotation-free candidates of Part 2 are generated, scored by every
scorer cell (ZW = the Part-2 recipe, ZWc, SCb, SC, SCgeom), and ALL executed through the classifier.
Each scorer's argmax is one segmentation arm; detector (candidate 0), a random candidate and the
annotated cycles (oracle) are the references. For every arm the executed diagnosis is then passed
through every guard variant (none, hard, sites, placebo, cons, sitescons).

usage: python run_method.py <dataset> <backbone> <seed> [<seed> ...]
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pv3.data import Data, ROOT, FIT, VAL, TEST, IGN, boundary_iou   # noqa: E402
from pv3.clf import Clf                                              # noqa: E402
from pv3 import repair as R                                          # noqa: E402
from pv3 import chain as CH                                          # noqa: E402
from pv3 import method as M                                          # noqa: E402
from pv3 import verifier as V                                        # noqa: E402
from pv3.metrics import patient_groups, cluster_boot, ci             # noqa: E402

BATCH = 32


def load_clf(data, seed):
    clf = Clf(data.cfg).to(data.dev)
    clf.load_state_dict(torch.load(os.path.join(ROOT, 'out', f'{data.ds}_{data.backbone}_seed{seed}_final.pt'),
                                   map_location=data.dev))
    clf.eval()
    return clf


def save_scorers(scorers, path):
    """Persist the scorer cells (state_dict, mu, sd per arm) so that Part 4 can share them."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({arm: (model.state_dict(), mu.cpu(), sd.cpu()) for arm, (model, mu, sd) in scorers.items()}, path)


def load_scorers(path, data):
    """Inverse of save_scorers."""
    blob = torch.load(path, map_location=data.dev)
    out = {}
    for arm, (sd_, mu, sd) in blob.items():
        model = V.SegNet(True).to(data.dev)
        model.load_state_dict(sd_); model.eval()
        out[arm] = (model, mu.to(data.dev), sd.to(data.dev))
    return out


def constant_label(data, train_idx):
    """The input-blind floor: the most frequent diagnosis among the training recordings."""
    y = data.diag[torch.as_tensor(np.asarray(train_idx), device=data.dev)].cpu().numpy()
    y = y[y != IGN]
    return int(np.bincount(y).argmax()) if len(y) else 0


def run_seed(data, seed, train_idx, eval_idx, out_path, clf=None, hp=None, arms=None, batch=BATCH, scorers=None,
             scorer_path=None, const_label=None, fixed_view=None):
    """One seed: train the scorer cells on train_idx (or take `scorers`), repair and execute eval_idx,
    apply the guards, save the npz. `clf`, `hp`, `arms` and `scorers` are injectable (CPU tests; Part 4
    evaluates several head variants with one shared, saved set of scorers). `scorer_path`: save the
    trained cells there. `const_label`: the input-blind constant prediction, written as const_dpred /
    const_diag. `fixed_view(data, it) -> (s, e, m)`: evaluate a head that is executed on a fixed
    segmentation-free cycle set for every arm (the Part-4 grid reference)."""
    t0 = time.time()
    clf = clf if clf is not None else load_clf(data, seed)
    clf.eval()
    arms = list(arms) if arms is not None else list(M.SCORER_ARMS)
    if scorers is None:
        scorers = M.train_all_scorers(data, train_idx, seed, arms=arms, hp=hp)
        print('seed %d: %d scorers trained [%.0fs]' % (seed, len(scorers), time.time() - t0), flush=True)
        if scorer_path:
            save_scorers(scorers, scorer_path)
    else:
        arms = [a for a in arms if a in scorers]
    with torch.no_grad():
        return _evaluate(data, seed, scorers, arms, eval_idx, out_path, clf, batch, t0, const_label, fixed_view)


def _evaluate(data, seed, scorers, arms, eval_idx, out_path, clf, batch, t0, const_label=None, fixed_view=None):
    dev = data.dev
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed + 5)
    rng = np.random.default_rng(seed)
    seg_arms = ('detector', 'random') + tuple(arms) + ('oracle',)
    res = {k: dict(iou=[], deliv=[], df1=[], dprec=[], ncyc=[], kind=[], dpred=[]) for k in seg_arms}
    cand = dict(iou=[], deliv=[], diag=[], post=[], dpred=[])
    cons = {k: [] for k in arms}
    cons_uniform = []
    has_find, has_diag, diag_true = [], [], []
    cand_kind = None
    eval_idx = np.asarray(eval_idx)
    for i in range(0, len(eval_idx), batch):
        idx = eval_idx[i:i + batch]
        it = torch.as_tensor(idx, device=dev)
        B = len(idx)
        cands = R.candidates(data, it, gen, n_perturb=M.N_PERTURB)
        C = len(cands)
        scores = M.score_all(scorers, data, it, cands)
        ex = CH.execute_all(clf, data, it, cands)
        if fixed_view is not None:                # segmentation-free head: one fixed cycle set is executed for every candidate
            ws, we, wm = fixed_view(data, it)
            q_w, f_w, d_w, s_w, e_w, m_w = R.execute(clf, data, it, ws, we, wm)
            ex = dict(q=q_w[:, None].expand(-1, C, -1).contiguous(), f=f_w[:, None].expand(-1, C, -1, -1).contiguous(),
                      d=d_w[:, None].expand(-1, C, -1).contiguous(), s=s_w[:, None].expand(-1, C, -1).contiguous(),
                      e=e_w[:, None].expand(-1, C, -1).contiguous(), m=m_w[:, None].expand(-1, C, -1).contiguous(),
                      kind=ex['kind'])
        pd = ex['d'].softmax(-1)                                                  # [B, C, nd]
        diag = data.diag[it]
        gs, ge, gm = data.gt_s[it], data.gt_e[it], data.gt_m[it]
        c_iou = torch.stack([boundary_iou(c[0], c[1], c[2], gs, ge, gm) for c in cands], 1)
        c_del, c_f1, c_pr, hf = [], [], [], None
        for c in range(C):
            share, prec, f1, h = R.delivered_prf(data, it, ex['f'][:, c], ex['s'][:, c], ex['e'][:, c], ex['m'][:, c])
            c_del.append(share); c_f1.append(f1); c_pr.append(prec)
            hf = h if hf is None else hf
        c_del, c_f1, c_pr = torch.stack(c_del, 1), torch.stack(c_f1, 1), torch.stack(c_pr, 1)
        c_ok = ex['d'].argmax(-1) == diag[:, None]
        cand['iou'].append(c_iou.cpu()); cand['deliv'].append(c_del.cpu()); cand['diag'].append(c_ok.cpu())
        cand.setdefault('df1', []).append(c_f1.cpu())
        cand['post'].append(pd[:, 0].cpu()); cand['dpred'].append(ex['d'].argmax(-1).cpu())
        cand_kind = ex['kind'].cpu().numpy()
        cons_uniform.append(pd.mean(1).cpu())
        picks = {'detector': torch.zeros(B, dtype=torch.long, device=dev),
                 'random': torch.as_tensor(rng.integers(0, C, B), device=dev)}
        for arm in arms:
            picks[arm] = scores[arm].argmax(1)
            cons[arm].append(M.consensus_evidence(scores[arm], pd).cpu())
        ar = torch.arange(B, device=dev)
        for k, pk in picks.items():
            res[k]['iou'] += c_iou[ar, pk].cpu().tolist()
            res[k]['deliv'] += c_del[ar, pk].cpu().tolist()
            res[k]['df1'] += c_f1[ar, pk].cpu().tolist()
            res[k]['dprec'] += c_pr[ar, pk].cpu().tolist()
            res[k]['ncyc'] += ex['m'][ar, pk].sum(-1).cpu().tolist()
            res[k]['kind'] += ex['kind'][pk].cpu().tolist()
            res[k]['dpred'] += ex['d'][ar, pk].argmax(-1).cpu().tolist()
        if fixed_view is not None:
            q, f, d, s2, e2, m2 = q_w, f_w, d_w, s_w, e_w, m_w
        else:
            q, f, d, s2, e2, m2 = R.execute(clf, data, it, gs, ge, gm)
        share, prec, f1, _ = R.delivered_prf(data, it, f, s2, e2, m2)
        res['oracle']['iou'] += boundary_iou(gs, ge, gm, gs, ge, gm).cpu().tolist()
        res['oracle']['deliv'] += share.cpu().tolist()
        res['oracle']['df1'] += f1.cpu().tolist()
        res['oracle']['dprec'] += prec.cpu().tolist()
        res['oracle']['ncyc'] += gm.sum(-1).cpu().tolist()
        res['oracle']['kind'] += [-1] * B
        res['oracle']['dpred'] += d.argmax(-1).cpu().tolist()
        has_find += hf.cpu().tolist()
        has_diag += (diag != IGN).cpu().tolist()
        diag_true += diag.cpu().tolist()
    has_find, has_diag, diag_true = np.array(has_find), np.array(has_diag), np.array(diag_true)
    # ---- guards (label-free evidence from the executed detector chain of the evaluated split)
    post_det = torch.cat(cand['post']).numpy()
    key = data.patient[eval_idx]
    sites_p, n_sib = M.sibling_evidence(key, post_det)
    plac_p = M.placebo_evidence(key, post_det, seed, n_sib)
    cons_u = torch.cat(cons_uniform).numpy()
    d_det = np.array(res['detector']['dpred'])
    out = dict(idx=eval_idx, patient=key, has_find=has_find, has_diag=has_diag, diag_true=diag_true,
               n_sib=n_sib, n_cand=int(C), arms=np.array(seg_arms), guards=np.array(M.GUARDS),
               cand_iou=torch.cat(cand['iou']).numpy(), cand_deliv=torch.cat(cand['deliv']).numpy(),
               cand_df1=torch.cat(cand['df1']).numpy(),
               cand_diag=torch.cat(cand['diag']).numpy(), cand_dpred=torch.cat(cand['dpred']).numpy(), cand_kind=cand_kind)
    if const_label is not None:
        out['const_dpred'] = np.full(len(eval_idx), int(const_label))
        out['const_diag'] = out['const_dpred'] == diag_true
    for k in seg_arms:
        for m_, v in res[k].items():
            out[f'{k}_{m_}'] = np.array(v)
        dpred = np.array(res[k]['dpred'])
        out[f'{k}_diag'] = dpred == diag_true
        cons_p = torch.cat(cons[k]).numpy() if k in cons else cons_u
        for gname, lab in M.guard_all(d_det, dpred, sites_p, n_sib, plac_p, cons_p).items():
            out[f'{k}_dpred_{gname}'] = lab
            out[f'{k}_diag_{gname}'] = lab == diag_true
    np.savez(out_path, **out)
    print('seed %d saved -> %s  [%.0fs]' % (seed, os.path.basename(out_path), time.time() - t0), flush=True)
    return out


def summarize(data, z, label):
    """Console table in the style of run_repair.summarize, plus the guard columns."""
    eval_idx, hf, hd = z['idx'], z['has_find'], z['has_diag']
    groups = patient_groups(z['patient'])
    arms = list(z['arms'])
    print('\n%s/%s | %s %d recordings, %d patients | %d candidates' % (data.ds, data.backbone, label, len(eval_idx), len(groups), int(z['n_cand'])))
    print('%-9s %8s %10s %6s %6s %7s | diag: %6s %6s %6s %6s | %s' % ('arm', 'sym-IoU', 'delivered', 'prec', 'F1', 'cyc/gt', 'none', 'sites', 'placeb', 'cons', 'chosen kinds (0 det,1 perturb,2 merge,3 split,4 grid)'))
    ngt = np.maximum(z['oracle_ncyc'], 1)
    for k in arms:
        kinds = np.bincount(np.clip(z[f'{k}_kind'], 0, 4).astype(int), minlength=5).tolist() if k != 'oracle' else ''
        print('%-9s %8.3f %10.3f %6.3f %6.3f %7.2f | %12.3f %6.3f %6.3f %6.3f | %s' % (
            k, z[f'{k}_iou'].mean(), z[f'{k}_deliv'][hf].mean(), z[f'{k}_dprec'][hf].mean(), z[f'{k}_df1'][hf].mean(),
            (z[f'{k}_ncyc'] / ngt).mean(),
            z[f'{k}_diag_none'][hd].mean(), z[f'{k}_diag_sites'][hd].mean(), z[f'{k}_diag_placebo'][hd].mean(),
            z[f'{k}_diag_cons'][hd].mean(), kinds))
    if 'const_diag' in z:
        print('%-9s %8s %10s %7s | %12.3f (input-blind constant floor)' % ('const', '-', '-', '-', z['const_diag'][hd].mean()))
    print('oracle bound: delivered at argmax true agreement %.3f, max delivered over candidates %.3f'
          % (z['cand_deliv'][np.arange(len(eval_idx)), z['cand_iou'].argmax(1)][hf].mean(), z['cand_deliv'].max(1)[hf].mean()))
    pairs = [(('SC', 'sites'), ('detector', 'none')), (('SC', 'sites'), ('ZW', 'none')), (('SC', 'none'), ('ZW', 'none')),
             (('SC', 'none'), ('SCgeom', 'none')), (('SC', 'sites'), ('SC', 'placebo')), (('ZW', 'sites'), ('ZW', 'none'))]
    for (a, ga), (b, gb) in pairs:
        if a not in arms or b not in arms:
            continue
        for met, mask in (('deliv', hf), ('df1', hf), ('diag', hd), ('iou', np.ones(len(eval_idx), bool))):
            xa = z[f'{a}_diag_{ga}'] if met == 'diag' else z[f'{a}_{met}']
            xb = z[f'{b}_diag_{gb}'] if met == 'diag' else z[f'{b}_{met}']
            xa, xb = xa.astype(float), xb.astype(float)

            def fn(ix, xa=xa, xb=xb, mask=mask):
                return (xa[ix][mask[ix]] - xb[ix][mask[ix]]).mean()
            d = fn(np.arange(len(eval_idx)))
            lo, hi = ci(cluster_boot(groups, fn, n_boot=1000, seed=1))
            print('  %-10s - %-12s %-6s %+.3f [%+.3f, %+.3f]%s' % ('%s+%s' % (a, ga) if ga != 'none' else a,
                  '%s+%s' % (b, gb) if gb != 'none' else b, met, d, lo, hi, ' *' if (lo > 0 or hi < 0) else ''))


HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FROZEN_MARK = '# Part 3 (FROZEN'


def freeze_gate():
    """Test mode is refused until the dev run has written the M5 thresholds AND PREREGISTRATION.md
    Part 3 reads FROZEN. Mechanical enforcement of the pre-registration order."""
    thr = os.path.join(ROOT, 'paper_out', 'method_thresholds.json')
    cands = [os.environ.get('PV3_PREREG', ''), os.path.join(HERE, 'docs', 'PREREGISTRATION.md'),
             os.path.join(HERE, 'PREREGISTRATION.md'), os.path.join(ROOT, 'docs', 'PREREGISTRATION.md'),
             os.path.join(ROOT, 'PREREGISTRATION.md')]
    prereg = next((p for p in cands if p and os.path.exists(p)), None)
    if prereg is None:
        raise SystemExit('PV3_TEST=1 refused: PREREGISTRATION.md not found (set PV3_PREREG to its path).')
    text = open(prereg, encoding='utf-8').read()
    if not os.path.exists(thr) or FROZEN_MARK not in text:
        raise SystemExit('PV3_TEST=1 refused: run method_dev.bat (writes %s), copy the M5 thresholds into Part 3 of %s, '
                         'replace "Part 3 (DRAFT" by "%s <timestamp>)", commit, then re-run.' % (thr, prereg, FROZEN_MARK))
    thr4 = os.path.join(ROOT, 'paper_out', 'edt_thresholds.json')
    if not os.path.exists(thr4) or '# Part 4 (FROZEN' not in text:
        raise SystemExit('PV3_TEST=1 refused: Parts 3 and 4 read the test splits in one launch (test_p3p4.bat); run edt_train.bat '
                         'and edt_dev.bat (writes %s), freeze Part 4 of %s, commit, then re-run.' % (thr4, prereg))
    print('freeze gate passed: %s frozen (Parts 3 and 4), thresholds at %s and %s' % (prereg, thr, thr4), flush=True)


def main():
    ds, backbone = sys.argv[1], sys.argv[2]
    seeds = [int(s) for s in sys.argv[3:]] or [42]
    test_mode = os.environ.get('PV3_TEST') == '1'
    if test_mode:
        freeze_gate()
    data = Data(ds, backbone)
    if test_mode:
        train_idx = np.concatenate([data.idx(FIT), data.idx(VAL)]); eval_idx = data.idx(TEST)
        out_dir, label = os.path.join(ROOT, 'test'), 'TEST'
    else:
        train_idx, eval_idx = data.idx(FIT), data.idx(VAL)
        out_dir, label = os.path.join(ROOT, 'dev'), 'VALIDATION'
    os.makedirs(out_dir, exist_ok=True)
    print('%s mode: scorers trained on %d recordings, evaluated on %d' % (label, len(train_idx), len(eval_idx)), flush=True)
    for seed in seeds:
        z = run_seed(data, seed, train_idx, eval_idx, os.path.join(out_dir, f'method_{ds}_{backbone}_seed{seed}.npz'),
                     scorer_path=os.path.join(ROOT, 'out', f'scorers_{ds}_{backbone}_{label.lower()}_seed{seed}.pt'),
                     const_label=constant_label(data, train_idx))
        summarize(data, z, label)
    print('METHOD_DONE', ds, backbone, label, flush=True)


if __name__ == '__main__':
    main()
