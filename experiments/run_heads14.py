"""Part 14: matched training of neural consumers on two more datasets. Does a consumer trained on what its segmenter
produces beat the status-quo consumer trained on annotated events, on the deployed pipeline? HF_Lung (adults, train
folder, Part-10 pools) and ICBHI 2017 (adults, Part-13 record label and pools). Frozen with Part 14 of
docs/PREREGISTRATION.md (hash in part14_gate.py).

Per (dataset, seed, outer group g), exactly Part 11's recipe (run_misled.run_one) except that the dataset varies:
  segmenters S_f : Part 10's segmenters at f = 1/16 and 1 only (crossfit_two: run_alloc.crossfit_models' code, joint=False,
                   Part-10 folds, nested patient subsets and seed salts), each also cross-fitted on FIT_g;
  sq heads       : status-quo heads (pv3.clf.train) on FIT_g's annotated cycles (the annotation-trained consumer);
  lrn heads      : the same heads trained with Part 4's mixture (each batch annotated cycles with probability 0.5,
                   otherwise the cross-fitted S_1/16 cycles), the matched consumer of the weakest segmenter;
  lrn1 heads     : as lrn with the cross-fitted S_1 cycles, the matched consumer of the strongest segmenter.
Head epochs E*: the cached status-quo E* of the dataset (out/estar_<ds>_audioset.json; ICBHI's is the Part 1-6
diagnosis heads'); the lrn heads use the cached detector-trained E* (estar_<ds>_audioset_det.json) where it exists (ICBHI),
otherwise the status-quo E* (HF_Lung has none). Part 11's detector and geometry readings are not repeated.
Outcomes on OUT_g: sq on S_f cycles (every f) and on annotated cycles; lrn on S_1/16, S_1 and annotated cycles; lrn1 on
S_1 and annotated cycles.

  python run_heads14.py <dataset> <seed> [...]                REHEARSAL: FIT -> VALIDATION
  PV3_TEST=1 python run_heads14.py cf <dataset> <seed> [...]  CROSS-FIT: {ROOT}/heads14/cf/heads14_<ds>_s<seed>_g<g>.npz
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import hf_common as H                                       # noqa: E402
import run_alloc as RA                                      # noqa: E402
import run_mca as RM                                        # noqa: E402
import run_misled as M11                                    # noqa: E402
from pv3.data import ROOT, FIT, VAL, IGN                     # noqa: E402
from pv3 import lseg as L                                   # noqa: E402
from pv3 import clf as CL                                   # noqa: E402

FRACS = RA.FRACS
TWO = (FRACS[0], FRACS[-1])                  # the weakest and the strongest segmenter only
DATASETS = ('hflung', 'icbhi_rec')
ESTAR_NAME = {'hflung': 'hflung', 'icbhi_rec': 'icbhi'}
OUT = os.path.join(ROOT, 'heads14')


def estar(ds, det):
    base = os.path.join(ROOT, 'out', 'estar_%s_audioset%s.json')
    p = base % (ESTAR_NAME[ds], '_det' if det else '')
    if det and not os.path.exists(p):
        p = base % (ESTAR_NAME[ds], '')
    return int(json.load(open(p))['e_star']), os.path.basename(p)


def load(ds):
    return H.load('hflung') if ds == 'hflung' else RM.load_icbhi_rec()


def splits(data, ds, g):
    return RA.outer_splits(data, 'hflung', g) if ds == 'hflung' else RM.icbhi_splits(data, g)


def crossfit_two(data, fit, folds, sub, seed, joint, salt):
    """run_alloc.crossfit_models restricted to the fractions in TWO (same folds, subsets and seeds per fraction, so the
    two segmenters are exactly Part 10's at those levels)."""
    out = {}
    pos = {f: set(v.tolist()) for f, v in sub.items()}
    for f in TWO:
        cf = []
        for k in range(RA.N_FOLDS):
            tr = np.array([j for j in range(len(fit)) if folds[j] != k and j in pos[f]])
            ho = np.flatnonzero(folds == k)
            tag = L.train_tagger(data, fit[tr], seed * 100 + salt + k, joint=joint)
            cf.append((ho, L.predict_probs(tag, data, fit[ho]).cpu()))
            del tag
        T, C = cf[0][1].shape[1], cf[0][1].shape[2]
        arr = torch.zeros(len(fit), T, C)
        for ho, p in cf:
            arr[torch.as_tensor(ho)] = p
        out[f] = (arr, L.train_tagger(data, fit[sub[f]], seed * 100 + salt + 9, joint=joint))
    return out


def run_one(data, ds, fit, out_idx, seed, g):
    """run_misled.run_one with the dataset's E* and without the detector and geometry readings."""
    clusters = data.patient[fit]
    folds = RA.patient_folds(clusters, RA.N_FOLDS, seed + 1000 * g)
    subA = RA.nested_subsets(clusters, RA.SUB_SEED_S + seed + 100 * g)
    S = crossfit_two(data, fit, folds, subA, seed, joint=False, salt=10000 * g + 10)   # Part 10's S_1/16 and S_1
    ft = torch.as_tensor(fit, device=data.dev)

    def full_view(f):
        s_cf, e_cf, m_cf = L.decode(S[f][0].to(data.dev), data)
        P = s_cf.shape[1]
        Sf = torch.full((data.N, P), -1.0, device=data.dev); Ef = Sf.clone(); Mf = torch.zeros((data.N, P), dtype=torch.bool, device=data.dev)
        Sf[ft], Ef[ft], Mf[ft] = s_cf, e_cf, m_cf
        return Sf, Ef, Mf
    e_sq, n_sq = estar(ds, False)
    e_lrn, n_lrn = estar(ds, True)
    sq, _ = CL.train(data, fit, seed * 10 + 7 + 1000 * g, e_sq)
    sq.eval()
    lrn = M11.train_lrn(data, fit, seed * 10 + 8 + 1000 * g, e_lrn, full_view(FRACS[0]))
    lrn1 = M11.train_lrn(data, fit, seed * 10 + 9 + 1000 * g, e_lrn, full_view(FRACS[-1]))
    it = torch.as_tensor(out_idx, device=data.dev)
    y = data.diag[it].cpu().numpy()
    z = dict(idx=out_idx, patient=np.asarray(data.patient[out_idx]), split=np.asarray(data.split[out_idx]), y=y,
             fracs=np.array(TWO), n_train_S=np.array([len(subA[f]) for f in TWO]), estar=np.array([e_sq, e_lrn]),
             estar_files=np.array([n_sq, n_lrn]))
    yf = data.diag.cpu().numpy()[fit]
    z['const'] = int(np.bincount(yf[yf != IGN]).argmax())
    z['sq_seg'] = np.zeros((len(TWO), len(out_idx)), np.int64)
    gs, ge, gm = data.gt_s[it], data.gt_e[it], data.gt_m[it]
    hits = []
    for i, f in enumerate(TWO):
        s, e, m = L.decode(L.predict_probs(S[f][1], data, out_idx), data)
        z['sq_seg'][i] = M11.diag_on(data, sq, out_idx, s, e, m)
        h, npred, nann, _ = RA.match_units(s, e, m, gs, ge, gm)
        hits.append(2 * h.sum() / max(1, npred.sum() + nann.sum()))
        if f in (FRACS[0], FRACS[-1]):
            z['lrn_seg_%s' % ('lo' if f == FRACS[0] else 'hi')] = M11.diag_on(data, lrn, out_idx, s, e, m)
        if f == FRACS[-1]:
            z['lrn1_seg_hi'] = M11.diag_on(data, lrn1, out_idx, s, e, m)
    z['seg_f1'] = np.array(hits)
    z['sq_orc'] = M11.diag_on(data, sq, out_idx, gs, ge, gm)
    z['lrn_orc'] = M11.diag_on(data, lrn, out_idx, gs, ge, gm)
    z['lrn1_orc'] = M11.diag_on(data, lrn1, out_idx, gs, ge, gm)
    return z


def summary(z, ds, seed, tag):
    y = z['y']; ok = y != IGN
    a = lambda v: (v[ok] == y[ok]).mean()
    return ('%s seed %d %s: majority %.3f; seg F1 %s; sq on S_f %s; sq on annotated %.3f; lrn on S_1/16 %.3f, on S_1 %.3f, '
            'on annotated %.3f; lrn1 on S_1 %.3f, on annotated %.3f; E* %s'
            % (ds, seed, tag, (y[ok] == z['const']).mean(), ' '.join('%.2f' % x for x in z['seg_f1']),
               ' '.join('%.3f' % a(p) for p in z['sq_seg']), a(z['sq_orc']), a(z['lrn_seg_lo']), a(z['lrn_seg_hi']),
               a(z['lrn_orc']), a(z['lrn1_seg_hi']), a(z['lrn1_orc']), z['estar'].tolist()))


def main():
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    args = sys.argv[1:]
    mode = 'cf' if args[0] == 'cf' else 'rehearsal'
    ds = args[1] if mode == 'cf' else args[0]
    seeds = [int(x) for x in (args[2:] if mode == 'cf' else args[1:])]
    assert ds in DATASETS
    if mode == 'rehearsal' and os.environ.get('PV3_TEST') == '1':
        raise SystemExit('rehearsal mode never reads outcome rows; unset PV3_TEST')
    if mode == 'cf':
        if os.environ.get('PV3_TEST') != '1':
            raise SystemExit('cf mode requires PV3_TEST=1 (and the Part-14 freeze)')
        import part14_gate as GATE
        CONST = GATE.freeze_gate()
        assert seeds == CONST['run_seeds'][ds], 'seeds differ from the frozen list %s' % CONST['run_seeds'][ds]
    data = load(ds)
    if mode == 'rehearsal':
        out_dir = os.path.join(OUT, 'rehearsal'); os.makedirs(out_dir, exist_ok=True)
        for seed in seeds:
            t0 = time.time()
            z = run_one(data, ds, data.idx(FIT), data.idx(VAL), seed, 0)
            np.savez_compressed(os.path.join(out_dir, 'heads14_%s_seed%d.npz' % (ds, seed)), **z)
            print(summary(z, ds, seed, '[%.0fs] VALIDATION' % (time.time() - t0)), flush=True)
        print('HEADS14_DONE REHEARSAL', ds, flush=True)
        return
    crashfix = os.environ.get('PV3_CRASHFIX') == '1'
    sp = {g: splits(data, ds, g) for g in range(RA.G_OUT)}
    out_dir = os.path.join(OUT, 'cf'); os.makedirs(out_dir, exist_ok=True)
    if os.path.exists(os.path.join(out_dir, 'SCORED.marker')):
        raise SystemExit('refused: outcomes were already scored')
    h = GATE.part14_hash()
    RA.start_marker(out_dir, 'heads14_' + ds, seeds, crashfix)
    open(os.path.join(out_dir, 'STARTED_heads14_' + ds), 'a').write('part14_hash %s\n' % h)

    def done_ok(path):
        try:
            zz = np.load(path); return str(zz['part14_hash']) == h and 'lrn1_orc' in zz.files
        except Exception:   # noqa: BLE001
            return False
    for seed in seeds:
        for g in range(RA.G_OUT):
            fo = os.path.join(out_dir, 'heads14_%s_s%d_g%d.npz' % (ds, seed, g))
            if os.path.exists(fo):
                if crashfix and done_ok(fo):
                    continue
                if not crashfix:
                    raise SystemExit('refused: %s exists (outcomes are read once)' % fo)
            t0 = time.time()
            fit_g, _, out_g = sp[g]
            z = run_one(data, ds, fit_g, out_g, seed, g)
            RA.save_atomic(fo, **z, part14_hash=h)
            print('%s seed %d group %d done [%.0fs] (outcomes saved, not printed)' % (ds, seed, g, time.time() - t0), flush=True)
    print('HEADS14_DONE CF', ds, flush=True)


if __name__ == '__main__':
    main()
