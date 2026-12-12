"""Part 11: does the credit ceiling analysis gives segmentation depend on how the consumer was trained, and does a
segmenter learning curve attain it? SPRSound. Frozen with Part 11 of docs/PREREGISTRATION.md (hash in part11_gate.py).

Per (seed, outer group g) on the Part-10 splits (run_alloc.outer_splits 'sprsound'; FIT_g trains, OUT_g scores):
  segmenters S_f : the Part-10 segmenters (run_alloc.crossfit_models, joint=False, same folds, nested patient subsets and
                   seed salts), f in FRACS (a learning curve over segmentation-annotated patients); every S_f is also
                   cross-fitted on FIT_g (5 patient folds).
  sq heads       : status-quo heads (pv3.clf.train) on FIT_g's annotated cycles, E* = the cached SPRSound E*.
  lrn heads      : the same heads trained with the Part-4 mixture (each batch FIT_g's annotated cycles with probability
                   0.5, otherwise the cross-fitted S_1/16 cycles, finding targets matched to FIT_g's annotation),
                   E* = the cached E* of Part 4's detector-trained variant.
  lrn1 heads     : as lrn with the cross-fitted S_1 cycles (reading: the retrained consumer's own learning-curve gain).
All three consumers use the annotation of every FIT_g recording; only the segmenter's training fraction varies.
Outcomes on OUT_g (record-label predictions): sq on S_f cycles (every f), on annotated cycles (the ceiling) and on the
detector's cycles; lrn on S_1/16, S_1 and annotated cycles; lrn1 on S_1 and annotated cycles; readings: a geometry-only
classifier (multinomial LR on unit count, duration statistics, coverage, first start, last end, mean gap; no audio)
fitted on FIT_g's annotated units and read on OUT_g's annotated units, and one of the same form fitted and read on the
detector's units.

  python run_misled.py <seed> [...]                REHEARSAL: FIT -> VALIDATION, {ROOT}/misled/rehearsal/misled_seed{s}.npz
  PV3_TEST=1 python run_misled.py cf <seed> [...]  CROSS-FIT: {ROOT}/misled/cf/misled_cf_s{seed}_g{g}.npz
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pv3.data import ROOT, FIT, VAL, IGN                     # noqa: E402
from pv3 import lseg as L                                   # noqa: E402
from pv3 import clf as CL                                   # noqa: E402
from pv3 import edt as E                                    # noqa: E402
from pv3 import repair as Rp                                # noqa: E402
import run_alloc as RA                                      # noqa: E402

FRACS = RA.FRACS
P_GOLD = 0.5


def estar(variant=None):
    name = 'estar_sprsound_audioset%s.json' % ('' if variant is None else '_' + variant)
    return int(json.load(open(os.path.join(ROOT, 'out', name)))['e_star'])


def train_lrn(data, train_idx, seed, n_epochs, cyc):
    """edt.train_variant with a precomputed view: cyc = (s, e, m) tensors indexed by recording position in data."""
    rec = E.REC
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    model = CL.Clf(data.cfg).to(data.dev)
    opt = torch.optim.AdamW(model.parameters(), lr=rec['lr'], weight_decay=rec['wd'])
    spe = math.ceil(len(train_idx) / rec['batch'])
    total, warm = spe * rec['epochs'], spe * rec['warmup']
    sched = torch.optim.lr_scheduler.SequentialLR(opt, [
        torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.01, end_factor=1.0, total_iters=warm),
        torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(total - warm, 1))], milestones=[warm])
    S, Ee, M = cyc
    G = data.cfg['max_gt']
    for _ in range(n_epochs):
        model.train()
        perm = rng.permutation(train_idx)
        for i in range(0, len(perm), rec['batch']):
            idx_t = torch.as_tensor(perm[i:i + rec['batch']], device=data.dev)
            if rng.random() < P_GOLD:
                C, phase, mask, tgt = E.gold_batch(data, idx_t)
            else:
                s, e, m = S[idx_t], Ee[idx_t], M[idx_t]
                C, phase, mask = Rp.pool_cycles(data, idx_t, s, e, m)
                s2, e2, m2 = Rp._sort_cycles(s, e, m)
                s2, e2, m2 = Rp._pad_to(s2, G, -1.0), Rp._pad_to(e2, G, -1.0), Rp._pad_to(m2, G, False)
                tgt = E.assign_find_labels(data, idx_t, s2, e2, m2)
            loss = E.loss_with_targets(data, idx_t, model(C, phase, mask), tgt)
            opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
    model.eval()
    return model


@torch.no_grad()
def diag_on(data, clf, idx, s, e, m):
    out = []
    it = torch.as_tensor(idx, device=data.dev)
    for i in range(0, len(idx), 64):
        sl = slice(i, i + 64)
        _, _, d, *_ = Rp.execute(clf, data, it[sl], s[sl], e[sl], m[sl])
        out += d.argmax(-1).cpu().tolist()
    return np.array(out)


def geometry(s, e, m, window):
    """per recording: unit count, mean/std/min/max duration, coverage, first start, last end, mean gap (no audio)."""
    s, e, m = s.cpu().numpy(), e.cpu().numpy(), m.cpu().numpy().astype(bool)
    out = []
    for si, ei, mi in zip(s, e, m):
        a, b = si[mi], ei[mi]
        o = np.argsort(a); a, b = a[o], b[o]
        d = b - a
        if len(d) == 0:
            out.append([0, 0, 0, 0, 0, 0, window, 0, 0]); continue
        gaps = a[1:] - b[:-1] if len(a) > 1 else np.zeros(1)
        out.append([len(d), d.mean(), d.std(), d.min(), d.max(), d.sum() / window, a[0], b[-1], gaps.mean()])
    return np.array(out, float)


def geo_predict(data, fit, out_idx, view):
    """geometry-only LR trained on fit's units of `view` (gt or seg), predictions on out_idx's units of the same view."""
    s, e, m = (data.gt_s, data.gt_e, data.gt_m) if view == 'gt' else (data.seg_s, data.seg_e, data.seg_m)
    y = data.diag.cpu().numpy()
    ft, ot = torch.as_tensor(fit, device=data.dev), torch.as_tensor(out_idx, device=data.dev)
    Xf, Xo = geometry(s[ft], e[ft], m[ft], data.cfg['window']), geometry(s[ot], e[ot], m[ot], data.cfg['window'])
    ok = y[fit] != IGN
    sc = StandardScaler().fit(Xf[ok])
    lr = LogisticRegression(C=1.0, max_iter=5000).fit(sc.transform(Xf[ok]), y[fit][ok])
    return lr.predict(sc.transform(Xo)).astype(np.int64)


def run_one(data, fit, out_idx, seed, g):
    clusters = data.patient[fit]
    folds = RA.patient_folds(clusters, RA.N_FOLDS, seed + 1000 * g)
    subA = RA.nested_subsets(clusters, RA.SUB_SEED_S + seed + 100 * g)
    S = RA.crossfit_models(data, fit, folds, subA, seed, joint=False, salt=10000 * g + 10)   # as Part 10
    ft = torch.as_tensor(fit, device=data.dev)

    def full_view(f):
        """cross-fitted S_f cycles on the training pool, as full-size (N, P) tensors indexed by data position."""
        s_cf, e_cf, m_cf = L.decode(S[f][0].to(data.dev), data)
        P = s_cf.shape[1]
        Sf = torch.full((data.N, P), -1.0, device=data.dev); Ef = Sf.clone(); Mf = torch.zeros((data.N, P), dtype=torch.bool, device=data.dev)
        Sf[ft], Ef[ft], Mf[ft] = s_cf, e_cf, m_cf
        return Sf, Ef, Mf
    sq, _ = CL.train(data, fit, seed * 10 + 7 + 1000 * g, estar())
    sq.eval()
    lrn = train_lrn(data, fit, seed * 10 + 8 + 1000 * g, estar('det'), full_view(FRACS[0]))
    lrn1 = train_lrn(data, fit, seed * 10 + 9 + 1000 * g, estar('det'), full_view(FRACS[-1]))
    it = torch.as_tensor(out_idx, device=data.dev)
    y = data.diag[it].cpu().numpy()
    z = dict(idx=out_idx, patient=np.asarray(data.patient[out_idx]), split=np.asarray(data.split[out_idx]), y=y,
             fracs=np.array(FRACS), n_train_S=np.array([len(subA[f]) for f in FRACS]))
    yf = data.diag.cpu().numpy()[fit]
    z['const'] = int(np.bincount(yf[yf != IGN]).argmax())
    z['sq_seg'] = np.zeros((len(FRACS), len(out_idx)), np.int64)
    gs, ge, gm = data.gt_s[it], data.gt_e[it], data.gt_m[it]
    hits = []
    for i, f in enumerate(FRACS):
        s, e, m = L.decode(L.predict_probs(S[f][1], data, out_idx), data)
        z['sq_seg'][i] = diag_on(data, sq, out_idx, s, e, m)
        h, npred, nann, _ = RA.match_units(s, e, m, gs, ge, gm)
        hits.append(2 * h.sum() / max(1, npred.sum() + nann.sum()))
        if f in (FRACS[0], FRACS[-1]):
            z['lrn_seg_%s' % ('lo' if f == FRACS[0] else 'hi')] = diag_on(data, lrn, out_idx, s, e, m)
        if f == FRACS[-1]:
            z['lrn1_seg_hi'] = diag_on(data, lrn1, out_idx, s, e, m)
    z['seg_f1'] = np.array(hits)
    z['sq_orc'] = diag_on(data, sq, out_idx, gs, ge, gm)
    z['sq_det'] = diag_on(data, sq, out_idx, data.seg_s[it], data.seg_e[it], data.seg_m[it])
    z['lrn_orc'] = diag_on(data, lrn, out_idx, gs, ge, gm)
    z['lrn1_orc'] = diag_on(data, lrn1, out_idx, gs, ge, gm)
    z['geo_orc'] = geo_predict(data, fit, out_idx, 'gt')
    z['geo_det'] = geo_predict(data, fit, out_idx, 'seg')
    return z


def summary(z, seed, tag):
    y = z['y']; ok = y != IGN
    a = lambda p: (p[ok] == y[ok]).mean()
    return ('seed %d %s: sq on S_f %s | sq annotated %.3f | sq detector %.3f | lrn on S_1/16 %.3f, on S_1 %.3f, annotated %.3f | '
            'lrn1 on S_1 %.3f, annotated %.3f | geometry-only annotated %.3f, detector %.3f | seg F1 %s | const %.3f'
            % (seed, tag, ' '.join('%.3f' % a(p) for p in z['sq_seg']), a(z['sq_orc']), a(z['sq_det']), a(z['lrn_seg_lo']),
               a(z['lrn_seg_hi']), a(z['lrn_orc']), a(z['lrn1_seg_hi']), a(z['lrn1_orc']), a(z['geo_orc']), a(z['geo_det']),
               np.round(z['seg_f1'], 3), (y[ok] == z['const']).mean()))


def main():
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    args = sys.argv[1:]
    if args[0] != 'cf':
        if os.environ.get('PV3_TEST') == '1':
            raise SystemExit('rehearsal mode never reads test rows; unset PV3_TEST')
        import part11_gate as GATE
        h = GATE.part11_hash()
        data = RA.load('sprsound', 'rehearsal')
        out_dir = os.path.join(ROOT, 'misled', 'rehearsal'); os.makedirs(out_dir, exist_ok=True)
        for seed in [int(x) for x in args]:
            t0 = time.time()
            z = run_one(data, data.idx(FIT), data.idx(VAL), seed, 0)
            np.savez_compressed(os.path.join(out_dir, 'misled_seed%d.npz' % seed), **z, part11_hash=h)
            print(summary(z, seed, '[%.0fs] VALIDATION' % (time.time() - t0)), flush=True)
        print('MISLED_DONE REHEARSAL', flush=True)
        return
    if os.environ.get('PV3_TEST') != '1':
        raise SystemExit('cf mode requires PV3_TEST=1 (and the Part-11 freeze)')
    import part11_gate as GATE
    CONST = GATE.freeze_gate()
    crashfix = os.environ.get('PV3_CRASHFIX') == '1'
    seeds = [int(x) for x in args[1:]]
    assert seeds == CONST['run_seeds']['cf'], 'seeds differ from the frozen list %s' % CONST['run_seeds']['cf']
    data = RA.load('sprsound', 'cf')
    RA.check_fit_identity(data, 'sprsound')
    splits = {g: RA.outer_splits(data, 'sprsound', g) for g in range(RA.G_OUT)}
    out_dir = os.path.join(ROOT, 'misled', 'cf'); os.makedirs(out_dir, exist_ok=True)
    if os.path.exists(os.path.join(out_dir, 'SCORED.marker')):
        raise SystemExit('refused: outcomes were already scored')
    h = GATE.part11_hash()
    RA.start_marker(out_dir, 'misled_cf', seeds, crashfix)
    open(os.path.join(out_dir, 'STARTED_misled_cf'), 'a').write('part11_hash %s\n' % h)

    def done_ok(path):
        try:
            zz = np.load(path); return str(zz['part11_hash']) == h and 'lrn1_orc' in zz.files
        except Exception:   # noqa: BLE001
            return False
    for seed in seeds:
        for g in range(RA.G_OUT):
            fo = os.path.join(out_dir, 'misled_cf_s%d_g%d.npz' % (seed, g))
            if os.path.exists(fo):
                if crashfix and done_ok(fo):
                    continue
                if not crashfix:
                    raise SystemExit('refused: %s exists (outcomes are read once)' % fo)
            t0 = time.time()
            fit_g, _, out_g = splits[g]
            z = run_one(data, fit_g, out_g, seed, g)
            RA.save_atomic(fo, **z, part11_hash=h)
            print('cf seed %d group %d done [%.0fs] (outcomes saved, not printed)' % (seed, g, time.time() - t0), flush=True)
    print('MISLED_DONE CF', flush=True)


if __name__ == '__main__':
    main()
