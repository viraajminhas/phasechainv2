"""Part 12: porting a pipeline across populations. Which step must be re-annotated on the new population, and does
ceiling analysis know? Two directions: hf2spr (adult HF_Lung source, paediatric SPRSound target) and spr2hf.
Frozen with Part 12 of docs/PREREGISTRATION.md (hash in part12_gate.py).

Per (direction, seed, outer group g of the TARGET): the source segmenter S_src and labeller L_src are trained once per
seed on the source's whole FIT (they never see the target); target segmenters S_f and labellers L_f are trained on
nested fractions f of FIT_g's patients (clusters on HF_Lung) exactly as Part 10 (run_alloc.crossfit_models, same folds,
subsets and salts). Every (S, L) pair, S and L each in {src, 1/16, 1/8, 1/4, 1/2, 1}, gets its own label model: a
multinomial logistic regression on the COMMON presence space [CAS present, DAS present, both] (max over the pair's
events of the labeller's CAS-type and DAS-type probability), fitted on FIT_g record labels (cross-fitted presence for
target taggers, direct for source taggers) and read on OUT_g (and DEV_g). Oracles at every pair: 10 = annotated events
with L's labels; 01 = annotated findings on S's events (binary presence; the label model is held fixed, as ceiling
analysis holds it); 10r and 01r = the same two substitutions with the label model REFIT on FIT_g's substituted presence,
and 10r_own, 01r_own = those refit label models read on the pair's own presence (so that, per step, the fixed credit
C_own = acc(01) - acc(00), the matched value D* = acc(01r) - acc(00) and the annotation-trained credit
C_perf = acc(01r) - acc(01r_own) can be compared); 11 = annotated presence. Readings: S's event F1 and L's type
accuracy on annotated events.

  python run_crosspop.py <direction> <seed> [...]                 REHEARSAL: source FIT -> target VAL (one group)
  PV3_TEST=1 python run_crosspop.py cf <direction> <seed> [...]   CROSS-FIT: target outer groups (Part 10 pools)
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import os
import sys
import time

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import hf_common as H                                        # noqa: E402
import run_alloc as RA                                       # noqa: E402
import run_external as RX                                    # noqa: E402
import run_compose as RC                                     # noqa: E402
from pv3.data import Data, ROOT, FIT, VAL, IGN               # noqa: E402
from pv3 import lseg as L                                    # noqa: E402

FRACS = RA.FRACS
OPTS = ['src'] + ['%.4g' % f for f in FRACS]
SETS = {'sprsound': dict(cas=[1, 2, 3, 6], das=[4, 5, 6]), 'hflung': dict(cas=[2, 3], das=[1, 3])}
DIRS = {'hf2spr': ('hflung', 'sprsound'), 'spr2hf': ('sprsound', 'hflung'), 'spr2ext': ('sprsound', 'sprsound')}
# spr2ext: source = SPRSound 2022 FIT, target = the BioCAS 2023-25 releases (one Data object holds the 2022 FIT / VAL rows and
# the release rows as TEST); readings only in the scorer (no test, no guard). Rehearsal: target taggers on the release rows,
# read on the 2022 VAL rows (no release row is an outcome before the freeze).
OUT = os.path.join(ROOT, 'crosspop')


def ext_splits(data, g):
    """outer group g of the release rows (TEST), by patient; FIT_g = other release rows; DEV_g = 2022 VAL rows.
    Release patients that also appear in the 2022 FIT / VAL rows are excluded from the pool (the source saw them)."""
    te = data.idx(2)
    seen = set(data.patient[np.concatenate([data.idx(FIT), data.idx(VAL)])].tolist())
    te = te[~np.isin(data.patient[te], list(seen))]
    grp = np.array([RA.outer_group(p) for p in data.patient[te]])
    return te[grp != g], data.idx(VAL), te[grp == g]


def load_pair(direction, mode):
    src_ds, tgt_ds = DIRS[direction]
    if direction == 'spr2ext':
        data, _ = RX.load_ext_data()
        return data, data, src_ds, tgt_ds
    src = Data('sprsound', 'audioset') if src_ds == 'sprsound' else H.load('hflung')
    if mode == 'rehearsal':
        tgt = Data('sprsound', 'audioset') if tgt_ds == 'sprsound' else H.load('hflung')
    else:
        tgt = RA.load(tgt_ds, 'cf')
    return src, tgt, src_ds, tgt_ds


def typ(labels, sets):
    """finding ids -> type code: 0 none, 1 DAS, 2 CAS, 3 both."""
    cas = np.isin(labels, sets['cas']); das = np.isin(labels, sets['das'])
    return 2 * cas.astype(int) + das.astype(int)


def collapse_probs(ul, m, sets):
    """unit logits [n,P,K] (mean log-probs) -> [n,3]: max over valid units of P(CAS-type), P(DAS-type), and their product."""
    p = torch.softmax(ul, -1) * m[..., None]
    cas = p[..., sets['cas']].sum(-1).max(1).values; das = p[..., sets['das']].sum(-1).max(1).values
    return torch.stack([cas, das, cas * das], -1).cpu().numpy()


def collapse_labels(lab, m, sets):
    """finding ids on units [n,P] (IGN/0 = none) -> binary [n,3]."""
    t = typ(lab.cpu().numpy(), sets) * m.cpu().numpy()
    cas = (t >= 2).any(1).astype(float); das = ((t == 1) | (t == 3)).any(1).astype(float)
    return np.stack([cas, das, cas * das], -1)


def annotated_presence(data, idx, sets):
    find = data.find.cpu().numpy()[idx]; fv = data.find_valid.cpu().numpy()[idx]
    t = typ(find, sets) * fv
    cas = (t >= 2).any(1).astype(float); das = ((t == 1) | (t == 3)).any(1).astype(float)
    return np.stack([cas, das, cas * das], -1)


def feats_on_units(pr, s, e, m, K, sets):
    return collapse_probs(L.unit_logits(pr, s, e, m, K), m, sets)


def run_one(src, tgt, src_ds, tgt_ds, src_models, fit, evals, seed, g):
    """evals: {name: idx}; returns {name: z}."""
    dev = tgt.dev
    K_src, K_tgt = src.cfg['n_find'], tgt.cfg['n_find']
    clusters = tgt.patient[fit]
    folds = RA.patient_folds(clusters, RA.N_FOLDS, seed + 1000 * g)
    subA = RA.nested_subsets(clusters, RA.SUB_SEED_S + seed + 100 * g)
    subB = RA.nested_subsets(clusters, RA.SUB_SEED_L + seed + 100 * g)
    S = RA.crossfit_models(tgt, fit, folds, subA, seed, joint=False, salt=10000 * g + 10)
    Lm = RA.crossfit_models(tgt, fit, folds, subB, seed, joint=True, salt=10000 * g + 50)
    S_src, L_src = src_models
    Sfit = {'src': L.predict_probs(S_src, tgt, fit).cpu()}; Lfit = {'src': L.predict_probs(L_src, tgt, fit).cpu()}
    Sfin = {'src': S_src}; Lfin = {'src': L_src}
    for f, name in zip(FRACS, OPTS[1:]):
        Sfit[name], Sfin[name] = S[f][0], S[f][1]; Lfit[name], Lfin[name] = Lm[f][0], Lm[f][1]
    Kof = lambda name: K_src if name == 'src' else K_tgt
    setsof = lambda name: SETS[src_ds] if name == 'src' else SETS[tgt_ds]
    y = tgt.diag.cpu().numpy(); fit_d = y[fit] != IGN
    fit_it = torch.as_tensor(fit, device=dev)
    # label models per (S, L) pair on FIT_g: on the pair's own presence and refit on annotated-finding presence
    dec_fit = {sn: L.decode(Sfit[sn].to(dev), tgt) for sn in OPTS}
    gold_fit = {sn: RA.gold_labels_on(tgt, fit_it, *dec_fit[sn]) for sn in OPTS}
    lrs, lrs_refit, lrs_refit10 = {}, {}, {}
    gsf, gef, gmf = tgt.gt_s[fit_it], tgt.gt_e[fit_it], tgt.gt_m[fit_it]
    for sn in OPTS:
        X01f = collapse_labels(gold_fit[sn], dec_fit[sn][2], SETS[tgt_ds])
        lrs_refit[sn] = LogisticRegression(C=RC.LR_C, max_iter=5000).fit(X01f[fit_d], y[fit][fit_d])
        for ln in OPTS:
            pr = RA.combine(Sfit[sn].to(dev), Lfit[ln].to(dev))
            X = feats_on_units(pr, *dec_fit[sn], Kof(ln), setsof(ln))
            lrs[sn, ln] = LogisticRegression(C=RC.LR_C, max_iter=5000).fit(X[fit_d], y[fit][fit_d])
            if sn == OPTS[0]:
                X10f = feats_on_units(pr, gsf, gef, gmf, Kof(ln), setsof(ln))      # annotated events with L's labels (FIT_g)
                lrs_refit10[ln] = LogisticRegression(C=RC.LR_C, max_iter=5000).fit(X10f[fit_d], y[fit][fit_d])
    out = {}
    for ev_name, ev in evals.items():
        it = torch.as_tensor(ev, device=dev)
        gs, ge, gm = tgt.gt_s[it], tgt.gt_e[it], tgt.gt_m[it]
        n, nO, C = len(ev), len(OPTS), tgt.cfg['n_diag']
        z = dict(idx=ev, patient=np.asarray(tgt.patient[ev]), split=np.asarray(tgt.split[ev]), y=y[ev], opts=np.array(OPTS),
                 n_train_S=np.array([len(subA[f]) for f in FRACS]), n_train_L=np.array([len(subB[f]) for f in FRACS]),
                 const=int(np.bincount(y[fit][fit_d]).argmax()))
        for k in ('v00', 'v10', 'v01', 'v01r', 'v11', 'v10r', 'v10r_own', 'v01r_own'):
            z[k] = np.zeros((nO, nO, n), np.int64)
        z['p00'] = np.zeros((nO, nO, n, C), np.float32)
        z['seg_f1'] = np.zeros(nO); z['lab_type_acc'] = np.zeros(nO)
        Sev = {sn: L.predict_probs(Sfin[sn], tgt, ev) for sn in OPTS}
        Lev = {ln: L.predict_probs(Lfin[ln], tgt, ev) for ln in OPTS}
        dec = {sn: L.decode(Sev[sn], tgt) for sn in OPTS}
        X11 = annotated_presence(tgt, ev, SETS[tgt_ds])
        fv = tgt.find_valid[it]; gold_t = typ(tgt.find.cpu().numpy()[ev], SETS[tgt_ds])
        for i, sn in enumerate(OPTS):
            s, e, m = dec[sn]
            h, npred, nann, _ = RA.match_units(s, e, m, gs, ge, gm)
            z['seg_f1'][i] = 2 * h.sum() / max(1, npred.sum() + nann.sum())
            X01 = collapse_labels(RA.gold_labels_on(tgt, it, s, e, m), m, SETS[tgt_ds])
            for j, ln in enumerate(OPTS):
                pr = RA.combine(Sev[sn], Lev[ln]); K, st = Kof(ln), setsof(ln)
                lr = lrs[sn, ln]
                X00 = feats_on_units(pr, s, e, m, K, st); X10 = feats_on_units(pr, gs, ge, gm, K, st)
                z['v00'][i, j] = lr.predict(X00); z['p00'][i, j][:, lr.classes_] = lr.predict_proba(X00)
                z['v10'][i, j] = lr.predict(X10); z['v01'][i, j] = lr.predict(X01); z['v11'][i, j] = lr.predict(X11)
                z['v01r'][i, j] = lrs_refit[sn].predict(X01); z['v01r_own'][i, j] = lrs_refit[sn].predict(X00)
                z['v10r'][i, j] = lrs_refit10[ln].predict(X10); z['v10r_own'][i, j] = lrs_refit10[ln].predict(X00)
        for j, ln in enumerate(OPTS):
            pred = L.unit_logits(Lev[ln], gs, ge, gm, Kof(ln)).argmax(-1).cpu().numpy()
            ok = fv.cpu().numpy()
            z['lab_type_acc'][j] = ((typ(pred, setsof(ln)) == gold_t) & ok).sum() / max(1, ok.sum())
        out[ev_name] = z
    return out


def summary(z, direction, seed, tag):
    y = z['y']; ok = y != IGN
    acc = lambda v: (v[ok] == y[ok]).mean()
    arec = lambda v: (v[ok][y[ok] != 0] == y[ok][y[ok] != 0]).mean()
    o = ['%s seed %d %s: accuracy, rows S in %s, cols L (same order); majority %.3f' % (direction, seed, tag, OPTS, (y[ok] == z['const']).mean())]
    for i, sn in enumerate(OPTS):
        o.append('   S=%-6s %s | seg F1 %.3f | L type acc (col) %.3f' % (sn, ' '.join('%.3f' % acc(z['v00'][i, j]) for j in range(len(OPTS))),
                                                                       z['seg_f1'][i], z['lab_type_acc'][i]))
    c00, c10, c01, c01r = (acc(z[k][0, 0]) for k in ('v00', 'v10', 'v01', 'v01r'))
    c10r, c10ro, c01ro = (acc(z[k][0, 0]) for k in ('v10r', 'v10r_own', 'v01r_own'))
    o.append('   transferred state: acc %.3f, abnormal recall %.3f; fixed credits seg %+.3f, lab %+.3f; matched D* seg %+.3f, lab %+.3f; '
             'annotation-trained credits seg %+.3f, lab %+.3f; re-annotate findings (S=src,L=1) %+.3f, boundaries (S=1,L=src) %+.3f, '
             'both %+.3f; abnormal recall with findings re-annotated %.3f'
             % (c00, arec(z['v00'][0, 0]), c10 - c00, c01 - c00, c10r - c00, c01r - c00, c10r - c10ro, c01r - c01ro,
                acc(z['v00'][0, 5]) - c00, acc(z['v00'][5, 0]) - c00, acc(z['v00'][5, 5]) - c00, arec(z['v00'][0, 5])))
    return '\n'.join(o)


def main():
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    args = sys.argv[1:]
    mode = 'cf' if args[0] == 'cf' else 'rehearsal'
    direction = args[1] if mode == 'cf' else args[0]
    seeds = [int(x) for x in (args[2:] if mode == 'cf' else args[1:])]
    assert direction in DIRS
    if mode == 'rehearsal' and os.environ.get('PV3_TEST') == '1':
        raise SystemExit('rehearsal mode never reads test rows; unset PV3_TEST')
    if mode == 'cf':
        if os.environ.get('PV3_TEST') != '1':
            raise SystemExit('cf mode requires PV3_TEST=1 (and the Part-12 freeze)')
        import part12_gate as GATE
        CONST = GATE.freeze_gate()
        assert seeds == CONST['run_seeds'][direction], 'seeds differ from the frozen list %s' % CONST['run_seeds'][direction]
    src, tgt, src_ds, tgt_ds = load_pair(direction, mode)
    cache = {}

    def source_models(seed):
        if seed not in cache:
            fit = src.idx(FIT)
            cache[seed] = (L.train_tagger(src, fit, seed * 100 + 1, joint=False), L.train_tagger(src, fit, seed * 100 + 2, joint=True))
        return cache[seed]
    if mode == 'rehearsal':
        out_dir = os.path.join(OUT, 'rehearsal'); os.makedirs(out_dir, exist_ok=True)
        fit, ev = tgt.idx(FIT), tgt.idx(VAL)
        if direction == 'spr2ext':
            fit = ext_splits(tgt, -1)[0]                       # all eligible release rows train the target taggers
            print('spr2ext rehearsal: target taggers on %d release rows, read on %d 2022 VAL rows' % (len(fit), len(ev)), flush=True)
        for seed in seeds:
            t0 = time.time()
            z = run_one(src, tgt, src_ds, tgt_ds, source_models(seed), fit, {'val': ev}, seed, 0)['val']
            np.savez_compressed(os.path.join(out_dir, 'crosspop_%s_seed%d.npz' % (direction, seed)), **z)
            print(summary(z, direction, seed, '[%.0fs] VALIDATION' % (time.time() - t0)), flush=True)
        print('CROSSPOP_DONE REHEARSAL', direction, flush=True)
        return
    crashfix = os.environ.get('PV3_CRASHFIX') == '1'
    if direction == 'spr2ext':
        splits = {g: ext_splits(tgt, g) for g in range(RA.G_OUT)}
        n_all, n_pool = len(tgt.idx(2)), sum(len(o) for _, _, o in splits.values())
        print('spr2ext: release rows %d, in the pool %d (patients also in 2022 FIT/VAL excluded: %d)' % (n_all, n_pool, n_all - n_pool), flush=True)
    else:
        if tgt_ds == 'sprsound':
            RA.check_fit_identity(tgt, 'sprsound')
        splits = {g: RA.outer_splits(tgt, tgt_ds, g) for g in range(RA.G_OUT)}
    out_dir = os.path.join(OUT, 'cf'); os.makedirs(out_dir, exist_ok=True)
    if os.path.exists(os.path.join(out_dir, 'SCORED.marker')):
        raise SystemExit('refused: outcomes were already scored')
    h = GATE.part12_hash()
    RA.start_marker(out_dir, 'crosspop_' + direction, seeds, crashfix)
    open(os.path.join(out_dir, 'STARTED_crosspop_' + direction), 'a').write('part12_hash %s\n' % h)

    def done_ok(path):
        try:
            zz = np.load(path); return str(zz['part12_hash']) == h and 'v01r_own' in zz.files
        except Exception:   # noqa: BLE001
            return False
    for seed in seeds:
        for g in range(RA.G_OUT):
            fo = os.path.join(out_dir, 'crosspop_%s_s%d_g%d_out.npz' % (direction, seed, g))
            fd = fo.replace('_out.npz', '_dev.npz')
            if os.path.exists(fo):
                if crashfix and done_ok(fo) and done_ok(fd):
                    continue
                if not crashfix:
                    raise SystemExit('refused: %s exists (outcomes are read once)' % fo)
            t0 = time.time()
            fit_g, dev_g, out_g = splits[g]
            zz = run_one(src, tgt, src_ds, tgt_ds, source_models(seed), fit_g, {'dev': dev_g, 'out': out_g}, seed, g)
            RA.save_atomic(fd, **zz['dev'], part12_hash=h)
            RA.save_atomic(fo, **zz['out'], part12_hash=h)
            print('%s seed %d group %d done [%.0fs] (outcomes saved, not printed)' % (direction, seed, g, time.time() - t0), flush=True)
    print('CROSSPOP_DONE CF', direction, flush=True)


if __name__ == '__main__':
    main()
