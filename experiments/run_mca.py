"""Part 13: matched-consumer ceiling analysis on a fresh population. Target = ICBHI 2017 (adults; Portugal and Greece;
four stethoscopes and microphones), never a Part 10-12 outcome; sources = HF_Lung (adults) and SPRSound (children).
Frozen with Part 13 of docs/PREREGISTRATION.md (hash in part13_gate.py).

Everything in Part 12's runner (run_crosspop.run_one) is kept: source taggers trained per seed on the source's whole FIT;
target segmenters and labellers on nested fractions of FIT_g's patients with Part 10's folds, subsets and salts; one label
model per (S, L) pair on the common presence space fitted on FIT_g record labels; oracles 10, 01, 11, the refit oracles
10r, 01r and their own-input readings 10r_own, 01r_own. Two additions:
 (a) PILOT-REFIT oracles 10r_p, 01r_p (and _own_p): the same refit label models fitted only on the FIT_g recordings of
     the 1/16 annotation subset of that step (the patients whose annotation trains the 1/16 tagger), so that matched
     ceiling analysis costs the annotation of a 1/16 pilot; a refit with fewer than two record classes in its rows is
     replaced by the constant majority class of those rows (counted in n_const_p).
 (b) a WEAK source segmenter 'srcw' (positive control for a segmentation bottleneck): the source segmenter's decoded units,
     each kept only if md5('part13weak_<recording id>_<unit index>') mod 100 < 10 (fixed, independent of the seed).
 (c) a SECOND CONSUMER FAMILY (keys prefixed g_): every label model above is also fitted as gradient-boosted trees
     (HistGradientBoostingClassifier, 100 iterations, learning rate 0.1, 8 leaves, 10 samples per leaf, no early stopping;
     fixed, untuned) on the same presence features and rows, so that every credit exists for both consumer families.
 (d) class PROBABILITIES of every consumer and oracle at the two decision states (rows src and srcw, labeller src), keys
     pr_* and g_pr_* [2, n, C], so that credits can also be read in log-loss, the loss both consumer families minimise.
Segmenter options (rows): src, srcw, 1/16, 1/8, 1/4, 1/2, 1; labeller options (columns): src, 1/16, ..., 1.

  python run_mca.py <direction> <seed> [...]                 REHEARSAL: source FIT -> target VAL (one group)
  PV3_TEST=1 python run_mca.py cf <direction> <seed> [...]   CROSS-FIT: target outer groups
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import hashlib
import os
import sys
import time

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import hf_common as H                                        # noqa: E402
import run_alloc as RA                                       # noqa: E402
import run_compose as RC                                     # noqa: E402
import run_crosspop as CP                                    # noqa: E402
from pv3.data import Data, ROOT, FIT, VAL, TEST, IGN         # noqa: E402
from pv3 import lseg as L                                    # noqa: E402

FRACS = RA.FRACS
OPTS_L = ['src'] + ['%.4g' % f for f in FRACS]
OPTS_S = ['src', 'srcw'] + ['%.4g' % f for f in FRACS]
SETS = dict(CP.SETS, icbhi_rec=dict(cas=[2, 3], das=[1, 3]))
DIRS = {'hf2icbhi': ('hflung', 'icbhi_rec'), 'spr2icbhi': ('sprsound', 'icbhi_rec')}
WEAK_KEEP = 10                     # percent of the source segmenter's units kept by 'srcw' (25 in the first rehearsal)
OUT = os.path.join(ROOT, 'mca')
KEYS = ('v00', 'v10', 'v01', 'v01r', 'v11', 'v10r', 'v10r_own', 'v01r_own', 'v01r_p', 'v10r_p', 'v01r_own_p', 'v10r_own_p')
KEYS_G = tuple('g_' + k for k in KEYS)       # the same oracles with the boosted-tree consumer


def load_icbhi_rec():
    import pv3.data as D
    D.DS['icbhi_rec'] = dict(D.DS['icbhi'], n_diag=4)
    repo = D.REPO
    try:
        D.REPO = os.path.join(ROOT, 'icbhi_rec')
        return Data('icbhi_rec', 'audioset')
    finally:
        D.REPO = repo


def load_pair(direction):
    src_ds, tgt_ds = DIRS[direction]
    src = Data('sprsound', 'audioset') if src_ds == 'sprsound' else H.load('hflung')
    return src, load_icbhi_rec(), src_ds, tgt_ds


def icbhi_splits(data, g):
    """as run_alloc.outer_splits for SPRSound: groups by patient over all rows; DEV_g = VAL rows of patients outside g;
    OUT_g = FIT rows of g plus the official-test rows of g whose patient is not a VALIDATION patient."""
    grp = np.array([RA.outer_group(p) for p in data.patient])
    fit_all, val_all, te = data.idx(FIT), data.idx(VAL), data.idx(TEST)
    te_keep = te[~np.isin(data.patient[te], data.patient[val_all])]
    pool = np.concatenate([fit_all, te_keep])
    fit_g = pool[grp[pool] != g]
    dev_g = val_all[grp[val_all] != g]
    out_g = pool[grp[pool] == g]
    pf, pd, po = (set(data.patient[x].tolist()) for x in (fit_g, dev_g, out_g))
    assert not (pf & po) and not (pd & po), 'outer split is not patient-disjoint'
    assert not np.isin(out_g, val_all).any(), 'a VALIDATION row is an outcome'
    return fit_g, dev_g, out_g


def weak_keep(data):
    """[N, P] bool: which unit slots of the source segmenter 'srcw' keeps (fixed per recording id and unit index)."""
    P = min(data.cfg['max_seg'], data.cfg['max_gt'])
    k = np.zeros((data.N, P), bool)
    for i, rid in enumerate(data.ids):
        for u in range(P):
            k[i, u] = int(hashlib.md5(('part13weak_%s_%d' % (rid, u)).encode()).hexdigest(), 16) % 100 < WEAK_KEEP
    return torch.as_tensor(k, device=data.dev)


def fit_lr(X, y):
    """multinomial LR as Part 12; a constant majority predictor if the rows hold fewer than two classes."""
    if len(np.unique(y)) < 2:
        c = int(np.bincount(y).argmax())

        class Const:
            classes_ = np.array([c])
            constant = True

            def predict(self, X):
                return np.full(len(X), c)
        return Const()
    return LogisticRegression(C=RC.LR_C, max_iter=5000).fit(X, y)


def fit_gb(X, y):
    """second consumer family (fixed, untuned): gradient-boosted trees on the same presence features."""
    if len(np.unique(y)) < 2:
        return fit_lr(X, y)
    return HistGradientBoostingClassifier(max_iter=100, learning_rate=0.1, max_leaf_nodes=8, min_samples_leaf=10,
                                          early_stopping=False, random_state=0).fit(X, y)


FAMILIES = (('', fit_lr), ('g_', fit_gb))      # key prefix, consumer fit: logistic regression (primary), boosted trees
PKEYS = ('v00', 'v10', 'v01', 'v01r', 'v10r', 'v01r_own', 'v10r_own', 'v01r_p', 'v10r_p')   # probabilities saved at (src|srcw, L_src)


def proba(model, X, C):
    """[n, C] class probabilities in record-label order (one-hot for a constant predictor; absent classes get 0)."""
    P = np.zeros((len(X), C), np.float32)
    if hasattr(model, 'constant'):
        P[:, int(model.classes_[0])] = 1.0
    else:
        P[:, model.classes_] = model.predict_proba(X)
    return P


def run_one(src, tgt, src_ds, tgt_ds, src_models, fit, evals, seed, g, keep):
    """evals: {name: idx}; returns {name: z}. Target taggers exactly as run_crosspop.run_one (Part 10 seeding)."""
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
    for f, name in zip(FRACS, OPTS_L[1:]):
        Sfit[name], Sfin[name] = S[f][0], S[f][1]; Lfit[name], Lfin[name] = Lm[f][0], Lm[f][1]
    Kof = lambda name: K_src if name == 'src' else K_tgt
    setsof = lambda name: SETS[src_ds] if name == 'src' else SETS[tgt_ds]
    sprob = lambda sn: 'src' if sn == 'srcw' else sn                 # srcw shares S_src's frame probabilities
    y = tgt.diag.cpu().numpy(); fit_d = y[fit] != IGN
    fit_it = torch.as_tensor(fit, device=dev)
    pilotA = np.isin(np.arange(len(fit)), subA[FRACS[0]]) & fit_d     # 1/16 boundary-annotation pilot (FIT_g positions)
    pilotB = np.isin(np.arange(len(fit)), subB[FRACS[0]]) & fit_d     # 1/16 finding-annotation pilot

    def decode(sn, probs, it):
        s, e, m = L.decode(probs, tgt)
        return (s, e, m & keep[it]) if sn == 'srcw' else (s, e, m)
    dec_fit = {sn: decode(sn, Sfit[sprob(sn)].to(dev), fit_it) for sn in OPTS_S}
    gold_fit = {sn: RA.gold_labels_on(tgt, fit_it, *dec_fit[sn]) for sn in OPTS_S}
    gsf, gef, gmf = tgt.gt_s[fit_it], tgt.gt_e[fit_it], tgt.gt_m[fit_it]
    yf = y[fit]
    Xown, X01fit, X10fit = {}, {}, {}                 # consumer inputs on FIT_g (computed once, shared by both families)
    for sn in OPTS_S:
        X01fit[sn] = CP.collapse_labels(gold_fit[sn], dec_fit[sn][2], SETS[tgt_ds])
        for ln in OPTS_L:
            pr = RA.combine(Sfit[sprob(sn)].to(dev), Lfit[ln].to(dev))
            Xown[sn, ln] = CP.feats_on_units(pr, *dec_fit[sn], Kof(ln), setsof(ln))
            if sn == 'src':
                X10fit[ln] = CP.feats_on_units(pr, gsf, gef, gmf, Kof(ln), setsof(ln))      # annotated events with L's labels
    fam = {}
    for pre, fitfn in FAMILIES:
        lrs, refit, refit_p, refit10, refit10_p = {}, {}, {}, {}, {}
        n_const_p = 0
        for sn in OPTS_S:
            refit[sn] = fitfn(X01fit[sn][fit_d], yf[fit_d])
            refit_p[sn] = fitfn(X01fit[sn][pilotB], yf[pilotB]); n_const_p += int(hasattr(refit_p[sn], 'constant'))
            for ln in OPTS_L:
                lrs[sn, ln] = fitfn(Xown[sn, ln][fit_d], yf[fit_d])
        for ln in OPTS_L:
            refit10[ln] = fitfn(X10fit[ln][fit_d], yf[fit_d])
            refit10_p[ln] = fitfn(X10fit[ln][pilotA], yf[pilotA]); n_const_p += int(hasattr(refit10_p[ln], 'constant'))
        fam[pre] = (lrs, refit, refit_p, refit10, refit10_p, n_const_p)
    out = {}
    nS, nL = len(OPTS_S), len(OPTS_L)
    for ev_name, ev in evals.items():
        it = torch.as_tensor(ev, device=dev)
        gs, ge, gm = tgt.gt_s[it], tgt.gt_e[it], tgt.gt_m[it]
        n, C = len(ev), tgt.cfg['n_diag']
        z = dict(idx=ev, patient=np.asarray(tgt.patient[ev]), split=np.asarray(tgt.split[ev]), y=y[ev],
                 opts_S=np.array(OPTS_S), opts_L=np.array(OPTS_L),
                 n_train_S=np.array([len(subA[f]) for f in FRACS]), n_train_L=np.array([len(subB[f]) for f in FRACS]),
                 n_pilot=np.array([int(pilotA.sum()), int(pilotB.sum())]), n_const_p=np.array(fam[''][5]),
                 g_n_const_p=np.array(fam['g_'][5]), const=int(np.bincount(yf[fit_d]).argmax()))
        for k in KEYS + KEYS_G:
            z[k] = np.zeros((nS, nL, n), np.int64)
        for pre, _ in FAMILIES:
            for k in PKEYS:
                z[pre + 'pr_' + k] = np.zeros((2, n, C), np.float32)
        z['p00'] = np.zeros((nS, nL, n, C), np.float32)
        z['seg_f1'] = np.zeros(nS); z['lab_type_acc'] = np.zeros(nL)
        Sev = {sn: L.predict_probs(Sfin[sn], tgt, ev) for sn in OPTS_L}
        Lev = {ln: L.predict_probs(Lfin[ln], tgt, ev) for ln in OPTS_L}
        dec = {sn: decode(sn, Sev[sprob(sn)], it) for sn in OPTS_S}
        X11 = CP.annotated_presence(tgt, ev, SETS[tgt_ds])
        fv = tgt.find_valid[it]; gold_t = CP.typ(tgt.find.cpu().numpy()[ev], SETS[tgt_ds])
        for i, sn in enumerate(OPTS_S):
            s, e, m = dec[sn]
            h, npred, nann, _ = RA.match_units(s, e, m, gs, ge, gm)
            z['seg_f1'][i] = 2 * h.sum() / max(1, npred.sum() + nann.sum())
            X01 = CP.collapse_labels(RA.gold_labels_on(tgt, it, s, e, m), m, SETS[tgt_ds])
            for j, ln in enumerate(OPTS_L):
                pr = RA.combine(Sev[sprob(sn)], Lev[ln]); K, st = Kof(ln), setsof(ln)
                X00 = CP.feats_on_units(pr, s, e, m, K, st); X10 = CP.feats_on_units(pr, gs, ge, gm, K, st)
                for pre, _ in FAMILIES:
                    lrs, refit, refit_p, refit10, refit10_p, _n = fam[pre]
                    lr = lrs[sn, ln]
                    z[pre + 'v00'][i, j] = lr.predict(X00)
                    if pre == '' and not hasattr(lr, 'constant'):
                        z['p00'][i, j][:, lr.classes_] = lr.predict_proba(X00)
                    z[pre + 'v10'][i, j] = lr.predict(X10); z[pre + 'v01'][i, j] = lr.predict(X01); z[pre + 'v11'][i, j] = lr.predict(X11)
                    z[pre + 'v01r'][i, j] = refit[sn].predict(X01); z[pre + 'v01r_own'][i, j] = refit[sn].predict(X00)
                    z[pre + 'v01r_p'][i, j] = refit_p[sn].predict(X01); z[pre + 'v01r_own_p'][i, j] = refit_p[sn].predict(X00)
                    z[pre + 'v10r'][i, j] = refit10[ln].predict(X10); z[pre + 'v10r_own'][i, j] = refit10[ln].predict(X00)
                    z[pre + 'v10r_p'][i, j] = refit10_p[ln].predict(X10); z[pre + 'v10r_own_p'][i, j] = refit10_p[ln].predict(X00)
                    if i in (0, 1) and j == 0:          # class probabilities at the two decision states (log-loss credits)
                        for k, (mdl, X) in dict(v00=(lr, X00), v10=(lr, X10), v01=(lr, X01), v01r=(refit[sn], X01),
                                                v10r=(refit10[ln], X10), v01r_own=(refit[sn], X00), v10r_own=(refit10[ln], X00),
                                                v01r_p=(refit_p[sn], X01), v10r_p=(refit10_p[ln], X10)).items():
                            z[pre + 'pr_' + k][i] = proba(mdl, X, C)
        for j, ln in enumerate(OPTS_L):
            pred = L.unit_logits(Lev[ln], gs, ge, gm, Kof(ln)).argmax(-1).cpu().numpy()
            ok = fv.cpu().numpy()
            z['lab_type_acc'][j] = ((CP.typ(pred, setsof(ln)) == gold_t) & ok).sum() / max(1, ok.sum())
        out[ev_name] = z
    return out


def summary(z, direction, seed, tag):
    y = z['y']; ok = y != IGN
    acc = lambda v: (v[ok] == y[ok]).mean()
    o = ['%s seed %d %s: accuracy, rows S in %s, cols L in %s; majority %.3f; pilot rows (seg, lab) %s; constant pilot refits %d'
         % (direction, seed, tag, OPTS_S, OPTS_L, (y[ok] == z['const']).mean(), z['n_pilot'].tolist(), int(z['n_const_p']))]
    for i, sn in enumerate(OPTS_S):
        o.append('   S=%-6s %s | seg F1 %.3f' % (sn, ' '.join('%.3f' % acc(z['v00'][i, j]) for j in range(len(OPTS_L))), z['seg_f1'][i]))
    for i, nm in ((0, 'transferred'), (1, 'weak segmenter')):
        a0 = acc(z['v00'][i, 0])
        cr = {k: acc(z[k][i, 0]) - a0 for k in ('v10', 'v01', 'v10r', 'v01r', 'v10r_p', 'v01r_p')}
        o.append('   %s: acc %.3f; fixed seg %+.3f lab %+.3f; matched seg %+.3f lab %+.3f; pilot-matched seg %+.3f lab %+.3f; '
                 're-annotate boundaries %+.3f, findings %+.3f'
                 % (nm, a0, cr['v10'], cr['v01'], cr['v10r'], cr['v01r'], cr['v10r_p'], cr['v01r_p'],
                    acc(z['v00'][6, 0]) - a0, acc(z['v00'][i, 5]) - a0))
    return '\n'.join(o)


def main():
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    args = sys.argv[1:]
    mode = 'cf' if args[0] == 'cf' else 'rehearsal'
    direction = args[1] if mode == 'cf' else args[0]
    seeds = [int(x) for x in (args[2:] if mode == 'cf' else args[1:])]
    assert direction in DIRS
    if mode == 'rehearsal' and os.environ.get('PV3_TEST') == '1':
        raise SystemExit('rehearsal mode never reads outcome rows; unset PV3_TEST')
    if mode == 'cf':
        if os.environ.get('PV3_TEST') != '1':
            raise SystemExit('cf mode requires PV3_TEST=1 (and the Part-13 freeze)')
        import part13_gate as GATE
        CONST = GATE.freeze_gate()
        assert seeds == CONST['run_seeds'][direction], 'seeds differ from the frozen list %s' % CONST['run_seeds'][direction]
    src, tgt, src_ds, tgt_ds = load_pair(direction)
    keep = weak_keep(tgt)
    cache = {}

    def source_models(seed):
        if seed not in cache:
            fit = src.idx(FIT)
            cache[seed] = (L.train_tagger(src, fit, seed * 100 + 1, joint=False), L.train_tagger(src, fit, seed * 100 + 2, joint=True))
        return cache[seed]
    if mode == 'rehearsal':
        out_dir = os.path.join(OUT, 'rehearsal'); os.makedirs(out_dir, exist_ok=True)
        fit, ev = tgt.idx(FIT), tgt.idx(VAL)            # target taggers on FIT rows only; read on VALIDATION (never an outcome)
        for seed in seeds:
            t0 = time.time()
            z = run_one(src, tgt, src_ds, tgt_ds, source_models(seed), fit, {'val': ev}, seed, 0, keep)['val']
            np.savez_compressed(os.path.join(out_dir, 'mca_%s_seed%d.npz' % (direction, seed)), **z)
            print(summary(z, direction, seed, '[%.0fs] VALIDATION' % (time.time() - t0)), flush=True)
        print('MCA_DONE REHEARSAL', direction, flush=True)
        return
    crashfix = os.environ.get('PV3_CRASHFIX') == '1'
    splits = {g: icbhi_splits(tgt, g) for g in range(RA.G_OUT)}
    print('%s: pool %d recordings (%d per group: %s)' % (direction, sum(len(o) for _, _, o in splits.values()), RA.G_OUT,
                                                        [len(o) for _, _, o in splits.values()]), flush=True)
    out_dir = os.path.join(OUT, 'cf'); os.makedirs(out_dir, exist_ok=True)
    if os.path.exists(os.path.join(out_dir, 'SCORED.marker')):
        raise SystemExit('refused: outcomes were already scored')
    h = GATE.part13_hash()
    RA.start_marker(out_dir, 'mca_' + direction, seeds, crashfix)
    open(os.path.join(out_dir, 'STARTED_mca_' + direction), 'a').write('part13_hash %s\n' % h)

    def done_ok(path):
        try:
            zz = np.load(path); return str(zz['part13_hash']) == h and 'g_pr_v10r_p' in zz.files
        except Exception:   # noqa: BLE001
            return False
    for seed in seeds:
        for g in range(RA.G_OUT):
            fo = os.path.join(out_dir, 'mca_%s_s%d_g%d_out.npz' % (direction, seed, g))
            fd = fo.replace('_out.npz', '_dev.npz')
            if os.path.exists(fo):
                if crashfix and done_ok(fo) and done_ok(fd):
                    continue
                if not crashfix:
                    raise SystemExit('refused: %s exists (outcomes are read once)' % fo)
            t0 = time.time()
            fit_g, dev_g, out_g = splits[g]
            zz = run_one(src, tgt, src_ds, tgt_ds, source_models(seed), fit_g, {'dev': dev_g, 'out': out_g}, seed, g, keep)
            RA.save_atomic(fd, **zz['dev'], part13_hash=h)
            RA.save_atomic(fo, **zz['out'], part13_hash=h)
            print('%s seed %d group %d done [%.0fs] (outcomes saved, not printed)' % (direction, seed, g, time.time() - t0), flush=True)
    print('MCA_DONE CF', direction, flush=True)


if __name__ == '__main__':
    main()
