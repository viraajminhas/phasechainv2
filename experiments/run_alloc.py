"""Part 10: does executed blame tell you which step to improve? (decoupled PhaseChain, real annotation upgrades)

Decoupled PhaseChain: a segmenter S (frame tagger, inside/start channels; pv3.lseg joint=False) trained on a
cluster-level subset A of the training pool, and a labeller L (frame tagger with the finding channel; joint=True,
only its finding channel is used) trained on an independent cluster-level subset B. Units come from S, unit findings
from L (mean frame log-prob over the unit), the record label is composed by a logistic regression on per-class max
unit probability fitted on the pipeline's CROSS-FITTED presence on the training pool (5 cluster folds, as Part 6).
Record labels of all training recordings are used by the composer in every state (cheap labels); only the step
annotations vary. Grid: a, b in FRACS (nested subsets per seed and outer fold; A and B drawn independently).

Per state (a, b) and evaluation recording the files store: the composed prediction and class probabilities (v00/p00)
and the three executed substitutions with the composer as consumer (v10/p10 segmentation fixed: annotated units with
L's labels; v01/p01 labelling fixed: S's units with annotated labels; v11/p11 annotated presence); the same four with
the annotation rule as consumer (o00..o11, Part 8); per-recording local-error counts (S: one-to-one IoU >= 0.5
matches, predicted and annotated unit counts; L: correct / valid annotated units); for the commensurable local rules,
which annotated units S reaches (ann_reached, ann_match) and L's label on the S unit that reaches each annotated unit
(lab_on_reached, -1 if unreached), with the annotated findings (find_gold, find_valid).

Modes
  python run_alloc.py <ds> <seed> [...]                 REHEARSAL (development): evaluation on VALIDATION only,
                                                        writes {ROOT}/alloc/rehearsal/alloc_{ds}_seed{s}.npz
  PV3_TEST=1 python run_alloc.py cf <ds> <seed> [...]   CROSS-FIT (frozen Part 10): outer groups g = md5 of the
        patient (sprsound: FIT + the 2022 intra-patient test rows) or cluster (hflung: FIT only) mod G_OUT; for each g
        the grid is trained on FIT minus g, decisions are read on DEV_g (VAL minus g) and outcomes on OUT_g
        (FIT rows of group g plus the intra-patient TEST rows of group g whose patient is not a VALIDATION patient). Writes {ROOT}/alloc/cf/alloc_cf_{ds}_s{seed}_g{g}_dev.npz
        and ..._out.npz (the scorer reads the _dev files first and hashes its decisions before any _out file).
  PV3_TEST=1 python run_alloc.py hftest <seed> [...]    S7 (disclosed re-use of the Part-8 HF_Lung test): grid on
        the full FIT, decisions on VAL, outcomes on TEST. Writes {ROOT}/alloc/hftest/alloc_hft_s{seed}_{dev,out}.npz
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import hashlib
import math
import os
import sys
import time

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pv3.data import Data, ROOT, FIT, VAL, TEST, IGN    # noqa: E402
from pv3 import lseg as L                               # noqa: E402
from part10_common import patient_folds                  # noqa: E402
import part10_common as RC                               # noqa: E402
import hf_common as H                                   # noqa: E402

FRACS = (0.0625, 0.125, 0.25, 0.5, 1.0)
N_FOLDS = 5                 # inner folds (composer cross-fitting)
G_OUT = 5                   # outer groups (cross-fit mode)
SUB_SEED_S, SUB_SEED_L = 7001, 8001       # subset streams (independent for the two steps)
IOU_MATCH = 0.5
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
from part10_gate import part10_hash, freeze_gate as _gate   # noqa: E402
CONSTANTS = os.path.join(ROOT, 'alloc', 'part10_constants.json')


def outer_group(key, salt='part10outer'):
    return int(hashlib.md5(('%s_%d' % (salt, int(key))).encode()).hexdigest(), 16) % G_OUT


def load(ds, mode):
    """rehearsal: the Part-6/8 datasets. cf: sprsound_intra (2022 train rows verbatim + intra-patient test rows, built
    by build_spr_intra.py after the freeze) or hflung (train folder only). hftest: hflung_test (Part 8 build)."""
    if ds in ('hflung', 'hflung_test'):
        return H.load(ds)
    if mode == 'rehearsal':
        return Data(ds, 'audioset')
    import pv3.data as D
    D.DS[ds + '_intra'] = dict(D.DS[ds])
    repo = D.REPO
    try:
        D.REPO = os.path.join(ROOT, 'intra')
        return Data(ds + '_intra', 'audioset')
    finally:
        D.REPO = repo


def outer_splits(data, ds, g):
    """Outer fold g of the cross-fit: FIT_g (training), DEV_g (decisions), OUT_g (outcomes), as positions in data.
    SPRSound: groups by patient over all rows; DEV_g = VAL rows of patients outside g; OUT_g = FIT rows of g plus the
    intra-patient TEST rows of g whose patient is not a VALIDATION patient. HF_Lung (train folder): groups by cluster;
    DEV_g = all VAL rows (VAL clusters are disjoint from FIT); OUT_g = FIT rows of g."""
    grp = np.array([outer_group(p) for p in data.patient])
    fit_all, val_all, te = data.idx(FIT), data.idx(VAL), data.idx(TEST)
    fit_g = fit_all[grp[fit_all] != g]
    if ds == 'sprsound':
        dev_g = val_all[grp[val_all] != g]
        te_keep = te[~np.isin(data.patient[te], data.patient[val_all])]
        out_g = np.concatenate([fit_all[grp[fit_all] == g], te_keep[grp[te_keep] == g]])
    else:
        assert len(te) == 0, 'the HF_Lung cross-fit uses the train folder only'
        dev_g = val_all
        out_g = fit_all[grp[fit_all] == g]
    pf, pd, po = (set(data.patient[x].tolist()) for x in (fit_g, dev_g, out_g))
    assert not (pf & po) and not (pd & po), 'outer split is not patient/cluster-disjoint'
    assert not np.isin(out_g, val_all).any(), 'a VALIDATION row is an outcome'
    return fit_g, dev_g, out_g


def nested_subsets(clusters, stream):
    """{frac: sorted array of positions} with A_1/16 c ... c A_1 (cluster level)."""
    uniq = np.array(sorted(set(clusters.tolist())))
    rng = np.random.default_rng(stream)
    rng.shuffle(uniq)
    out = {}
    for f in FRACS:
        keep = set(uniq[:max(1, math.ceil(f * len(uniq)))].tolist())
        out[f] = np.array([i for i, c in enumerate(clusters) if c in keep])
    return out


@torch.no_grad()
def match_units(s, e, m, gs, ge, gm):
    """greedy one-to-one matching at IoU >= IOU_MATCH. Returns per recording: hits, n_pred, n_ann, and
    ann_match [n, G] = index of the predicted unit matched to each annotated unit (-1 if none)."""
    inter = (torch.minimum(ge[:, None, :], e[:, :, None]) - torch.maximum(gs[:, None, :], s[:, :, None])).clamp(min=0)
    union = (ge - gs)[:, None, :] + (e - s)[:, :, None] - inter
    iou = torch.where(m[:, :, None] & gm[:, None, :], inter / union.clamp(min=1e-6), torch.zeros_like(inter)).cpu().numpy()
    n, P, G = iou.shape
    hits = np.zeros(n, np.int64)
    amatch = np.full((n, G), -1, np.int64)
    for b in range(n):
        M = iou[b].copy()
        while True:
            k = np.unravel_index(np.argmax(M), M.shape)
            if M[k] < IOU_MATCH:
                break
            hits[b] += 1
            amatch[b, k[1]] = k[0]
            M[k[0], :] = 0; M[:, k[1]] = 0
    return hits, m.sum(1).cpu().numpy(), gm.sum(1).cpu().numpy(), amatch


def crossfit_models(data, fit, folds, sub, seed, joint, salt):
    """For each fraction: cross-fitted outputs on the training pool (held-out inner fold, model trained on
    fold-train n subset) and the final model trained on the whole subset. {frac: (fit_out [n_fit,T,c] CPU, model)}."""
    out = {}
    pos = {f: set(v.tolist()) for f, v in sub.items()}
    for f in FRACS:
        cf = []
        for k in range(N_FOLDS):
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


def combine(seg_probs, lab_probs):
    """[n,T,2] inside/start from S + [n,T,K] finding log-probs from L -> the [n,T,2+K] layout lseg expects."""
    return torch.cat([seg_probs[..., :2], lab_probs[..., 2:]], -1)


def gold_labels_on(data, it, s, e, m):
    """[n,P] annotated finding of the best-matching annotated unit (IoU >= 0.5) for each predicted unit, else 0
    (none); identical to run_hf.gold_labels_on (Part 8)."""
    gs, ge, gm = data.gt_s[it], data.gt_e[it], data.gt_m[it]
    inter = (torch.minimum(ge[:, None, :], e[:, :, None]) - torch.maximum(gs[:, None, :], s[:, :, None])).clamp(min=0)
    union = (ge - gs)[:, None, :] + (e - s)[:, :, None] - inter
    iou = torch.where(gm[:, None, :] & m[:, :, None], inter / union.clamp(min=1e-6), torch.zeros_like(inter))
    best, j = iou.max(-1)
    lab = torch.gather(data.find[it], 1, j).clamp(min=0)
    return torch.where((best >= 0.5) & m, lab, torch.zeros_like(lab))


def presence_from_labels(lab, m, K):
    return (torch.nn.functional.one_hot(lab.clamp(min=0), K).float() * m[..., None].float()).sum(1).clamp(max=1).cpu().numpy()


def train_grid(data, fit, seed, g=0):
    """All S and L models of the grid on the training pool `fit` and every state's composer."""
    K = data.cfg['n_find']
    diag = data.diag.cpu().numpy()
    fit_d_mask = diag[fit] != IGN
    clusters = data.patient[fit]
    folds = patient_folds(clusters, N_FOLDS, seed + 1000 * g)
    subA = nested_subsets(clusters, SUB_SEED_S + seed + 100 * g)
    subB = nested_subsets(clusters, SUB_SEED_L + seed + 100 * g)
    salt = 10000 * g
    S = crossfit_models(data, fit, folds, subA, seed, joint=False, salt=salt + 10)
    Lm = crossfit_models(data, fit, folds, subB, seed, joint=True, salt=salt + 50)
    dec_fit = {a: L.decode(S[a][0].to(data.dev), data) for a in FRACS}
    lrs = {}
    for ia, a in enumerate(FRACS):
        for ib, b in enumerate(FRACS):
            MP = RC.unit_presence(combine(S[a][0].to(data.dev), Lm[b][0].to(data.dev)), *dec_fit[a], K)[0]
            lrs[ia, ib] = LogisticRegression(C=RC.LR_C, max_iter=5000).fit(MP[fit_d_mask], diag[fit[fit_d_mask]])
    P_ann = RC.annotated_presence(data)
    fd = fit[fit_d_mask]
    onto = DecisionTreeClassifier(random_state=0).fit(P_ann[fd], diag[fd])
    return dict(S={f: S[f][1] for f in FRACS}, L={f: Lm[f][1] for f in FRACS}, lrs=lrs, onto=onto, P_ann=P_ann,
                const=int(np.bincount(diag[fd]).argmax()),
                n_train_S=np.array([len(subA[f]) for f in FRACS]), n_train_L=np.array([len(subB[f]) for f in FRACS]))


@torch.no_grad()
def eval_grid(data, grid, ev):
    K = data.cfg['n_find']
    C = data.cfg['n_diag']
    it = torch.as_tensor(ev, device=data.dev)
    diag = data.diag.cpu().numpy()
    onto, P_ann = grid['onto'], grid['P_ann']
    gs, ge, gm = data.gt_s[it], data.gt_e[it], data.gt_m[it]
    fv = data.find_valid[it]
    nS, n, G = len(FRACS), len(ev), gm.shape[1]
    z = dict(idx=ev, rid=np.array([data.ids[i] for i in ev]), patient=np.asarray(data.patient[ev]), y=diag[ev],
             split=np.asarray(data.split[ev]), const=grid['const'], fracs=np.array(FRACS), n_train_S=grid['n_train_S'], n_train_L=grid['n_train_L'],
             has_find=fv.any(1).cpu().numpy(), find_gold=data.find[it].cpu().numpy(), find_valid=fv.cpu().numpy())
    for k in ('v00', 'v10', 'v01', 'v11', 'o00', 'o10', 'o01', 'o11'):
        z[k] = np.zeros((nS, nS, n), np.int64)
    for k in ('p00', 'p10', 'p01', 'p11'):
        z[k] = np.zeros((nS, nS, n, C), np.float32)
    for k in ('seg_hits', 'seg_npred', 'seg_nann', 'lab_correct', 'lab_valid'):
        z[k] = np.zeros((nS, n), np.int64)
    z['lab_pred_ann'] = np.zeros((nS, n, G), np.int64)
    z['ann_match'] = np.full((nS, n, G), -1, np.int64)
    z['lab_on_reached'] = np.full((nS, nS, n, G), -1, np.int8)
    S_ev = {f: L.predict_probs(grid['S'][f], data, ev) for f in FRACS}
    L_ev = {f: L.predict_probs(grid['L'][f], data, ev) for f in FRACS}
    dec = {}
    for ia, a in enumerate(FRACS):
        s, e, m = L.decode(S_ev[a], data)
        dec[a] = (s, e, m)
        h, npred, nann, am = match_units(s, e, m, gs, ge, gm)
        z['seg_hits'][ia], z['seg_npred'][ia], z['seg_nann'][ia], z['ann_match'][ia] = h, npred, nann, am
    for ib, b in enumerate(FRACS):
        pred = L.unit_logits(L_ev[b], gs, ge, gm, K).argmax(-1)
        ok = (pred == data.find[it]) & fv
        z['lab_correct'][ib] = ok.sum(1).cpu().numpy(); z['lab_valid'][ib] = fv.sum(1).cpu().numpy()
        z['lab_pred_ann'][ib] = torch.where(fv, pred, torch.full_like(pred, IGN)).cpu().numpy()
    lab_gold = {a: gold_labels_on(data, it, *dec[a]) for a in FRACS}
    for ia, a in enumerate(FRACS):
        s, e, m = dec[a]
        am = z['ann_match'][ia]
        for ib, b in enumerate(FRACS):
            lr = grid['lrs'][ia, ib]
            pr = combine(S_ev[a], L_ev[b])
            mp, ul = RC.unit_presence(pr, s, e, m, K)
            mp_g, ul_g = RC.unit_presence(pr, gs, ge, gm, K)
            pres_gold_lab = presence_from_labels(lab_gold[a], m, K)
            for key, X in (('00', mp), ('10', mp_g), ('01', pres_gold_lab), ('11', P_ann[ev])):
                z['v' + key][ia, ib] = lr.predict(X)
                z['p' + key][ia, ib][:, lr.classes_] = lr.predict_proba(X)
            z['o00'][ia, ib] = onto.predict(presence_from_labels(ul.argmax(-1), m, K))
            z['o10'][ia, ib] = onto.predict(presence_from_labels(ul_g.argmax(-1), gm, K))
            z['o01'][ia, ib] = onto.predict(pres_gold_lab)
            z['o11'][ia, ib] = onto.predict(P_ann[ev])
            lab_u = ul.argmax(-1).cpu().numpy()                                  # L's label on each S unit
            z['lab_on_reached'][ia, ib] = np.where(am >= 0, np.take_along_axis(lab_u, np.clip(am, 0, None), 1), -1)
    return z


def summary_lines(z, ds, seed, tag):
    y = z['y']; hd = y != IGN
    acc = lambda p: (p[hd] == y[hd]).mean()
    nS = len(FRACS)
    grid = np.array([[acc(z['v00'][i, j]) for j in range(nS)] for i in range(nS)])
    out = ['%s seed %d %s: composed record-label accuracy, rows = segmenter fraction, cols = labeller fraction:' % (ds, seed, tag)]
    for i, a in enumerate(FRACS):
        sf1 = 2 * z['seg_hits'][i].sum() / max(1, z['seg_npred'][i].sum() + z['seg_nann'][i].sum())
        lacc = z['lab_correct'][i].sum() / max(1, z['lab_valid'][i].sum())
        out.append('   a=%.4f  %s   | seg F1 %.3f | lab acc (b=%.4f) %.3f' % (a, ' '.join('%.3f' % v for v in grid[i]), sf1, a, lacc))
    return '\n'.join(out)


def freeze_gate():
    """Test modes run only after the Part-10 freeze (part10_gate.freeze_gate); returns the frozen constants."""
    return _gate(CONSTANTS)


def save_atomic(path, **arrays):
    tmp = path + '.tmp'
    with open(tmp, 'wb') as fh:
        np.savez_compressed(fh, **arrays)
    os.replace(tmp, path)


def complete(path):
    """a saved file counts as done only if it loads and carries the current hash."""
    try:
        z = np.load(path)
        return str(z['part10_hash']) == part10_hash() and 'v00' in z.files
    except Exception:   # noqa: BLE001
        return False


def start_marker(out_dir, name, seeds, crashfix):
    """one marker per run: a second launch is refused unless it is a logged crash fix (which runs only missing files)."""
    mk = os.path.join(out_dir, 'STARTED_%s' % name)
    if os.path.exists(mk) and not crashfix:
        raise SystemExit('refused: %s exists (this run was already started; use PV3_CRASHFIX=1 for a logged crash fix)' % mk)
    open(mk, 'a').write('%s seeds %s hash %s crashfix %s\n' % (time.strftime('%Y-%m-%d %H:%M:%S'), seeds, part10_hash(), crashfix))


def check_fit_identity(data, ref_name):
    """The FIT/VAL rows of the test-mode dataset must equal the development dataset's, row for row."""
    ref = load(ref_name, 'rehearsal') if ref_name != 'hflung' else H.load('hflung')
    a = [i for i in range(data.N) if data.split[i] != TEST]
    b = [i for i in range(ref.N) if ref.split[i] != TEST]
    assert [data.ids[i] for i in a] == [ref.ids[i] for i in b], 'FIT/VAL ids differ from the development dataset'
    assert (data.split[a] == ref.split[b]).all(), 'FIT/VAL split differs'
    k = np.linspace(0, len(a) - 1, 64).astype(int)
    assert torch.equal(data.F[torch.as_tensor(np.array(a)[k])], ref.F[torch.as_tensor(np.array(b)[k])].to(data.F.device)), 'features differ'
    del ref
    print('FIT/VAL identity with %s: OK (%d rows)' % (ref_name, len(a)), flush=True)


def main():
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    args = sys.argv[1:]
    mode = args[0] if args[0] in ('cf', 'hftest') else 'rehearsal'
    if mode == 'rehearsal':
        if os.environ.get('PV3_TEST') == '1':
            raise SystemExit('rehearsal mode never reads test rows; unset PV3_TEST')
        ds, seeds = args[0], [int(x) for x in args[1:]]
        out_dir = os.path.join(ROOT, 'alloc', 'rehearsal'); os.makedirs(out_dir, exist_ok=True)
        data = load(ds, mode)
        fit, ev = data.idx(FIT), data.idx(VAL)
        print('%s REHEARSAL: fit %d (%d clusters), eval VAL %d (%d clusters)' % (
            ds, len(fit), len(set(data.patient[fit].tolist())), len(ev), len(set(data.patient[ev].tolist()))), flush=True)
        for seed in seeds:
            t0 = time.time()
            grid = train_grid(data, fit, seed)
            z = eval_grid(data, grid, ev)
            np.savez_compressed(os.path.join(out_dir, f'alloc_{ds}_seed{seed}.npz'), **z)
            print(summary_lines(z, ds, seed, '[%.0fs] VALIDATION' % (time.time() - t0)), flush=True)
        print('ALLOC_DONE', ds, 'REHEARSAL', flush=True)
        return
    if os.environ.get('PV3_TEST') != '1':
        raise SystemExit('%s mode requires PV3_TEST=1 (and the Part-10 freeze)' % mode)
    CONST = freeze_gate()
    crashfix = os.environ.get('PV3_CRASHFIX') == '1'
    if mode == 'hftest':
        seeds = [int(x) for x in args[1:]]
        assert seeds == CONST['run_seeds']['hftest'], 'seeds differ from the frozen list %s' % CONST['run_seeds']['hftest']
        out_dir = os.path.join(ROOT, 'alloc', 'hftest'); os.makedirs(out_dir, exist_ok=True)
        start_marker(out_dir, 'hftest', seeds, crashfix)
        data = load('hflung_test', mode)
        check_fit_identity(data, 'hflung')
        for seed in seeds:
            fo = os.path.join(out_dir, f'alloc_hft_s{seed}_out.npz')
            if os.path.exists(fo):
                if crashfix and complete(fo) and complete(fo.replace('_out.npz', '_dev.npz')):
                    continue
                if not crashfix:
                    raise SystemExit('refused: %s exists (outcomes are read once)' % fo)
            t0 = time.time()
            grid = train_grid(data, data.idx(FIT), seed)
            zd = eval_grid(data, grid, data.idx(VAL))
            save_atomic(os.path.join(out_dir, f'alloc_hft_s{seed}_dev.npz'), **zd, part10_hash=part10_hash())
            zo = eval_grid(data, grid, data.idx(TEST))
            save_atomic(fo, **zo, part10_hash=part10_hash())
            print('hftest seed %d done [%.0fs] (outcomes saved, not printed)' % (seed, time.time() - t0), flush=True)
        print('ALLOC_DONE HFTEST', flush=True)
        return
    ds, seeds = args[1], [int(x) for x in args[2:]]
    assert seeds == CONST['run_seeds']['cf_' + ds], 'seeds differ from the frozen list %s' % CONST['run_seeds']['cf_' + ds]
    out_dir = os.path.join(ROOT, 'alloc', 'cf'); os.makedirs(out_dir, exist_ok=True)
    start_marker(out_dir, 'cf_' + ds, seeds, crashfix)
    data = load(ds, mode)
    if ds == 'sprsound':
        check_fit_identity(data, 'sprsound')
    splits = {g: outer_splits(data, ds, g) for g in range(G_OUT)}
    n_te = len(data.idx(TEST))
    for g, (fg, dg, og) in splits.items():
        print('outer group %d: FIT_g %d, DEV_g %d, OUT_g %d (of which intra-patient TEST %d)' % (
            g, len(fg), len(dg), len(og), int(np.isin(og, data.idx(TEST)).sum())), flush=True)
    if ds == 'sprsound':
        n_out_te = sum(int(np.isin(og, data.idx(TEST)).sum()) for _, _, og in splits.values())
        print('intra-patient TEST rows %d; outcomes %d; excluded as VALIDATION patients %d' % (n_te, n_out_te, n_te - n_out_te), flush=True)
    for seed in seeds:
        for g in range(G_OUT):
            fo = os.path.join(out_dir, f'alloc_cf_{ds}_s{seed}_g{g}_out.npz')
            if os.path.exists(fo):
                if crashfix and complete(fo) and complete(fo.replace('_out.npz', '_dev.npz')):
                    continue                                    # logged crash fix: only missing (seed, group) files run
                if not crashfix:
                    raise SystemExit('refused: %s exists (outcomes are read once)' % fo)
            t0 = time.time()
            fit_g, dev_g, out_g = splits[g]
            grid = train_grid(data, fit_g, seed, g)
            zd = eval_grid(data, grid, dev_g)
            save_atomic(os.path.join(out_dir, f'alloc_cf_{ds}_s{seed}_g{g}_dev.npz'), **zd, part10_hash=part10_hash())
            zo = eval_grid(data, grid, out_g)
            save_atomic(fo, **zo, part10_hash=part10_hash())
            print('%s seed %d group %d done [%.0fs] (outcomes saved, not printed)' % (ds, seed, g, time.time() - t0), flush=True)
    print('ALLOC_DONE CF', ds, flush=True)


if __name__ == '__main__':
    main()
