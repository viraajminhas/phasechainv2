"""Part 10B (DRAFT, development): listen-again triage. Which 2 seconds of a recording should a clinician re-listen to?

PhaseChain as in Part 6 (joint frame tagger trained on FIT with the run seed; composer = logistic regression on
cross-fitted presence). For each evaluation recording, candidate windows of WIN seconds start every HOP seconds.
A RE-LISTEN of window w is simulated with the annotations: every predicted unit overlapping w is removed and every
annotated unit overlapping w (valid finding label) is added with its annotated finding as a one-hot presence; the
composed record label is recomputed. Policies choose ONE window per recording (budget WIN seconds) without labels:
  voi   expected consequence: Monte Carlo over the model's own posterior of what the clinician will report in w
        (each predicted or near-miss unit in w exists with its mean inside-probability and, if it exists, carries a
        finding drawn from its finding probabilities); score = probability that the composed label changes
  conf  window centred on the least-confident predicted unit (lowest max finding probability)
  abn   window with the highest abnormal frame probability (1 - p(class 0)) inside predicted units
  sal   window with the largest attention mass of the attention-pooled clip classifier (Part 9 recipe)
  rand  random candidate window
and two references: none (no re-listen) and oracle (best window, chosen WITH labels; an upper bound).

  python run_triage.py <dataset> <seed> [...]      development mode: VALIDATION, writes {ROOT}/triage/dev/
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import os
import sys
import time

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pv3.data import Data, ROOT, FIT, VAL, IGN, FPS    # noqa: E402
from pv3 import lseg as L                                    # noqa: E402
import part10_common as RC                                   # noqa: E402
import part10_common as RT                                   # noqa: E402

WIN, HOP = 2.0, 0.5
N_MC = 64
NEAR_LO = 0.25              # near-miss runs: inside-probability in [NEAR_LO, thr_inside) outside decoded units
CLIP_EPOCHS = {'sprsound': 10, 'hflung': 4}
POLICIES = ('none', 'voi', 'evsi', 'conf', 'abn', 'sal', 'rand', 'oracle')


def runs(mask, min_len):
    out, t, T = [], 0, len(mask)
    while t < T:
        if not mask[t]:
            t += 1; continue
        u = t
        while u < T and mask[u]:
            u += 1
        if u - t >= min_len:
            out.append((t, u))
        t = u
    return out


def overl(s, e, t0, t1):
    return (e > t0) & (s < t1)


def crossfit_presence(data, fit, seed, K):
    """run_compose.crossfit_presence with an explicit training pool (identical when fit = FIT): 5 patient folds of
    `fit`, tagger seed seed*10+k, presence of the held-out fold."""
    folds = RC.patient_folds(data.patient[fit], RC.N_FOLDS, seed)
    MP = np.zeros((data.N, K))
    for k in range(RC.N_FOLDS):
        tag = L.train_tagger(data, fit[folds != k], seed * 10 + k, joint=True)
        ho = fit[folds == k]
        probs = L.predict_probs(tag, data, ho)
        s, e, m = L.decode(probs, data)
        MP[ho] = RC.unit_presence(probs, s, e, m, K)[0]
    return MP


def triage_one(data, ds, fit, ev, seed, tseed):
    """PhaseChain trained on `fit` (tagger seed tseed; composer on cross-fitted presence; clip classifier), then
    every policy's chosen window and the record label after the simulated re-listen, on records `ev`."""
    K = data.cfg['n_find']
    it = torch.as_tensor(ev, device=data.dev)
    diag = data.diag.cpu().numpy()
    fit_d = fit[diag[fit] != IGN]
    y = diag[ev]
    gs, ge, gm = data.gt_s[it].cpu().numpy(), data.gt_e[it].cpu().numpy(), data.gt_m[it].cpu().numpy()
    gf, gv = data.find[it].cpu().numpy(), data.find_valid[it].cpu().numpy()
    min_len = max(1, int(round(L.LS['min_dur'] * FPS)))
    rng = np.random.default_rng(seed)
    tag = L.train_tagger(data, fit, tseed, joint=True)
    MP = crossfit_presence(data, fit, tseed, K)
    lr = LogisticRegression(C=RC.LR_C, max_iter=5000).fit(MP[fit_d], diag[fit_d])
    clip, _ = RT.train_clip(data, fit, tseed, CLIP_EPOCHS[ds])
    probs = L.predict_probs(tag, data, ev)
    s, e, m = L.decode(probs, data)
    ul = L.unit_logits(probs, s, e, m, K)
    up = torch.softmax(ul, -1).cpu().numpy()
    s, e, m = s.cpu().numpy(), e.cpu().numpy(), m.cpu().numpy()
    pin = probs[..., 0].cpu().numpy()
    pf = probs[..., 2:2 + K].exp().cpu().numpy()                       # frame finding probabilities
    with torch.no_grad():
        h = clip.inp(data.F[it].float()); att = torch.softmax(clip.att(h).squeeze(-1), 1).cpu().numpy()
    T = pin.shape[1]
    n = len(ev)
    W = int(round(WIN * FPS))
    starts = np.arange(0, T - W + 1, int(round(HOP * FPS)))
    pred = {p: np.zeros(n, np.int64) for p in POLICIES}
    win = {p: np.full(n, -1, np.int64) for p in POLICIES}
    voi_all = np.zeros((n, len(starts)), np.float32)
    evsi_all = np.zeros((n, len(starts)), np.float32)
    for r in range(n):
        mu = m[r]; S_, E_ = s[r][mu], e[r][mu]; UP = up[r][mu]                      # predicted units
        Q = np.array([pin[r, int(a * FPS):max(int(a * FPS) + 1, int(b * FPS))].mean() for a, b in zip(S_, E_)])
        covered = np.zeros(T, bool)
        for a, b in zip(S_, E_):
            covered[int(a * FPS):max(int(a * FPS) + 1, int(b * FPS))] = True
        near = runs((pin[r] >= NEAR_LO) & (pin[r] < L.LS['thr_inside']) & ~covered, min_len)
        NS = np.array([a / FPS for a, _ in near]); NE = np.array([b / FPS for _, b in near])
        NQ = np.array([pin[r, a:b].mean() for a, b in near]); NP = np.array([pf[r, a:b].mean(0) for a, b in near]).reshape(-1, K)
        base = UP.max(0) if len(UP) else np.zeros(K)
        p_now = lr.predict(base[None])[0]
        gmask = gm[r] & gv[r]
        GS, GE, GF = gs[r][gmask], ge[r][gmask], gf[r][gmask]
        act = np.flatnonzero(pin[r] > 0.1)
        span = (act.min() / FPS, act.max() / FPS) if len(act) else (0.0, T / FPS)
        cand = [k for k, a in enumerate(starts) if overl(a / FPS, (a + W) / FPS, span[0], span[1] + 1e-6)] or list(range(len(starts)))
        outcome = np.zeros(len(starts), np.int64)
        for k, a in enumerate(starts):
            t0, t1 = a / FPS, (a + W) / FPS
            keep = ~overl(S_, E_, t0, t1)
            pres = UP[keep].max(0) if keep.any() else np.zeros(K)
            add = overl(GS, GE, t0, t1)
            if add.any():
                pres = np.maximum(pres, np.bincount(GF[add], minlength=K).clip(max=1).astype(float))
            outcome[k] = lr.predict(pres[None])[0]
            # posterior Monte Carlo of what the clinician reports in w
            inU = ~keep; inN = overl(NS, NE, t0, t1) if len(NS) else np.zeros(0, bool)
            if not inU.any() and not inN.any():
                continue
            qs = np.concatenate([Q[inU], NQ[inN]]); ps = np.concatenate([UP[inU], NP[inN]])
            ps = ps / ps.sum(1, keepdims=True)
            exist = rng.random((N_MC, len(qs))) < qs[None]
            lab = np.array([rng.choice(K, N_MC, p=pp) for pp in ps]).T          # [N_MC, u]
            X = np.repeat((UP[keep].max(0) if keep.any() else np.zeros(K))[None], N_MC, 0)
            oh = np.zeros((N_MC, K))
            for j in range(len(qs)):
                oh[np.arange(N_MC), lab[:, j]] = np.maximum(oh[np.arange(N_MC), lab[:, j]], exist[:, j])
            X = np.maximum(X, oh)
            PX = lr.predict_proba(X)
            voi_all[r, k] = (lr.classes_[PX.argmax(1)] != p_now).mean()
            evsi_all[r, k] = PX.max(1).mean() - PX.mean(0).max()     # EVSI for 0-1 loss under the model's predictive
        pred['none'][r] = p_now
        ck = np.array(cand)
        choice = {'voi': ck[np.argmax(voi_all[r, ck])], 'evsi': ck[np.argmax(evsi_all[r, ck])]}
        if len(UP):
            u = np.argmin(UP.max(1)); c = (S_[u] + E_[u]) / 2
            choice['conf'] = ck[np.argmin(np.abs(starts[ck] / FPS + WIN / 2 - c))]
            ab = np.zeros(T)
            for a, b in zip(S_, E_):
                sl = slice(int(a * FPS), max(int(a * FPS) + 1, int(b * FPS))); ab[sl] = 1 - pf[r, sl, 0]
            choice['abn'] = ck[np.argmax([ab[a:a + W].max() for a in starts[ck]])]
        else:
            choice['conf'] = choice['abn'] = ck[0]
        choice['sal'] = ck[np.argmax([att[r, a:a + W].sum() for a in starts[ck]])]
        choice['rand'] = ck[rng.integers(len(ck))]
        okk = outcome[ck] == y[r]
        choice['oracle'] = ck[np.argmax(okk)] if y[r] != IGN else ck[0]
        for p, k in choice.items():
            pred[p][r], win[p][r] = outcome[k], k
    z = dict(idx=ev, rid=np.array([data.ids[i] for i in ev]), patient=np.asarray(data.patient[ev]), y=y, starts=starts,
             voi=voi_all, evsi=evsi_all, **{'pred_' + p: v for p, v in pred.items()}, **{'win_' + p: v for p, v in win.items()})
    return z


def done_ok(path, h):
    try:
        z = np.load(path)
        return str(z['part10_hash']) == h and 'pred_evsi' in z.files
    except Exception:   # noqa: BLE001
        return False


def main():
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    args = sys.argv[1:]
    if args[0] != 'cf':
        if os.environ.get('PV3_TEST') == '1':
            raise SystemExit('rehearsal mode never reads test rows; unset PV3_TEST')
        ds, seeds = args[0], [int(x) for x in args[1:]]
        out_dir = os.path.join(ROOT, 'triage', 'rehearsal'); os.makedirs(out_dir, exist_ok=True)
        data = Data(ds, 'audioset')
        fit, ev = data.idx(FIT), data.idx(VAL)
        for seed in seeds:
            t0 = time.time()
            z = triage_one(data, ds, fit, ev, seed, seed)            # tseed = seed: the Part-6 models
            np.savez_compressed(os.path.join(out_dir, f'triage_{ds}_seed{seed}.npz'), **z)
            hd = z['y'] != IGN
            print('%s seed %d [%.0fs] VALIDATION accuracy after one %.0f-s re-listen: %s' % (
                ds, seed, time.time() - t0, WIN, ' | '.join('%s %.3f' % (p, (z['pred_' + p][hd] == z['y'][hd]).mean()) for p in POLICIES)), flush=True)
        print('TRIAGE_DONE', ds, 'REHEARSAL', flush=True)
        return
    if os.environ.get('PV3_TEST') != '1':
        raise SystemExit('cf mode requires PV3_TEST=1 (and the Part-10 freeze)')
    import run_alloc as RA
    CONST = RA.freeze_gate()
    crashfix = os.environ.get('PV3_CRASHFIX') == '1'
    ds, seeds = args[1], [int(x) for x in args[2:]]
    assert ds == 'sprsound', 'triage is scored on the SPRSound arena only'
    assert seeds == CONST['run_seeds']['triage'], 'seeds differ from the frozen list %s' % CONST['run_seeds']['triage']
    out_dir = os.path.join(ROOT, 'triage', 'cf'); os.makedirs(out_dir, exist_ok=True)
    RA.start_marker(out_dir, 'triage_cf', seeds, crashfix)
    data = RA.load(ds, 'cf')
    RA.check_fit_identity(data, 'sprsound')
    splits = {g: RA.outer_splits(data, ds, g) for g in range(RA.G_OUT)}     # same folds as the allocation cross-fit
    for seed in seeds:
        for g in range(RA.G_OUT):
            fo = os.path.join(out_dir, f'triage_cf_{ds}_s{seed}_g{g}.npz')
            if os.path.exists(fo):
                if crashfix and done_ok(fo, RA.part10_hash()):
                    continue
                if not crashfix:
                    raise SystemExit('refused: %s exists (outcomes are read once)' % fo)
            t0 = time.time()
            fit_g, _, out_g = splits[g]
            z = triage_one(data, ds, fit_g, out_g, seed, seed + 1000 * (g + 1))
            z['split'] = np.asarray(data.split[z['idx']])
            RA.save_atomic(fo, **z, part10_hash=RA.part10_hash())
            print('triage seed %d group %d done [%.0fs] (outcomes saved, not printed)' % (seed, g, time.time() - t0), flush=True)
    print('TRIAGE_DONE CF', ds, flush=True)


if __name__ == '__main__':
    main()
