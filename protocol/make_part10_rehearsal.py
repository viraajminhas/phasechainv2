"""Part 10 rehearsal analysis (VALIDATION only): turns the rehearsal runs into the constants that the
pre-registration freezes (docs/PART10_SYNTHESIS.md, section 2.12).

  python make_part10_rehearsal.py <rehearsal_dir> <out_json> [ds ...]

Per dataset, seed and VALIDATION half h (patients split by md5('part10_%d') mod 2): decisions are read on half h,
realized gains on the other half (then the roles swap). A cell = (seed, half, decision state).
For blame against each candidate rule R and each currency, T = mean over contested-and-confident cells
(blame != R and |phi_seg - phi_lab| > m x its bootstrap SE on the decision half) of the mean per-record difference
in realized gain between the action blame chooses and the action R chooses. Two-level bootstrap (seeds, then
patients). Frozen from this: currency, m, R* (the local rule with the highest rehearsal mean realized gain), the
always-k* rule, the arena gate (>= 10 contested-and-confident cell-halves against R* at the chosen m, and
state-level stakes >= 0.005: the mean over decision states of |mean over seeds and halves of (G_seg - G_lab)|).
The currency and m maximise the rehearsal z of blame vs R* among (currency, m) pairs with >= 10 such cells.
Triage: V* = the better of {voi, evsi}; C* = the best of {conf, abn, sal} (all three are computed from the tagger or
the clip classifier); P2 enters only if V* - C* has patient-bootstrap z >= 1. Anchor: decoupled PhaseChain at full
data vs joint PhaseChain (no re-listen) on VALIDATION, same five seeds.
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import glob
import hashlib
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import part10_rules as PR       # noqa: E402

LOCAL_RULES = ('L1', 'L2', 'L3', 'L4')
OTHER_RULES = ('DRG', 'ALab', 'ASeg', 'Unif')
RUN_SEEDS = {'cf_sprsound': [42, 123, 456, 789, 1234, 2024, 7, 99, 314, 2718], 'cf_hflung': [42, 123, 456, 789, 1234],
             'hftest': [42, 123, 456, 789, 1234], 'triage': [42, 123, 456, 789, 1234]}
JOINT_SEEDS = [42, 123, 456, 789, 1234]          # Part-6/9 PhaseChain seeds, for the anchor
MS = (0.0, 1.0, 1.5)
CURS = ('acc', 'brier')
B = 2000


def half_of(patients):
    return np.array([int(hashlib.md5(('part10_%d' % p).encode()).hexdigest(), 16) % 2 for p in patients])


def load(d, ds):
    fs = sorted(glob.glob(os.path.join(d, 'alloc_%s_seed*.npz' % ds)))
    return {int(f.split('seed')[-1][:-4]): dict(np.load(f)) for f in fs}


def cells_for(Z, cur):
    """list of cells: dict(seed, half, state, dec (rule->action), blame_diff, blame_se, pat (outcome patients),
    gs, gl (per-record realized gains on the outcome half))"""
    cells = []
    for seed, z in sorted(Z.items()):
        h = half_of(z['patient'])
        for k in (0, 1):
            dec = PR.decisions(z, h == k, cur, seed=seed * 10 + k, parity=seed % 2)
            gains, ok = PR.realized(z, h != k, cur)
            pat = z['patient'][ok]
            for st, r in dec.items():
                gs, gl = gains[st]
                cells.append(dict(seed=seed, half=k, state=st, dec=r, pat=pat, gs=gs, gl=gl))
    return cells


def boot_T(cells, rule, m, rng, B=B):
    """T and its two-level bootstrap SE for blame vs rule over contested-and-confident cells."""
    use = [c for c in cells if c['dec']['blame'] != c['dec'][rule] and abs(c['dec']['blame_diff']) > m * c['dec']['blame_se']]
    if not use:
        return 0, float('nan'), float('nan'), float('nan')
    allp = np.unique(np.concatenate([c['pat'] for c in use]))
    pid = {p: i for i, p in enumerate(allp)}
    seeds = sorted({c['seed'] for c in use})
    S = np.zeros((len(use), len(allp))); N = np.zeros((len(use), len(allp)))
    for j, c in enumerate(use):
        d = (c['gs'] - c['gl']) if c['dec']['blame'] == 'seg' else (c['gl'] - c['gs'])
        ix = np.array([pid[p] for p in c['pat']])
        np.add.at(S[j], ix, d); np.add.at(N[j], ix, 1)
    cs = np.array([seeds.index(c['seed']) for c in use])
    T = np.mean(S.sum(1) / np.maximum(N.sum(1), 1))
    bs = []
    for _ in range(B):
        ws = np.bincount(rng.integers(len(seeds), size=len(seeds)), minlength=len(seeds))[cs]
        wp = np.bincount(rng.integers(len(allp), size=len(allp)), minlength=len(allp))
        num = (S * wp).sum(1); den = (N * wp).sum(1)
        v = np.where(den > 0, num / np.maximum(den, 1e-9), 0)
        if ws.sum() == 0:
            continue
        bs.append((v * ws).sum() / ws.sum())
    return len(use), float(T), float(np.std(bs)), float(np.mean(np.array(bs) <= 0))


def mean_gain(cells, rule):
    return float(np.mean([(c['gs'] if c['dec'][rule] == 'seg' else c['gl']).mean() for c in cells]))


def triage_rehearsal(tdir, rng):
    """V* = the better of {voi, evsi} by mean accuracy; C* = the best of {conf (least confident unit), abn (highest
    abnormal frame probability inside units), sal (clip attention)}; gate: V* - C* with patient-bootstrap z >= 1."""
    fs = sorted(glob.glob(os.path.join(tdir, 'triage_sprsound_seed*.npz')))
    if not fs:
        return None
    Z = [dict(np.load(f)) for f in fs]
    y = Z[0]['y']; ok = y != PR.IGN; pat = Z[0]['patient'][ok]
    acc = {p: float(np.mean([(z['pred_' + p][ok] == y[ok]).mean() for z in Z])) for p in
           ('none', 'voi', 'evsi', 'conf', 'abn', 'sal', 'rand', 'oracle')}
    V = max(('voi', 'evsi'), key=lambda p: acc[p]); Cs = max(('conf', 'abn', 'sal'), key=lambda p: acc[p])
    C = {p: np.mean([(z['pred_' + p][ok] == y[ok]) for z in Z], 0) for p in acc}
    up = np.unique(pat); idx = [np.flatnonzero(pat == u) for u in up]
    bidx = [np.concatenate([idx[i] for i in rng.integers(len(up), size=len(up))]) for _ in range(B)]
    out = dict(acc=acc, vstar=V, cstar=Cs, seeds=len(Z), n=int(ok.sum()))
    for comp in ('conf', 'sal', 'abn', 'rand'):
        dd = C[V] - C[comp]; bs = np.array([dd[i].mean() for i in bidx])
        out['vs_' + comp] = dict(T=float(dd.mean()), se=float(bs.std()), z=float(dd.mean() / max(bs.std(), 1e-9)),
                                 lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)))
    out['enters'] = bool(out['vs_' + Cs]['z'] >= 1.0)
    print('=== triage rehearsal: %d seeds, %d records; accuracy %s' % (len(Z), ok.sum(), ' '.join('%s %.3f' % kv for kv in acc.items())))
    print('   V* %s, C* %s: V*-C* %+.4f (z %.2f) -> P2 %s; V*-sal %+.4f (z %.2f); V*-abn %+.4f (z %.2f)' % (
        V, Cs, out['vs_' + Cs]['T'], out['vs_' + Cs]['z'], 'ENTERS' if out['enters'] else 'is a reading (gate failed)',
        out['vs_sal']['T'], out['vs_sal']['z'], out['vs_abn']['T'], out['vs_abn']['z']))
    return out


def anchor(d, tdir):
    acc_d, acc_j = [], []
    for s in JOINT_SEEDS:
        z = np.load(os.path.join(d, 'alloc_sprsound_seed%d.npz' % s)); ok = z['y'] != PR.IGN
        acc_d.append(float((z['v00'][-1, -1][ok] == z['y'][ok]).mean()))
        t = np.load(os.path.join(tdir, 'triage_sprsound_seed%d.npz' % s)); okt = t['y'] != PR.IGN
        acc_j.append(float((t['pred_none'][okt] == t['y'][okt]).mean()))
    a = dict(decoupled=float(np.mean(acc_d)), joint=float(np.mean(acc_j)), seeds=JOINT_SEEDS)
    a['met'] = bool(abs(a['decoupled'] - a['joint']) <= 0.02)
    print('=== anchor (VALIDATION, seeds %s): decoupled %.3f vs joint %.3f -> %s' % (
        JOINT_SEEDS, a['decoupled'], a['joint'], 'met' if a['met'] else 'NOT met'))
    return a


def main():
    d, out_json = sys.argv[1], sys.argv[2]
    tdir = None
    if '--triage' in sys.argv:
        k = sys.argv.index('--triage'); tdir = sys.argv[k + 1]; del sys.argv[k:k + 2]
    dss = sys.argv[3:] or ['sprsound', 'hflung']
    rng = np.random.default_rng(10)
    res = {}
    for ds in dss:
        Z = load(d, ds)
        if not Z:
            continue
        has_l23 = 'ann_match' in next(iter(Z.values()))
        rules_local = LOCAL_RULES if has_l23 else ('L1', 'L4')
        print('=== %s: %d seeds (%s)' % (ds, len(Z), 'with L2/L3' if has_l23 else 'L2/L3 fields missing'))
        R = {}
        for cur in CURS:
            cells = cells_for(Z, cur)
            mg = {r: mean_gain(cells, r) for r in ('blame',) + rules_local + OTHER_RULES}
            best = max(mg[r] for r in ('ALab', 'ASeg'))
            hind = float(np.mean([max(c['gs'].mean(), c['gl'].mean()) for c in cells]))
            rstar = max(rules_local, key=lambda r: mg[r])
            kstar = max(('ALab', 'ASeg'), key=lambda r: mg[r])
            print(' currency %s: %d cells; mean realized gain per rule: %s | hindsight best %+.4f' % (
                cur, len(cells), ' '.join('%s %+.4f' % (r, v) for r, v in mg.items()), hind))
            print('   R* = %s, always-k* = %s; share of cells where blame says lab: %.2f' % (
                rstar, kstar, np.mean([c['dec']['blame'] == 'lab' for c in cells])))
            tab = {}
            for rule in rules_local + OTHER_RULES:
                for m in MS:
                    n, T, se, p = boot_T(cells, rule, m, rng)
                    tab[rule, m] = (n, T, se, p)
                    print('   blame vs %-4s m=%.1f: cells %3d  T %+.4f  se %.4f  z %+.2f  p(T<=0) %.3f' % (
                        rule, m, n, T, se, T / se if se and se == se and se > 0 else float('nan'), p))
            by_state = {}
            for c in cells:
                by_state.setdefault(c['state'], []).append(c['gs'].mean() - c['gl'].mean())
            stakes = float(np.mean([abs(np.mean(v)) for v in by_state.values()]))
            # attainability: realized gain / first-order oracle jump, averaged over decision states and seeds
            att = {'seg': [], 'lab': []}
            for seed, z in Z.items():
                h = half_of(z['patient'])
                for k in (0, 1):
                    Os, Ol = PR.oracle_jumps(z, h != k, cur)
                    g, _ = PR.realized(z, h != k, cur)
                    for (ia, ib), (gs, gl) in g.items():
                        att['seg'].append((gs.mean(), Os[ia, ib])); att['lab'].append((gl.mean(), Ol[ia, ib]))
            A = {k: (float(np.mean([a for a, _ in v]) / np.mean([o for _, o in v])) if np.mean([o for _, o in v]) > 0.005
                     else float('nan')) for k, v in att.items()}
            print('   attainability (mean realized gain per doubling / mean first-order oracle jump): seg %.3f lab %.3f; stakes %.4f'
                  % (A['seg'], A['lab'], stakes))
            R[cur] = dict(mean_gain=mg, rstar=rstar, kstar=kstar, hindsight=hind, stakes=stakes, attain=A,
                          tab={'%s|%.1f' % k: v for k, v in tab.items()})
        # frozen choices: currency and m maximizing z of blame vs R* (ties -> smaller m, then accuracy)
        best = None
        for cur in CURS:
            rs = R[cur]['rstar']
            for m in MS:
                n, T, se, p = tuple(R[cur]['tab']['%s|%.1f' % (rs, m)])
                z = T / se if (n >= 10 and se and se == se and se > 0) else -np.inf
                if best is None or z > best[0] + 1e-12:
                    best = (z, cur, m)
        z, cur, m = best
        gate = R[cur]['tab']['%s|%.1f' % (R[cur]['rstar'], m)][0] >= 10 and R[cur]['stakes'] >= 0.005
        print(' FROZEN CHOICE %s: currency %s, m %.1f, R* %s, always-k* %s, rehearsal z %.2f, arena gate %s' % (
            ds, cur, m, R[cur]['rstar'], R[cur]['kstar'], z, 'PASS' if gate else 'FAIL'))
        res[ds] = dict(currency=cur, m=m, rstar=R[cur]['rstar'], kstar=R[cur]['kstar'], rehearsal_z=z, gate=bool(gate),
                       seeds=sorted(Z), detail=R)
    if tdir:
        res['triage'] = triage_rehearsal(tdir, rng)
        res['anchor'] = anchor(d, tdir)
    res['run_seeds'] = RUN_SEEDS
    res['G_OUT'] = 5
    for ds in ('sprsound', 'hflung'):
        if ds in res:
            res[ds]['enters'] = res[ds]['gate']
    json.dump(res, open(out_json, 'w'), indent=1, default=float)
    print('wrote', out_json)


if __name__ == '__main__':
    main()
