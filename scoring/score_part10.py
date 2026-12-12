"""Part 10 scorer (frozen with the pre-registration). Two stages, so that every decision is fixed before any outcome
is opened. Numbers for the paper are formatted by make_part10_tables.py from part10_summary.json.

  python score_part10.py decide <alloc_dir> <constants.json> <out_dir>
      Freeze gate; refuses if <alloc_dir>/cf/SCORED.marker exists. Reads ONLY development files (exact frozen
      (seed, group) sets; each must have its outcome sibling, existence only) and writes <out_dir>/decisions.json, then
      prints its sha256, which is logged in PREREGISTRATION.md ("Decisions sha256: ...") before stage 2.
  python score_part10.py score <alloc_dir> <triage_dir> <constants.json> <out_dir> <decisions_sha256>
      Freeze gate; decisions.json must hash to <decisions_sha256>, that line must be in the Part-10 section, and the
      constants must be unchanged. Every outcome file is loaded and checked (hash, keys) BEFORE the one-read marker
      <alloc_dir>/cf/SCORED.marker is written; then statistics are computed and written to part10_summary.json.
      A logged crash fix (PV3_CRASHFIX=1) may re-run stage 2 only while part10_summary.json does not exist.

Hypotheses (docs/PREREGISTRATION.md, Part 10): P1 (primary) blame vs R* on contested-and-confident cells; P2 enters only
if the frozen triage gate passed; weighted Holm over the primaries that are in (one primary: full alpha); secondaries
S1-S4, S7-S9 (Holm); readings. Rules and outcomes come from part10_rules.py.
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import part10_rules as PR       # noqa: E402
import part10_gate as GATE      # noqa: E402

B = 10000
ALPHA = 0.025                   # one-sided family-wise
W_P1, W_P2 = 0.020, 0.005       # weighted Holm split when both primaries are in
S2_MARGIN = -0.01               # in the arena's currency
MIN_JUMP = 0.005                # attainability ratio (a reading) defined only above this mean oracle jump
ARENAS = {'sprsound': 'A1', 'hflung': 'A2'}
RULES = ('blame', 'L1', 'L2', 'L3', 'L4', 'DRG', 'ALab', 'ASeg', 'Unif')


def cf_path(alloc_dir, ds, seed, g, kind):
    return os.path.join(alloc_dir, 'cf', 'alloc_cf_%s_s%d_g%d_%s.npz' % (ds, seed, g, kind))


def marker_path(alloc_dir):
    return os.path.join(alloc_dir, 'cf', 'SCORED.marker')


def cell_rows(dec, seed, g, m):
    out = []
    for (ia, ib), r in dec.items():
        out.append(dict(seed=seed, g=g, ia=ia, ib=ib, blame_diff=r['blame_diff'], blame_se=r['blame_se'],
                        confident=bool(abs(r['blame_diff']) > m * r['blame_se']), **{k: r[k] for k in RULES}))
    return out


def decide(alloc_dir, const_path, out_dir):
    C = GATE.freeze_gate(const_path, check_artifacts=False)
    if os.path.exists(marker_path(alloc_dir)):
        raise SystemExit('refused: outcomes were already scored (%s)' % marker_path(alloc_dir))
    h = GATE.part10_hash()
    os.makedirs(out_dir, exist_ok=True)
    G = C['G_OUT']
    res = dict(constants_sha256=GATE.sha256(const_path), part10_hash=h, arenas={}, excluded={})
    for ds, arena in ARENAS.items():
        if ds not in C or not C[ds].get('enters', False):
            res['excluded'][arena] = 'gate failed on the rehearsal'
            continue
        seeds = C['run_seeds']['cf_' + ds]
        pairs = [(s, g) for s in seeds for g in range(G)]
        missing = [p for p in pairs if not (os.path.exists(cf_path(alloc_dir, ds, *p, 'dev')) and os.path.exists(cf_path(alloc_dir, ds, *p, 'out')))]
        if missing:
            if arena == 'A1':
                raise SystemExit('refused: A1 files missing for %s' % missing[:5])
            res['excluded'][arena] = 'incomplete run (%d of %d pairs missing)' % (len(missing), len(pairs))
            print('A2 does not enter P1: %s' % res['excluded'][arena], flush=True)
            continue
        cur, m = C[ds]['currency'], C[ds]['m']
        cells, files = [], {}
        for seed, g in pairs:
            fd = cf_path(alloc_dir, ds, seed, g, 'dev')
            z = dict(np.load(fd))
            assert str(z['part10_hash']) == h, 'development file %s carries hash %s' % (fd, z['part10_hash'])
            dec = PR.decisions(z, np.ones(len(z['y']), bool), cur, seed=seed * 100 + g, parity=seed % 2)
            cells += cell_rows(dec, seed, g, m)
            files['%d_%d' % (seed, g)] = dict(dev_sha256=GATE.sha256(fd), out=os.path.basename(cf_path(alloc_dir, ds, seed, g, 'out')))
        res['arenas'][arena] = dict(ds=ds, currency=cur, m=m, rstar=C[ds]['rstar'], kstar=C[ds]['kstar'], cells=cells, files=files)
        print('%s (%s): %d dev files, %d cells, contested-and-confident vs %s: %d' % (
            arena, ds, len(files), len(cells), C[ds]['rstar'], sum(c['blame'] != c[C[ds]['rstar']] and c['confident'] for c in cells)), flush=True)
    # S7: HF_Lung test (re-used), full-FIT models, decisions on HF VAL
    if 'hflung' in C and C['hflung'].get('enters', False):
        seeds = C['run_seeds']['hftest']
        fds = [os.path.join(alloc_dir, 'hftest', 'alloc_hft_s%d_dev.npz' % s) for s in seeds]
        if all(os.path.exists(f) and os.path.exists(f.replace('_dev', '_out')) for f in fds):
            cur, m = C['hflung']['currency'], C['hflung']['m']
            cells, files = [], {}
            for s, fd in zip(seeds, fds):
                z = dict(np.load(fd))
                assert str(z['part10_hash']) == h, 'development file %s carries another hash' % fd
                dec = PR.decisions(z, np.ones(len(z['y']), bool), cur, seed=s, parity=s % 2)
                cells += cell_rows(dec, s, 0, m)
                files[str(s)] = dict(dev_sha256=GATE.sha256(fd), out=os.path.basename(fd.replace('_dev', '_out')))
            res['hftest'] = dict(currency=cur, m=m, rstar=C['hflung']['rstar'], cells=cells, files=files)
        else:
            res['excluded']['S7'] = 'hftest files incomplete'
    p = os.path.join(out_dir, 'decisions.json')
    json.dump(res, open(p, 'w'), indent=0)
    print('Decisions sha256: %s' % GATE.sha256(p), flush=True)


def T_stat(rows, B, rng):
    """rows: list of (seed, patients [n], d [n]) per cell. T = mean over cells of the per-cell mean of d; two-level
    bootstrap (seeds with replacement, then patients or clusters with replacement; cells stay paired)."""
    if not rows:
        return dict(T=float('nan'), lo=float('nan'), hi=float('nan'), p=1.0, n=0, boot=np.full(B, np.nan))
    allp = np.unique(np.concatenate([r[1] for r in rows]))
    pid = {p: i for i, p in enumerate(allp)}
    seeds = sorted({r[0] for r in rows})
    S = np.zeros((len(rows), len(allp))); N = np.zeros_like(S)
    for j, (sd, pat, d) in enumerate(rows):
        ix = np.array([pid[p] for p in pat])
        np.add.at(S[j], ix, d); np.add.at(N[j], ix, 1)
    cs = np.array([seeds.index(r[0]) for r in rows])
    T = float(np.mean(S.sum(1) / np.maximum(N.sum(1), 1)))
    bs = np.empty(B)
    for b in range(B):
        ws = np.bincount(rng.integers(len(seeds), size=len(seeds)), minlength=len(seeds))[cs]
        wp = np.bincount(rng.integers(len(allp), size=len(allp)), minlength=len(allp))
        den = (N * wp).sum(1)
        v = np.where(den > 0, (S * wp).sum(1) / np.maximum(den, 1e-9), 0.0)
        bs[b] = (v * ws).sum() / max(ws.sum(), 1)
    return dict(T=T, lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)),
                p=float((1 + (bs <= 0).sum()) / (B + 1)), n=len(rows), boot=bs)


def combined(per):
    """equal-weight mean over arenas with at least one cell; p from the averaged bootstrap replicates."""
    ar = [a for a in per if per[a]['n'] > 0]
    if not ar:
        return dict(T=float('nan'), p=1.0, lo=float('nan'), hi=float('nan'), arenas=[])
    bs = np.mean([per[a]['boot'] for a in ar], 0)
    return dict(T=float(np.mean([per[a]['T'] for a in ar])), p=float((1 + (bs <= 0).sum()) / (len(bs) + 1)),
                lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)), arenas=ar)


def strip(d):
    return {k: v for k, v in d.items() if k != 'boot'}


def loco_jackknife(rows):
    """leave-one-cluster-out jackknife 95% interval of T (normal approximation)."""
    allp = np.unique(np.concatenate([r[1] for r in rows]))
    vals = np.array([np.mean([d[pat != p].mean() for _, pat, d in rows if (pat != p).any()]) for p in allp])
    n = len(vals)
    T = np.mean([d.mean() for _, _, d in rows])
    se = np.sqrt((n - 1) / n * ((vals - vals.mean()) ** 2).sum())
    return float(T - 1.96 * se), float(T + 1.96 * se)


def holm(pvals, weights, alpha=ALPHA):
    """weighted Holm (one-sided): returns {name: rejected}."""
    rej = {k: False for k in pvals}
    remaining = set(pvals)
    while remaining:
        wsum = sum(weights[k] for k in remaining)
        cand = [k for k in remaining if pvals[k] <= alpha * weights[k] / wsum]
        if not cand:
            break
        k = min(cand, key=lambda x: pvals[x] / weights[x])
        rej[k] = True; remaining.discard(k)
    return rej


def gains(zo, cur, ia, ib):
    g, ok = PR.realized(zo, np.ones(len(zo['y']), bool), cur)
    return g[ia, ib], ok


def load_checked(path, h, keys):
    z = dict(np.load(path))
    assert str(z.get('part10_hash')) == h, '%s carries hash %s, frozen %s' % (path, z.get('part10_hash'), h)
    for k in keys:
        assert k in z, '%s lacks %s' % (path, k)
    return z


def score(alloc_dir, triage_dir, const_path, out_dir, expect):
    C = GATE.freeze_gate(const_path, check_artifacts=False)
    h = GATE.part10_hash()
    dpath = os.path.join(out_dir, 'decisions.json')
    if GATE.sha256(dpath) != expect:
        raise SystemExit('refused: decisions.json sha256 %s != %s' % (GATE.sha256(dpath), expect))
    section, _, _ = GATE.part10_section()
    if 'Decisions sha256: %s' % expect not in section:
        raise SystemExit('refused: "Decisions sha256: %s" is not logged in the Part-10 section' % expect)
    D = json.load(open(dpath))
    if D['constants_sha256'] != GATE.sha256(const_path) or D['part10_hash'] != h:
        raise SystemExit('refused: constants or code changed since stage 1')
    mk = marker_path(alloc_dir)
    summ_path = os.path.join(out_dir, 'part10_summary.json')
    if os.path.exists(mk) and not (os.environ.get('PV3_CRASHFIX') == '1' and not os.path.exists(summ_path)):
        raise SystemExit('refused: outcomes were already scored (%s)' % mk)
    # ---- load and check every outcome file BEFORE the marker ----
    OUT = {}
    for arena, A in D['arenas'].items():
        OUT[arena] = {}
        for key, f in A['files'].items():
            seed, g = map(int, key.split('_'))
            OUT[arena][seed, g] = load_checked(os.path.join(alloc_dir, 'cf', f['out']), h, ('v00', 'p00', 'y', 'patient', 'split'))
    HFT = {}
    if 'hftest' in D:
        for key, f in D['hftest']['files'].items():
            HFT[int(key)] = load_checked(os.path.join(alloc_dir, 'hftest', f['out']), h, ('v00', 'p00', 'y', 'patient'))
    TRI = {}
    T = C.get('triage') or {}
    if T:
        pairs = [(s, g) for s in C['run_seeds']['triage'] for g in range(C['G_OUT'])]
        fs = {p: os.path.join(triage_dir, 'triage_cf_sprsound_s%d_g%d.npz' % p) for p in pairs}
        if all(os.path.exists(f) for f in fs.values()):
            TRI = {p: load_checked(f, h, ('pred_' + T['vstar'], 'pred_conf', 'pred_abn', 'pred_sal', 'y', 'split')) for p, f in fs.items()}
    open(mk, 'w').write('%s\n' % expect)                  # every check passed: this is the single read
    rng = np.random.default_rng(2026)
    S = dict(arenas={}, excluded=D['excluded'])
    # ---- P1 ----
    per, per_acc, s1, s2, lone, alab, unif, intra, shares, seedsign, spend = {}, {}, {}, {}, {}, {}, {}, [], {}, {}, {}
    for arena, A in D['arenas'].items():
        cur, rs, ks = A['currency'], A['rstar'], A['kstar']
        Z = OUT[arena]
        rows, rows_acc, r1, r2, rl1, ra, ru, sh = [], [], [], [], [], [], [], []
        sp = {'blame': [], 'rstar': []}
        for c in A['cells']:
            zo = Z[c['seed'], c['g']]
            (gs, gl), ok = gains(zo, cur, c['ia'], c['ib'])
            (gsa, gla), _ = gains(zo, 'acc', c['ia'], c['ib'])

            def pick(rule):
                return gs if c[rule] == 'seg' else gl

            def pick_acc(rule):
                return gsa if c[rule] == 'seg' else gla

            def cost(rule):
                k = c[rule]
                arr, i = (zo['n_train_S'], c['ia']) if k == 'seg' else (zo['n_train_L'], c['ib'])
                return arr[i + 1] - arr[i]
            pat = zo['patient'][ok]
            if c['blame'] != c[rs] and c['confident']:
                d = pick('blame') - pick(rs)
                rows.append((c['seed'], pat, d)); rows_acc.append((c['seed'], pat, pick_acc('blame') - pick_acc(rs)))
                ra.append((c['seed'], pat, pick('ALab') - pick(rs))); ru.append((c['seed'], pat, pick('Unif') - pick(rs)))
                sh.append(c['blame'] == 'lab')
                sp['blame'].append(cost('blame')); sp['rstar'].append(cost(rs))
                if A['ds'] == 'sprsound':
                    it = zo['split'][ok] == 2
                    if it.any():
                        intra.append((c['seed'], pat[it], d[it]))
            if c['blame'] != c[ks]:
                r1.append((c['seed'], pat, pick('blame') - pick(ks)))
            if c['blame'] != c['DRG']:
                r2.append((c['seed'], pat, pick('blame') - pick('DRG') - S2_MARGIN))
            if c['blame'] != c['L1']:
                rl1.append((c['seed'], pat, pick_acc('blame') - pick_acc('L1')))
        per[arena] = T_stat(rows, B, rng); per_acc[arena] = T_stat(rows_acc, 500, rng)
        s1[arena] = T_stat(r1, B, rng); s2[arena] = T_stat(r2, B, rng); lone[arena] = T_stat(rl1, 2000, rng)
        alab[arena] = T_stat(ra, 2000, rng); unif[arena] = T_stat(ru, 2000, rng)
        shares[arena] = float(np.mean(sh)) if sh else float('nan')
        cell_means = {}
        for sd, _, d in rows:
            cell_means.setdefault(sd, []).append(d.mean())
        seedsign[arena] = {str(k): float(np.mean(v)) for k, v in cell_means.items()}
        spend[arena] = float(np.mean(sp['blame']) / max(np.mean(sp['rstar']), 1e-9)) if sp['blame'] else float('nan')
        S['arenas'][arena] = dict(ds=A['ds'], currency=cur, rstar=rs, kstar=ks, n_out_files=len(Z),
                                  n_records=int(sum(PR.scored(z).sum() for z in Z.values())),
                                  n_intra_records=int(sum(((z['split'] == 2) & PR.scored(z)).sum() for z in Z.values())))
    cP1 = combined(per)
    g1 = all(per_acc[a]['T'] >= 0 for a in cP1['arenas'])
    g2 = None
    if 'A1' in cP1['arenas']:
        g2 = bool(np.mean([d.mean() for _, _, d in intra]) >= 0) if intra else False
    # ---- P2 (only if the frozen triage gate passed) ----
    tri = triage_scores(TRI, T, rng) if TRI else None
    prim_p = {}
    if cP1['arenas']:
        prim_p['P1'] = cP1['p']
    if T.get('enters') and tri:
        prim_p['P2'] = tri['vs'][T['cstar']]['p']
    w = {'P1': W_P1, 'P2': W_P2} if len(prim_p) == 2 else {k: 1.0 for k in prim_p}
    prim = holm(prim_p, w)
    P1_pass = bool(prim.get('P1', False) and g1 and (g2 is not False))
    P2_pass = bool(prim.get('P2', False) and tri['vs'][T['cstar']]['intra_point'] >= 0) if 'P2' in prim_p else False
    # ---- secondaries ----
    sec = {}
    sec['S1'] = combined(s1)['p'] if s1 else 1.0
    sec['S2'] = combined(s2)['p'] if s2 else 1.0
    S3 = realfix_contrast(OUT.get('A1'), rng)
    S4 = realfix_contrast(OUT.get('A2'), rng)
    sec['S3'] = S3['p']; sec['S4'] = S4['p']
    S7 = hftest_score(D, HFT, rng) if HFT else None
    sec['S7'] = (S7['p'] if S7['jk_lo'] > 0 else 1.0) if (S7 and S7['n']) else 1.0
    sec['S8'] = tri['vs']['sal']['p'] if tri else 1.0
    sec['S9'] = tri['vs']['conf']['p'] if tri else 1.0
    rej = holm(sec, {k: 1.0 for k in sec})
    # ---- readings ----
    S.update(
        P1=dict(T=cP1['T'], lo=cP1['lo'], hi=cP1['hi'], p=cP1['p'], arenas=cP1['arenas'], rejected=bool(prim.get('P1', False)),
                per_arena={a: strip(v) for a, v in per.items()}, acc_point={a: v['T'] for a, v in per_acc.items()},
                g1=g1, g2=g2, intra_point=(float(np.mean([d.mean() for _, _, d in intra])) if intra else None),
                share_blame_lab=shares, alab_vs_rstar={a: strip(v) for a, v in alab.items()},
                unif_vs_rstar={a: strip(v) for a, v in unif.items()}, per_seed=seedsign, spend_ratio=spend, passed=P1_pass),
        P2=(dict(tri, rejected=bool(prim.get('P2', False)), passed=P2_pass, entered='P2' in prim_p) if tri else None),
        alpha_split=w, secondary_p=sec, secondary_reject=rej,
        S1={a: strip(v) for a, v in s1.items()}, S2={a: strip(v) for a, v in s2.items()}, S3=S3, S4=S4, S7=S7,
        vs_L1={a: strip(v) for a, v in lone.items()},
        rule_gains={a: rule_gains(D['arenas'][a], OUT[a]) for a in D['arenas']},
        attainability={a: attainability(OUT[a]) for a in D['arenas']},
        consumer_robust={a: consumer_robust(D['arenas'][a], OUT[a]) for a in D['arenas']},
        collapse={a: collapse_counts(OUT[a]) for a in D['arenas']})
    json.dump(S, open(summ_path, 'w'), indent=1, default=float)
    print(json.dumps(dict(P1={k: S['P1'][k] for k in ('T', 'lo', 'hi', 'p', 'g1', 'g2', 'passed')}, P2_passed=P2_pass,
                          secondary_reject=rej), default=float, indent=1))


def realfix_contrast(Z, rng):
    """S3 / S4: mean over decision states and (seed, group) files of the realized accuracy gain of doubling labelling
    annotation minus that of doubling segmentation annotation; two-level bootstrap."""
    if not Z:
        return dict(p=1.0, n=0)
    rows = []
    for (seed, g), zo in Z.items():
        gg, ok = PR.realized(zo, np.ones(len(zo['y']), bool), 'acc')
        pat = zo['patient'][ok]
        for (ia, ib), (gs, gl) in gg.items():
            rows.append((seed, pat, gl - gs))
    return strip(T_stat(rows, B, rng))


def hftest_score(D, HFT, rng):
    H = D['hftest']
    rows = []
    for c in H['cells']:
        if not (c['blame'] != c[H['rstar']] and c['confident']):
            continue
        zo = HFT[c['seed']]
        (gs, gl), ok = gains(zo, H['currency'], c['ia'], c['ib'])
        rows.append((c['seed'], zo['patient'][ok], (gs if c['blame'] == 'seg' else gl) - (gs if c[H['rstar']] == 'seg' else gl)))
    if not rows:
        return dict(p=1.0, n=0, jk_lo=float('nan'))
    st = T_stat(rows, B, rng)
    lo, hi = loco_jackknife(rows)
    return dict(strip(st), jk_lo=lo, jk_hi=hi)


def triage_scores(TRI, T, rng):
    V = T['vstar']
    by = {}
    for (seed, g), z in TRI.items():
        by.setdefault(seed, []).append(z)
    out = {}
    for comp in ('conf', 'abn', 'sal', 'rand', 'none', 'oracle'):
        rows, intra = [], []
        for seed, zs in by.items():
            pat = np.concatenate([z['patient'][z['y'] != PR.IGN] for z in zs])
            d = np.concatenate([((z['pred_' + V] == z['y']).astype(float) - (z['pred_' + comp] == z['y']).astype(float))[z['y'] != PR.IGN] for z in zs])
            sp = np.concatenate([z['split'][z['y'] != PR.IGN] for z in zs])
            rows.append((seed, pat, d))
            if (sp == 2).any():
                intra.append(d[sp == 2].mean())
        out[comp] = dict(strip(T_stat(rows, B, rng)), intra_point=float(np.mean(intra)) if intra else float('nan'))
    acc = {p: float(np.mean([np.mean(np.concatenate([(z['pred_' + p] == z['y'])[z['y'] != PR.IGN] for z in zs])) for zs in by.values()]))
           for p in ('none', 'voi', 'evsi', 'conf', 'abn', 'sal', 'rand', 'oracle')}
    n_rec = int(sum((z['y'] != PR.IGN).sum() for z in TRI.values()) // max(len(by), 1))
    return dict(vstar=V, cstar=T['cstar'], vs=out, acc=acc, n_records=n_rec)


def rule_gains(A, Z):
    """mean realized gain of every rule's choice over all cells (arena currency and accuracy) and the hindsight best."""
    out = {}
    for cur in sorted({A['currency'], 'acc'}):
        acc_rule = {r: [] for r in RULES}
        hind = []
        for c in A['cells']:
            (gs, gl), _ = gains(Z[c['seed'], c['g']], cur, c['ia'], c['ib'])
            for r in RULES:
                acc_rule[r].append((gs if c[r] == 'seg' else gl).mean())
            hind.append(max(gs.mean(), gl.mean()))
        out[cur] = dict({r: float(np.mean(v)) for r, v in acc_rule.items()}, hindsight=float(np.mean(hind)))
    return out


def attainability(Z):
    """reading: mean realized gain of one doubling / mean first-order oracle jump (accuracy), defined only where the mean
    jump exceeds MIN_JUMP; and the share of states whose labelling oracle jump is negative (the labelling oracle feeds
    yes/no presence that the composer never saw in training)."""
    G = {'seg': [], 'lab': []}; O = {'seg': [], 'lab': []}; neg = []
    for zo in Z.values():
        Os, Ol = PR.oracle_jumps(zo, np.ones(len(zo['y']), bool), 'acc')
        gg, _ = PR.realized(zo, np.ones(len(zo['y']), bool), 'acc')
        for (ia, ib), (gs, gl) in gg.items():
            G['seg'].append(gs.mean()); G['lab'].append(gl.mean()); O['seg'].append(Os[ia, ib]); O['lab'].append(Ol[ia, ib])
            neg.append(Ol[ia, ib] < 0)
    r = {}
    for k in ('seg', 'lab'):
        j = float(np.mean(O[k])); r['jump_' + k] = j; r['gain_' + k] = float(np.mean(G[k]))
        r[k] = float(np.mean(G[k]) / j) if j > MIN_JUMP else float('nan')
    r['share_negative_lab_jump'] = float(np.mean(neg))
    return r


def consumer_robust(A, Z):
    """reading: share of cells where blame's direction with the annotation-rule consumer (o10 - o01, accuracy, outcome
    records) agrees with blame from the composer."""
    agree = []
    for c in A['cells']:
        zo = Z[c['seed'], c['g']]; ok = PR.scored(zo)
        d = ((zo['o10'][c['ia'], c['ib']] == zo['y']).astype(float) - (zo['o01'][c['ia'], c['ib']] == zo['y']).astype(float))[ok].mean()
        agree.append(('seg' if d > 0 else 'lab') == c['blame'])
    return float(np.mean(agree))


def collapse_counts(Z):
    """a priori collapse flags per (seed, group) file and model: composer predicts one class on the outcome records; S
    emits no unit in > 90% of records; L emits one class on > 95% of annotated units."""
    n = 0
    for z in Z.values():
        nS = len(z['fracs'])
        n += sum(int((z['seg_npred'][ia] == 0).mean() > 0.9) for ia in range(nS))
        for ib in range(nS):
            lp = z['lab_pred_ann'][ib][z['find_valid']]
            if len(lp) and np.bincount(lp - lp.min()).max() / len(lp) > 0.95:
                n += 1
        n += sum(int(len(np.unique(z['v00'][ia, ib])) == 1) for ia in range(nS) for ib in range(nS))
    return int(n)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == 'decide':
        decide(sys.argv[2], sys.argv[3], sys.argv[4])
    elif len(sys.argv) > 1 and sys.argv[1] == 'score':
        score(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6])
    else:
        raise SystemExit(__doc__)


if __name__ == '__main__':
    main()
