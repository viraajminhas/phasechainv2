"""Part 10 decision rules and outcomes, shared by the rehearsal analysis (make_part10_rehearsal.py) and the frozen
scorer (score_part10.py), so that the rules applied to the test outcomes are byte-identical to the rehearsed ones.

Arrays come from run_alloc.py files (one evaluation set each). Index conventions: state (ia, ib) = (segmenter
fraction FRACS[ia], labeller fraction FRACS[ib]); decision states have ia, ib < len(FRACS) - 1; the two actions are
'seg' (ia -> ia + 1) and 'lab' (ib -> ib + 1), i.e. double that step's annotated clusters.

Currencies (per record, higher is better): 'acc' = 1[composed label correct]; 'brier' = minus the multiclass Brier
score of the composer's probabilities. Records without a record label (IGN) are not scored.

Executed blame (two-step Shapley with the state's composer as consumer):
    phi_seg = ((M10 - M00) + (M11 - M01)) / 2,  phi_lab = ((M01 - M00) + (M11 - M10)) / 2
so phi_seg - phi_lab = M10 - M01 exactly: blame prefers the step whose single-step oracle fix scores higher.
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import numpy as np

IGN = -100
NORMAL = 0              # finding class 0 = normal / none in every dataset used here


def scored(z):
    return z['y'] != IGN


def score(z, key, cur):
    """per-record score [nS, nS, n] for substitution key in {'00','10','01','11'}."""
    y = z['y']
    if cur == 'acc':
        return (z['v' + key] == y).astype(float)
    P = z['p' + key]
    oh = np.zeros(P.shape[-1])[None].repeat(len(y), 0)
    ok = y != IGN
    oh[np.flatnonzero(ok), y[ok]] = 1.0
    return -((P - oh) ** 2).sum(-1)


def blame_diff_per_record(z, cur):
    """[nS, nS, n]: per-record contribution to phi_seg - phi_lab (= s10 - s01)."""
    return score(z, '10', cur) - score(z, '01', cur)


def local_L1(z, sel):
    """Ch. 56 gap: (1 - event F1 of S per segmenter fraction, 1 - accuracy of L on annotated units per labeller fraction)."""
    f1 = 2 * z['seg_hits'][:, sel].sum(1) / np.maximum(1, z['seg_npred'][:, sel].sum(1) + z['seg_nann'][:, sel].sum(1))
    la = z['lab_correct'][:, sel].sum(1) / np.maximum(1, z['lab_valid'][:, sel].sum(1))
    return 1 - f1, 1 - la


def adventitious(z):
    return z['find_valid'] & (z['find_gold'] != NORMAL) & (z['find_gold'] != IGN)


def local_L2(z, sel, ia, ib):
    """commensurable event loss at state (ia, ib): annotated adventitious units lost at segmentation (no S unit
    reaches them) and lost at labelling (reached, but L's label on the reaching unit is wrong)."""
    adv = adventitious(z)[sel]
    am = z['ann_match'][ia][sel]
    lab = z['lab_on_reached'][ia, ib][sel]
    lost_seg = (adv & (am < 0)).sum()
    lost_lab = (adv & (am >= 0) & (lab != z['find_gold'][sel])).sum()
    return lost_seg, lost_lab


def local_L3(z, sel, ia, ib):
    """inspected error analysis by parts (no re-running): each wrongly labelled record is blamed on segmentation if
    one of its annotated adventitious units is unreached, else on labelling if one reached adventitious unit is
    mislabelled; records with neither stay unattributed."""
    wrong = (z['v00'][ia, ib] != z['y']) & (z['y'] != IGN) & sel
    adv = adventitious(z)
    am = z['ann_match'][ia]
    lab = z['lab_on_reached'][ia, ib]
    unreached = (adv & (am < 0)).any(1)
    mislab = (adv & (am >= 0) & (lab != z['find_gold'])).any(1)
    n_seg = (wrong & unreached).sum()
    n_lab = (wrong & ~unreached & mislab).sum()
    return n_seg, n_lab


def cluster_boot_index(patients, B, rng):
    up = np.unique(patients)
    idx = [np.flatnonzero(patients == u) for u in up]
    return [np.concatenate([idx[i] for i in rng.integers(len(up), size=len(up))]) for _ in range(B)]


def decisions(zd, sel, cur, n_boot=200, seed=0, parity=0):
    """Decisions at every decision state from one development set (records `sel` of zd).
    Rules: blame, L1-L4 (local), DRG (pilot retraining on this development set), ALab / ASeg (constants), Unif (the
    step with the smaller fraction; ties alternate with `parity`). Ties of blame go to 'lab'; L4 falls back to L1 at the
    smallest fraction of either step. Returns {state: {rule: 'seg'|'lab', 'blame_diff': float, 'blame_se': float}}."""
    nS = len(zd['fracs'])
    ok = sel & scored(zd)
    bd = blame_diff_per_record(zd, cur)
    es, el = local_L1(zd, sel)
    sc = score(zd, '00', cur)
    rng = np.random.default_rng(seed)
    pats = zd['patient'][ok]
    boots = cluster_boot_index(pats, n_boot, rng) if n_boot else []
    out = {}
    for ia in range(nS - 1):
        for ib in range(nS - 1):
            d = bd[ia, ib][ok]
            r = dict(blame_diff=float(d.mean()), blame_se=float(np.std([d[i].mean() for i in boots])) if boots else float('nan'))
            r['blame'] = 'seg' if d.mean() > 0 else 'lab'
            r['L1'] = 'seg' if es[ia] > el[ib] else 'lab'
            ls, ll = local_L2(zd, sel, ia, ib) if 'ann_match' in zd else (0, 0)
            r['L2'] = 'seg' if ls > ll else 'lab'
            ns, nl = local_L3(zd, sel, ia, ib) if 'ann_match' in zd else (0, 0)
            r['L3'] = 'seg' if ns > nl else 'lab'
            if ia >= 1 and ib >= 1:          # trend: relative fall of the L1 error in the step's previous doubling
                ts = (es[ia - 1] - es[ia]) / max(es[ia - 1], 1e-9); tl = (el[ib - 1] - el[ib]) / max(el[ib - 1], 1e-9)
                r['L4'] = 'seg' if ts > tl else 'lab'
            else:
                r['L4'] = r['L1']
            gs_dev = sc[ia + 1, ib][ok].mean() - sc[ia, ib][ok].mean()
            gl_dev = sc[ia, ib + 1][ok].mean() - sc[ia, ib][ok].mean()
            r['DRG'] = 'seg' if gs_dev > gl_dev else 'lab'
            r['ALab'], r['ASeg'] = 'lab', 'seg'
            r['Unif'] = 'seg' if ia < ib else ('lab' if ib < ia else ('seg' if (parity + ia) % 2 == 0 else 'lab'))
            r['local_L1'] = (float(es[ia]), float(el[ib]))
            r['local_L2'] = (int(ls), int(ll)); r['local_L3'] = (int(ns), int(nl))
            out[ia, ib] = r
    return out


def realized(zo, sel, cur):
    """per-record realized gains of both actions at every decision state: {state: (g_seg [n], g_lab [n])} on the
    scored records of `sel`."""
    nS = len(zo['fracs'])
    ok = sel & scored(zo)
    sc = score(zo, '00', cur)
    return {(ia, ib): (sc[ia + 1, ib][ok] - sc[ia, ib][ok], sc[ia, ib + 1][ok] - sc[ia, ib][ok])
            for ia in range(nS - 1) for ib in range(nS - 1)}, ok


def oracle_jumps(zo, sel, cur):
    """first-order oracle jumps on the outcome records: O_seg = M10 - M00, O_lab = M01 - M00 per state [nS, nS]."""
    ok = sel & scored(zo)
    s00, s10, s01 = (score(zo, k, cur)[..., ok].mean(-1) for k in ('00', '10', '01'))
    return s10 - s00, s01 - s00
