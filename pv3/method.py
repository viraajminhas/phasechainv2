"""Guarded repair with a search-consistent scorer (Part 3 method; see docs/METHOD_PLAN.md).

Part 2 ("verify, then repair") scored 31 annotation-free candidate segmentations with the step-2
verifier ZW and executed the best one. Two defects were measured: the scorer was trained only on
perturb() synthetics and so had never seen the candidate family (periodicity grids) the search
prefers, and the executed diagnosis under the chosen cycles was accepted blindly, which cost
0.10 of diagnosis accuracy on SPRSound. This module changes exactly two things:

  1. SCORER. `train_scorer` trains the same SegNet with the same frozen recipe (HP_SEG) on the
     detector's cycles, the perturb() synthetics AND a sample of the search's own candidates
     (R.candidates, label-free at generation, labelled against the annotations), and regresses the
     CONTINUOUS symmetric boundary agreement instead of the binary label at 0.5. The four cells
     (target bin/cont x candidates no/yes) and the audio-zeroed twin are the controls.
  2. GUARD. `adjudicate` lets the downstream step accept or refuse the repair: the chosen cycles
     always carry the per-cycle findings, but the recording diagnosis changes only when the repaired
     chain disagrees with the detector chain AND label-free evidence the diagnosis step never used
     (the same patient's other recordings, as in Outputs._sites, here on executed detector-chain
     posteriors) favours the new diagnosis. Otherwise the detector chain's diagnosis is kept, so a
     recording without siblings or without disagreement cannot be harmed. Controls: no guard,
     hard guard (always the detector's diagnosis), placebo guard (another patient's recordings
     decide), and a within-recording consensus guard.

Leak rule: scorers see frame features and the cycles being judged; annotations enter only as
training labels on the training pool. Candidates at evaluation use no annotation. The guard uses
executed outputs and patient grouping only.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .data import Data, IOU_TAU, boundary_iou
from . import verifier as V
from . import repair as R

N_PERTURB = 12            # as in run_repair.py: 1 + 12 + 2 + 16 = 31 candidates
CANDS_PER_REAL = 4        # search candidates sampled per real recording per batch (SC cells)

# scorer cells: target (binary at IOU_TAU / continuous agreement) x training distribution
SCORER_ARMS = {
    'ZW':     dict(target='bin',  cands=False, zero_audio=False),   # the Part-2 recipe
    'ZWc':    dict(target='cont', cands=False, zero_audio=False),   # target only
    'SCb':    dict(target='bin',  cands=True,  zero_audio=False),   # distribution only
    'SC':     dict(target='cont', cands=True,  zero_audio=False),   # the method's scorer
    'SCgeom': dict(target='cont', cands=True,  zero_audio=True),    # audio control of SC
}
SEG_ARMS = ('detector', 'random') + tuple(SCORER_ARMS) + ('oracle',)
GUARDS = ('none', 'hard', 'sites', 'placebo', 'cons', 'sitescons')
KIND_NAMES = ('detector', 'perturb', 'merge', 'split', 'grid')


# ----------------------------------------------------------------------------- candidates
def stack_cands(cands):
    """list of (s, e, m, kind) -> S, E, M [B, C, P] and K [C]."""
    S = torch.stack([c[0] for c in cands], 1)
    E = torch.stack([c[1] for c in cands], 1)
    M = torch.stack([c[2] for c in cands], 1)
    K = torch.tensor([c[3] for c in cands], device=S.device)
    return S, E, M, K


def sample_candidates(cands, n_per: int, gen):
    """Draw `n_per` non-detector candidates per recording (uniform over indices 1..C-1, WITH
    replacement). Returns s, e, m [B * n_per, P] (draw-major order) and the drawn indices [n_per, B]."""
    S, E, M, _ = stack_cands(cands)
    B, C, _ = S.shape
    idx = torch.randint(1, C, (n_per, B), device=S.device, generator=gen)
    ar = torch.arange(B, device=S.device)
    s = torch.cat([S[ar, idx[k]] for k in range(n_per)])
    e = torch.cat([E[ar, idx[k]] for k in range(n_per)])
    m = torch.cat([M[ar, idx[k]] for k in range(n_per)])
    return s, e, m, idx


def pick(cands, index):
    """Gather one candidate per recording by index [B] -> (s, e, m, kind) tensors."""
    S, E, M, K = stack_cands(cands)
    ar = torch.arange(S.shape[0], device=S.device)
    return S[ar, index], E[ar, index], M[ar, index], K[index]


# ----------------------------------------------------------------------------- scorer
def agreement_label(data: Data, idx_t, s, e, m):
    """Continuous symmetric boundary agreement of cycles (s, e, m) with the annotations of idx_t."""
    return boundary_iou(s, e, m, data.gt_s[idx_t], data.gt_e[idx_t], data.gt_m[idx_t])


def train_scorer(data: Data, tr, seed: int, target: str = 'cont', cands: bool = True,
                 zero_audio: bool = False, hp=None, n_cands: int = CANDS_PER_REAL, n_perturb: int = N_PERTURB):
    """Train a step-2 scorer on recordings `tr` (indices into data). Returns (model, mu, sd).

    target 'bin'  : label = agreement >= IOU_TAU (the Part-2 label)
    target 'cont' : label = agreement in [0, 1], soft-target BCE
    cands False   : real detector cycles + HP_SEG['syn_per_real'] perturb() synthetics (Part-2 recipe)
    cands True    : the above + `n_cands` of the 30 non-detector search candidates per recording
    zero_audio    : frames zeroed (geometry-only twin), in training and in scoring
    """
    hp = hp or V.HP_SEG
    dev = data.dev
    tr = np.asarray(tr)
    tr = tr[data.y2_def[torch.as_tensor(tr, device=dev)].cpu().numpy()]       # step-2 label defined
    tr_t = torch.as_tensor(tr, device=dev)
    torch.manual_seed(seed)                      # initial weights depend on the seed only, not on the caller's RNG state
    model = V.SegNet(True).to(dev)
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    # candidate draws use their own generator, so cells with and without candidates see identical
    # perturbation draws (paired on perturbations; amendment 2026-10-06, logged in PREREGISTRATION.md)
    gen_c = torch.Generator(device=dev)
    gen_c.manual_seed(seed + 1)
    st_all = V.seg_stats(data.seg_s[tr_t], data.seg_e[tr_t], data.seg_m[tr_t])
    mu, sd = st_all.mean(0, keepdim=True), st_all.std(0, keepdim=True) + 1e-6
    T = data.T
    n_syn = hp['syn_per_real']

    def step_fn(b):
        bt = tr_t[torch.as_tensor(b, device=dev)]
        s, e, m, y = [data.seg_s[bt]], [data.seg_e[bt]], [data.seg_m[bt]], [data.iou[bt]]
        for _ in range(n_syn):
            ps, pe, pm, _ = V.perturb(data, bt, gen)
            s.append(ps); e.append(pe); m.append(pm); y.append(agreement_label(data, bt, ps, pe, pm))
        rep = 1 + n_syn
        if cands:
            cl = R.candidates(data, bt, gen_c, n_perturb=n_perturb)
            cs, ce, cm, _ = sample_candidates(cl, n_cands, gen_c)
            bt_rep = bt.repeat(n_cands)
            s.append(cs); e.append(ce); m.append(cm); y.append(agreement_label(data, bt_rep, cs, ce, cm))
            rep += n_cands
        s, e, m, y = torch.cat(s), torch.cat(e), torch.cat(m), torch.cat(y)
        frames = data.F[bt].repeat(rep, 1, 1)
        if zero_audio:
            frames = torch.zeros_like(frames)
        logit = model((V.seg_stats(s, e, m) - mu) / sd, frames, V.boundary_channels(s, e, m, T))
        tgt = y.float() if target == 'cont' else (y >= IOU_TAU).float()
        return F.binary_cross_entropy_with_logits(logit, tgt)
    V._loop(model, len(tr), step_fn, seed, hp)
    return model, mu, sd


def train_all_scorers(data: Data, tr, seed: int, arms=None, hp=None):
    """Train every scorer cell in SCORER_ARMS (or the given subset). All cells share one seed
    (seed * 100 + 77, the Part-2 scorer seed), so cells that differ only in the target see the same
    initial weights, perturbations and candidates, and the contrasts isolate the target or the
    distribution rather than a draw."""
    arms = arms or list(SCORER_ARMS)
    out = {}
    for arm in arms:
        cfg = SCORER_ARMS[arm]
        out[arm] = train_scorer(data, tr, seed * 100 + 77, hp=hp, **cfg)
    return out


@torch.no_grad()
def score_all(scorers, data: Data, idx_t, cands):
    """{arm: [B, C] scores}; the geometry twin scores with the audio zeroed."""
    return {arm: R.score_candidates(model, mu, sd, data, idx_t, cands,
                                    zero_audio=SCORER_ARMS[arm]['zero_audio'])
            for arm, (model, mu, sd) in scorers.items()}


# ----------------------------------------------------------------------------- guard
def sibling_evidence(key: np.ndarray, post: np.ndarray):
    """Leave-one-out mean posterior of the OTHER recordings with the same key (patient within the
    evaluated split). post [n, nd] (executed detector-chain softmax). Returns (mean_p [n, nd],
    n_sib [n])."""
    key = np.asarray(key)
    n, nd = post.shape
    mean_p = np.zeros((n, nd)); n_sib = np.zeros(n, int)
    for k in np.unique(key):
        idx = np.flatnonzero(key == k)
        if len(idx) < 2:
            continue
        tot = post[idx].sum(0, keepdims=True)
        mean_p[idx] = (tot - post[idx]) / (len(idx) - 1)
        n_sib[idx] = len(idx) - 1
    return mean_p, n_sib


def placebo_evidence(key: np.ndarray, post: np.ndarray, seed: int, n_sib=None):
    """Placebo for the sites guard: each recording receives the mean posterior of a randomly chosen
    DIFFERENT patient (key) of the same evaluated split that has at least two recordings,
    count-matched: averaged over min(n_sib_i, that patient's count) of its recordings drawn without
    replacement. Keeps the label prior, the capacity and the noise level of the real evidence, none
    of its patient-specific information. Returns mean_p [n, nd]."""
    key = np.asarray(key)
    rng = np.random.default_rng(900 + seed)
    uniq, cnt = np.unique(key, return_counts=True)
    rows = {k: np.flatnonzero(key == k) for k in uniq}
    multi = uniq[cnt >= 2]
    out = np.zeros_like(post)
    src = key.copy()
    for i in range(len(key)):
        choices = multi[multi != key[i]]
        if len(choices) == 0:                       # degenerate split: no other multi-recording patient
            out[i] = post[rows[key[i]]].mean(0)
            continue
        other = rng.choice(choices)
        src[i] = other
        r = rows[other]
        if n_sib is not None and 0 < n_sib[i] < len(r):
            r = rng.choice(r, int(n_sib[i]), replace=False)
        out[i] = post[r].mean(0)
    assert len(multi) < 2 or not (src == key).any(), 'placebo pairing kept a same-patient match'
    return out


def consensus_evidence(scores: torch.Tensor, cand_post: torch.Tensor):
    """Within-recording evidence: scorer-softmax-weighted mean over candidates of the executed
    diagnosis posterior. scores [B, C], cand_post [B, C, nd] -> [B, nd]."""
    w = scores.softmax(1)
    return (w[..., None] * cand_post).sum(1)


def adjudicate(d_det: np.ndarray, d_rep: np.ndarray, evidence: np.ndarray, has: np.ndarray):
    """The guard. d_det / d_rep: predicted diagnosis labels under the detector chain / the repaired
    chain [n]; evidence [n, nd]: label-free probability of each diagnosis; has [n]: evidence
    available. Returns the delivered diagnosis label [n]: the repaired chain's label only where it
    disagrees with the detector's AND the evidence strictly prefers it; the detector's label otherwise
    (ties keep the detector)."""
    d_det, d_rep, has = np.asarray(d_det), np.asarray(d_rep), np.asarray(has, bool)
    n = len(d_det)
    ar = np.arange(n)
    disagree = d_rep != d_det
    prefer_new = evidence[ar, d_rep] > evidence[ar, d_det]
    switch = disagree & has & prefer_new
    return np.where(switch, d_rep, d_det)


def guard_all(d_det, d_rep, sites_p, n_sib, placebo_p, cons_p):
    """All guard variants for one segmentation arm -> {guard: labels [n]}."""
    has_sib = np.asarray(n_sib) > 0
    all_true = np.ones(len(d_det), bool)
    out = {
        'none': np.asarray(d_rep).copy(),
        'hard': np.asarray(d_det).copy(),
        'sites': adjudicate(d_det, d_rep, sites_p, has_sib),
        'placebo': adjudicate(d_det, d_rep, placebo_p, has_sib),
        'cons': adjudicate(d_det, d_rep, cons_p, all_true),
        'sitescons': adjudicate(d_det, d_rep, sites_p * cons_p, has_sib),
    }
    return out


def macro_recall(y_true: np.ndarray, y_pred: np.ndarray, ignore: int):
    """Mean per-class recall over the classes present in y_true (ignoring `ignore`)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    use = y_true != ignore
    rec = []
    for c in np.unique(y_true[use]):
        m = use & (y_true == c)
        rec.append(float((y_pred[m] == c).mean()))
    return float(np.mean(rec)) if rec else float('nan')
