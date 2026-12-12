"""CPU unit tests for the Part-3 method (pv3/method.py, run_method.py, make_method_tables.py) on
synthetic tensors. No dataset, no features, no checkpoints are needed.

run:  python -m pytest tests/ -q      or      python tests/test_method_cpu.py
"""
import json
import os
import shutil
import sys
import tempfile

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from layout import locate as _loc  # noqa: E402
from pv3.data import FPS, IGN, IOU_TAU, boundary_iou      # noqa: E402
from pv3 import method as M                             # noqa: E402
from pv3 import repair as R                             # noqa: E402
from pv3 import verifier as V                           # noqa: E402
from pv3.clf import Clf                                 # noqa: E402
import run_method as RM                                 # noqa: E402
import make_method_tables as MT                         # noqa: E402

HP_FAST = dict(V.HP_SEG, epochs=1, batch=8)


class SynthData:
    """A Data-like object with random frame features and random annotated / detector cycles."""

    def __init__(self, N=24, T=120, seed=0, n_zero=2, per_patient=3):
        rng = np.random.default_rng(seed)
        self.ds, self.backbone, self.dev = 'icbhi', 'synth', 'cpu'
        self.cfg = dict(window=float(T / FPS), n_find=4, n_diag=3, max_gt=8, max_seg=6, n_phase=4, find_w=None)
        self.N, self.T = N, T
        W, G, P = self.cfg['window'], self.cfg['max_gt'], self.cfg['max_seg']
        self.F = torch.randn(N, T, 768).half()
        gt_s = np.full((N, G), -1.0, np.float32); gt_e = np.full((N, G), -1.0, np.float32); gt_m = np.zeros((N, G), bool)
        find = np.full((N, G), IGN, np.int64)
        sg_s = np.full((N, P), -1.0, np.float32); sg_e = np.full((N, P), -1.0, np.float32); sg_m = np.zeros((N, P), bool)
        diag = np.zeros(N, np.int64); qual = np.zeros(N, np.int64)
        for i in range(N):
            n = int(rng.integers(1, G + 1))
            dur = W / (n + 1)
            t = 0.2 * dur
            for j in range(n):
                gt_s[i, j], gt_e[i, j], gt_m[i, j] = t, t + 0.8 * dur, True
                find[i, j] = int(rng.integers(0, self.cfg['n_find']))
                t += dur
            if i >= n_zero:
                k = 0
                for j in range(n):
                    if k >= P or rng.random() < 0.2:
                        continue
                    s = float(np.clip(gt_s[i, j] + rng.normal(0, 0.15 * dur), 0, W - 0.1))
                    e = float(np.clip(gt_e[i, j] + rng.normal(0, 0.15 * dur), s + 0.05, W))
                    sg_s[i, k], sg_e[i, k], sg_m[i, k] = s, e, True
                    k += 1
            diag[i] = IGN if i % 7 == 0 else int(rng.integers(0, self.cfg['n_diag']))
            qual[i] = int(rng.integers(0, 2))
        t_ = lambda a: torch.from_numpy(a)
        self.gt_s, self.gt_e, self.gt_m, self.find = t_(gt_s), t_(gt_e), t_(gt_m), t_(find)
        self.seg_s, self.seg_e, self.seg_m = t_(sg_s), t_(sg_e), t_(sg_m)
        self.diag, self.qual = t_(diag), t_(qual)
        self.find_valid = self.gt_m & (self.find != IGN)
        self.patient = np.arange(N) // per_patient
        self.split = np.zeros(N, np.int64)
        self.iou = boundary_iou(self.seg_s, self.seg_e, self.seg_m, self.gt_s, self.gt_e, self.gt_m)
        self.y2 = self.iou >= IOU_TAU
        self.y2_def = self.gt_m.any(1)

    def idx(self, which):
        return np.flatnonzero(self.split == which)


def _data():
    return SynthData()


def test_sample_candidates_never_returns_the_detector():
    data = _data()
    gen = torch.Generator(); gen.manual_seed(0)
    it = torch.arange(6)
    cands = R.candidates(data, it, gen, n_perturb=M.N_PERTURB)
    assert len(cands) == 31 and cands[0][3] == 0
    s, e, m, idx = M.sample_candidates(cands, 4, gen)
    assert s.shape == (24, data.cfg['max_seg']) and e.shape == s.shape and m.shape == s.shape
    assert idx.shape == (4, 6) and int(idx.min()) >= 1 and int(idx.max()) <= 30
    S, E, Mm, K = M.stack_cands(cands)
    assert S.shape == (6, 31, data.cfg['max_seg']) and K.tolist().count(4) == 16
    # draw-major order: row k*B + b is candidate idx[k, b] of recording b
    for k in range(4):
        for b in range(6):
            assert torch.equal(s[k * 6 + b], S[b, idx[k, b]])
    ps, pe, pm, pk = M.pick(cands, torch.tensor([0, 30, 1, 2, 3, 15]))
    assert torch.equal(ps[0], data.seg_s[0]) and pk.tolist()[1] == 4


def test_agreement_label_is_one_for_the_annotation_itself():
    data = _data()
    it = torch.arange(data.N)
    y = M.agreement_label(data, it, data.gt_s, data.gt_e, data.gt_m)
    assert torch.allclose(y, torch.ones_like(y))
    assert torch.allclose(M.agreement_label(data, it, data.seg_s, data.seg_e, data.seg_m), data.iou)


def test_every_scorer_cell_trains_scores_and_routes_the_audio_zeroing():
    data = _data()
    tr = np.arange(16)
    gen = torch.Generator(); gen.manual_seed(1)
    it = torch.arange(16, 24)
    cands = R.candidates(data, it, gen, n_perturb=M.N_PERTURB)
    scorers = M.train_all_scorers(data, tr, seed=3, hp=HP_FAST)
    assert set(scorers) == set(M.SCORER_ARMS)
    scores = M.score_all(scorers, data, it, cands)
    for arm, sc in scores.items():
        assert sc.shape == (8, 31) and torch.isfinite(sc).all(), arm
    # score_all must route the zero-audio flag: the geometry twin ignores the frames, SC does not
    data.F = torch.randn_like(data.F.float()).half()
    scores2 = M.score_all(scorers, data, it, cands)
    assert torch.allclose(scores['SCgeom'], scores2['SCgeom'])
    assert not torch.allclose(scores['SC'], scores2['SC'])


def test_same_seed_gives_identical_initial_weights_regardless_of_global_rng():
    data = _data()
    tr = np.arange(16)
    torch.manual_seed(123)
    m1, _, _ = M.train_scorer(data, tr, 5, target='bin', cands=False, hp=dict(HP_FAST, epochs=1))
    torch.manual_seed(999)
    m2, _, _ = M.train_scorer(data, tr, 5, target='bin', cands=False, hp=dict(HP_FAST, epochs=1))
    for a, b in zip(m1.parameters(), m2.parameters()):
        assert torch.allclose(a, b)


def test_training_blocks_are_aligned_with_their_recordings_and_labels():
    """One training step with batch = all recordings: the frames fed to the network are the
    recordings' frames repeated once per block (real, 4 perturbations, 4 candidates) and the real
    block's continuous targets are exactly data.iou of those recordings."""
    data = _data()
    tr = np.arange(8)
    seen = {}
    orig_fwd = V.SegNet.forward
    orig_bce = M.F.binary_cross_entropy_with_logits

    def fwd(self, stats, frames=None, chan=None):
        seen['frames'] = frames.clone(); seen['stats'] = stats.clone()
        return orig_fwd(self, stats, frames, chan)

    def bce(logit, tgt):
        seen['tgt'] = tgt.clone()
        return orig_bce(logit, tgt)
    V.SegNet.forward = fwd
    M.F.binary_cross_entropy_with_logits = bce
    try:
        M.train_scorer(data, tr, 7, target='cont', cands=True, hp=dict(HP_FAST, epochs=1, batch=8))
    finally:
        V.SegNet.forward = orig_fwd
        M.F.binary_cross_entropy_with_logits = orig_bce
    B, rep = 8, 1 + V.HP_SEG['syn_per_real'] + M.CANDS_PER_REAL
    assert seen['frames'].shape[0] == rep * B and seen['tgt'].shape[0] == rep * B
    # the training order is a permutation of tr; recover it from the real block's frames
    order = [int(((data.F.float() - seen['frames'][r].float()).abs().sum((1, 2))).argmin()) for r in range(B)]
    assert sorted(order) == list(tr)
    for r in range(rep * B):
        assert torch.equal(seen['frames'][r], data.F[order[r % B]])
    assert torch.allclose(seen['tgt'][:B], data.iou[torch.tensor(order)], atol=1e-6)
    assert float(seen['tgt'].min()) >= 0.0 and float(seen['tgt'].max()) <= 1.0


def test_adjudicate_rules():
    d_det = np.array([0, 0, 1, 2, 1, 2])
    d_rep = np.array([0, 1, 0, 1, 2, 0])
    ev = np.array([[0.5, 0.3, 0.2],      # agreement: unchanged
                   [0.2, 0.7, 0.1],      # disagreement, evidence prefers new -> switch
                   [0.6, 0.3, 0.1],      # disagreement, evidence prefers new (0) -> switch
                   [0.1, 0.2, 0.7],      # disagreement, evidence prefers old -> keep
                   [0.1, 0.3, 0.6],      # disagreement, prefers new but no evidence -> keep
                   [0.4, 0.2, 0.4]])     # tie -> keep the detector
    has = np.array([True, True, True, True, False, True])
    out = M.adjudicate(d_det, d_rep, ev, has)
    assert out.tolist() == [0, 1, 0, 2, 1, 2]
    g = M.guard_all(d_det, d_rep, ev, np.array([1, 1, 1, 1, 0, 1]), ev, ev)
    assert g['none'].tolist() == d_rep.tolist() and g['hard'].tolist() == d_det.tolist()
    assert g['sites'].tolist() == [0, 1, 0, 2, 1, 2]
    assert g['cons'].tolist() == [0, 1, 0, 2, 2, 2]        # consensus evidence is always available
    assert set(g) == set(M.GUARDS)


def test_sibling_and_placebo_evidence():
    key = np.array([0, 0, 0, 1, 1, 2])
    post = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
    mp, n = M.sibling_evidence(key, post)
    assert n.tolist() == [2, 2, 2, 1, 1, 0]
    assert np.allclose(mp[0], [0, 0.5, 0.5]) and np.allclose(mp[3], [0, 1, 0]) and np.allclose(mp[5], 0)
    pl = M.placebo_evidence(key, post, seed=0)
    own = {k: post[key == k].mean(0) for k in np.unique(key)}
    for i in range(len(key)):                      # full-mean placebo of a DIFFERENT multi-recording patient
        assert any(np.allclose(pl[i], own[k]) for k in (0, 1) if k != key[i])
    # count-matched: a recording with one sibling receives the mean of exactly one recording of the other patient
    plc = M.placebo_evidence(key, post, seed=0, n_sib=n)
    for i in (3, 4):                               # patient 1 (n_sib = 1) -> one recording of patient 0
        assert any(np.allclose(plc[i], post[j]) for j in (0, 1, 2))
    assert M.macro_recall(np.array([0, 0, 1, 2, IGN]), np.array([0, 1, 1, 0, 0]), IGN) == (0.5 + 1.0 + 0.0) / 3


def test_threshold_rule_edge_cases():
    diffs = {('icbhi', 'Sc', 'Zw', MT.FINDINGS_MET): (0.070, 0.02, 0.12), ('sprsound', 'Sc', 'Zw', MT.FINDINGS_MET): (0.059, -0.01, 0.13),
             ('circor', 'Sc', 'Zw', MT.FINDINGS_MET): (0.015, 0.001, 0.03)}
    thr = MT.thresholds_from_validation(diffs)
    assert thr['icbhi'] == dict(qualifies=True, t=0.03, ci_required=True, val_point=0.07, val_lo=0.02, val_hi=0.12)
    assert thr['sprsound']['qualifies'] and thr['sprsound']['t'] == 0.02 and thr['sprsound']['ci_required'] is False
    # below the +0.02 qualification bar: reported only, no threshold, no CI requirement
    assert thr['circor']['qualifies'] is False and thr['circor']['t'] is None and thr['circor']['ci_required'] is False
    thr2 = MT.thresholds_from_validation({('icbhi', 'Sc', 'Zw', MT.FINDINGS_MET): (0.020, 0.001, 0.04)})
    assert thr2['icbhi']['qualifies'] and thr2['icbhi']['t'] == 0.01 and thr2['icbhi']['ci_required'] is True
    thr3 = MT.thresholds_from_validation({('icbhi', 'Sc', 'Zw', MT.FINDINGS_MET): (-0.10, -0.20, -0.01)})
    assert thr3['icbhi']['qualifies'] is False


def _run_synth(tmp, seed=1):
    data = _data()
    clf = Clf(data.cfg)
    torch.manual_seed(0)
    tr, ev = np.arange(12), np.arange(12, 24)
    out_path = os.path.join(tmp, 'dev', 'method_icbhi_audioset_seed%d.npz' % seed)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    RM.run_seed(data, seed, tr, ev, out_path, clf=clf, hp=HP_FAST, batch=8)
    return data, out_path


def test_runner_end_to_end_and_npz_invariants():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        data, path = _run_synth(tmp, seed=42)
        z = np.load(path)
        n = 12
        assert int(z['n_cand']) == 31 and z['cand_iou'].shape == (n, 31) and z['cand_deliv'].shape == (n, 31)
        assert list(z['arms']) == list(M.SEG_ARMS) and list(z['guards']) == list(M.GUARDS)
        ar = np.arange(n)
        assert np.allclose(z['detector_iou'], z['cand_iou'][:, 0]) and (z['detector_kind'] == 0).all()
        assert np.allclose(z['oracle_iou'], 1.0)
        for arm in M.SEG_ARMS:
            assert (z[f'{arm}_diag_none'] == z[f'{arm}_diag']).all()
            assert (z[f'{arm}_dpred_hard'] == z['detector_dpred']).all()
            nos = z['n_sib'] == 0
            assert (z[f'{arm}_dpred_sites'][nos] == z['detector_dpred'][nos]).all()
            assert (z[f'{arm}_dpred_placebo'][nos] == z['detector_dpred'][nos]).all()
            # a guarded label is always one of the two chains' labels
            assert ((z[f'{arm}_dpred_sites'] == z['detector_dpred']) | (z[f'{arm}_dpred_sites'] == z[f'{arm}_dpred'])).all()
            if arm != 'oracle':
                # the arm's recorded outcomes are those of one of its candidates
                assert all(z[f'{arm}_deliv'][i] in z['cand_deliv'][i] for i in ar)
                assert all(z[f'{arm}_iou'][i] in z['cand_iou'][i] for i in ar)
        assert (z['has_diag'] == (z['diag_true'] != IGN)).all()
        assert (z['SC_ncyc'] >= 0).all() and z['SC_kind'].max() <= 4
        RM.summarize(data, dict(z), 'SYNTH')


def test_freeze_gate_refuses_without_thresholds_or_frozen_prereg():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        old = dict(os.environ)
        try:
            os.environ['PV3_PREREG'] = os.path.join(tmp, 'PREREGISTRATION.md')
            open(os.environ['PV3_PREREG'], 'w').write('# Part 3 (DRAFT 2026-10-06)\n')
            RM.ROOT = tmp
            try:
                RM.freeze_gate()
                assert False, 'gate passed without thresholds'
            except SystemExit:
                pass
            os.makedirs(os.path.join(tmp, 'paper_out'))
            json.dump({'icbhi': {'t': 0.02}}, open(os.path.join(tmp, 'paper_out', 'method_thresholds.json'), 'w'))
            try:
                RM.freeze_gate()
                assert False, 'gate passed with a DRAFT pre-registration'
            except SystemExit:
                pass
            open(os.environ['PV3_PREREG'], 'w').write('# Part 3 (FROZEN 2026-10-07 10:00)\n')
            try:
                RM.freeze_gate()
                assert False, 'gate passed with Part 4 still DRAFT (the two parts read the test split together)'
            except SystemExit:
                pass
            open(os.environ['PV3_PREREG'], 'w').write('# Part 3 (FROZEN 2026-10-07 10:00)\n# Part 4 (FROZEN 2026-10-07 11:00)\n')
            json.dump({'circor_e6_confirmatory': True}, open(os.path.join(tmp, 'paper_out', 'edt_thresholds.json'), 'w'))
            RM.freeze_gate()
        finally:
            os.environ.clear(); os.environ.update(old)


def test_tables_dev_then_test_and_placeholder_macro_set():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        old = dict(os.environ)
        try:
            data, path = _run_synth(tmp, seed=42)
            # the dev run is seed 42 only; a second seed in dev/ must be ignored by the threshold step
            shutil.copy(path, path.replace('seed42', 'seed7'))
            os.makedirs(os.path.join(tmp, 'test'), exist_ok=True)
            for ds in ('icbhi', 'sprsound', 'circor'):           # the test split needs all three datasets
                shutil.copy(path, os.path.join(tmp, 'test', 'method_%s_audioset_seed42.npz' % ds))
                shutil.copy(path, os.path.join(tmp, 'test', 'method_%s_audioset_seed123.npz' % ds))
            os.environ['PV3_ROOT'] = tmp
            os.environ['PV3_PREREG'] = os.path.join(tmp, 'PREREGISTRATION.md')
            MT.TEST_SEEDS = (42, 123)                          # the synthetic test set has two seeds
            out = os.path.join(tmp, 'paper_out')
            # test mode must refuse to run before the dev thresholds exist
            try:
                MT.main([out, 'test'])
                assert False, 'test mode ran without thresholds'
            except SystemExit:
                pass
            MT.main([out, 'dev'])
            thr = json.load(open(os.path.join(out, 'method_thresholds.json')))
            assert set(thr) == {'icbhi'} and 'qualifies' in thr['icbhi']
            summ = json.load(open(os.path.join(out, 'method_summary.json')))
            assert summ['icbhi']['seeds'] == 1                     # seed 7 ignored in dev mode
            assert not any(h['ok'] for h in summ['hypotheses'])    # incomplete dataset set can never pass
            # test mode: refuse an unfrozen or mismatching pre-registration, then run
            # fixed thresholds so the frozen-text checks are exercised deterministically
            thr = {'icbhi': dict(qualifies=True, t=0.02, ci_required=False, val_point=0.05, val_lo=-0.01, val_hi=0.1),
                   'sprsound': dict(qualifies=False, t=None, ci_required=False, val_point=0.002, val_lo=-0.03, val_hi=0.03),
                   'circor': dict(qualifies=True, t=0.01, ci_required=False, val_point=0.02, val_lo=-0.001, val_hi=0.04)}
            json.dump(thr, open(os.path.join(out, 'method_thresholds.json'), 'w'))
            good = 'ICBHI t = 0.02 (CI required: no); SPRSound M5: reported; CirCor t = 0.01 (CI required: no)'
            open(os.environ['PV3_PREREG'], 'w').write('# Part 3 (DRAFT)\n' + good + '\n')
            try:
                MT.main([out, 'test'])
                assert False, 'test mode ran on a DRAFT pre-registration'
            except SystemExit:
                pass
            open(os.environ['PV3_PREREG'], 'w').write('# Part 3 (FROZEN now)\n' + good.replace('t = 0.01', 't = 0.03') + '\n')
            try:
                MT.main([out, 'test'])
                assert False, 'test mode ran with a threshold mismatch'
            except SystemExit:
                pass
            open(os.environ['PV3_PREREG'], 'w').write('# Part 3 (FROZEN now)\n' + good + '\n')
            MT.main([out, 'test'])
            for f in ('tab_method.tex', 'numbers_method.tex', 'prereg_method_rows.tex', 'method_summary.json'):
                assert os.path.exists(os.path.join(out, f)), f
            lines = [l for l in open(os.path.join(out, 'numbers_method.tex')) if l.strip()]
            real = [l.split('{')[1].split('}')[0].lstrip('\\') for l in lines]
            assert all('?' not in l for l in lines)
            assert any(n.startswith('SprsoundMethodScG') for n in real)
            rows = open(os.path.join(out, 'prereg_method_rows.tex')).read()
            assert rows.count('\\\\') == 4
            summ = json.load(open(os.path.join(out, 'method_summary.json')))
            assert summ['icbhi']['seeds'] == 2 and [h['h'] for h in summ['hypotheses']] == ['M1', 'M3', 'M4', 'M5']
            # placeholder defines a superset of every real macro
            ph = os.path.join(tmp, 'ph')
            MT.main([ph, 'placeholder'])
            names = [l.split('{')[1].split('}')[0].lstrip('\\') for l in open(os.path.join(ph, 'numbers_method.tex')) if l.strip()]
            assert set(real) <= set(names), set(real) - set(names)
            assert len(set(names)) == len(names)
        finally:
            os.environ.clear(); os.environ.update(old)


if __name__ == '__main__':
    import inspect
    fns = [f for n, f in sorted(globals().items()) if n.startswith('test_') and inspect.isfunction(f)]
    for f in fns:
        f()
        print('ok', f.__name__)
    print('ALL TESTS PASSED (%d)' % len(fns))
