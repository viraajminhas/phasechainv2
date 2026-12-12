"""CPU unit tests for Part 4 (pv3/edt.py, run_edt.py, make_edt_tables.py) on synthetic tensors.

run:  python -m pytest tests/test_edt_cpu.py -q
"""
import hashlib
import glob
import json
import os
import shutil
import sys
import tempfile
import time

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from layout import locate as _loc  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pv3.data import IGN, IOU_TAU, boundary_iou           # noqa: E402
from pv3 import edt as E                                 # noqa: E402
from pv3 import repair as R                              # noqa: E402
from pv3 import method as M                              # noqa: E402
from pv3.clf import Clf                                  # noqa: E402
import run_method as RM                                  # noqa: E402
import run_edt as RE                                     # noqa: E402
import make_edt_tables as ET                             # noqa: E402
import make_method_tables as MT                          # noqa: E402
from test_method_cpu import SynthData, HP_FAST           # noqa: E402

REC_FAST = dict(E.REC, epochs=2, batch=8, warmup=1, folds=2)


class SynthDataGold(SynthData):
    """SynthData plus the annotated-cycle classifier inputs the gold path needs (Cmean, phase)."""

    def __init__(self, **kw):
        super().__init__(**kw)
        it = torch.arange(self.N)
        C, phase, mask = R.pool_cycles(self, it, self.gt_s, self.gt_e, self.gt_m)
        self.Cmean, self.phase = C.half(), phase
        assert torch.equal(mask, self.gt_m)


def _data():
    return SynthDataGold()


def test_iou_labels_follow_the_delivered_rule():
    data = _data()
    it = torch.arange(data.N)
    lab = E.assign_find_labels(data, it, data.gt_s, data.gt_e, data.gt_m)
    exp = data.find.clone(); exp[~data.find_valid] = IGN
    assert torch.equal(lab, exp)
    # a cycle far from every annotated cycle gets IGN
    s = torch.full_like(data.gt_s, -1.0); e = torch.full_like(data.gt_e, -1.0); m = torch.zeros_like(data.gt_m)
    s[:, 0], e[:, 0], m[:, 0] = data.cfg['window'] - 0.02, data.cfg['window'], True
    assert (E.assign_find_labels(data, it, s, e, m) == IGN).all()
    # every non-IGN label equals the label of an annotated cycle it overlaps at IoU >= 0.5 (split halves included)
    gen = torch.Generator(); gen.manual_seed(0)
    cands = R.candidates(data, it[:8], gen, n_perturb=M.N_PERTURB)
    for cs, ce, cm, kind in cands:
        G = data.cfg['max_gt']
        s2, e2, m2 = R._sort_cycles(cs, ce, cm)
        s2, e2, m2 = R._pad_to(s2, G, -1.0), R._pad_to(e2, G, -1.0), R._pad_to(m2, G, False)
        lab = E.assign_find_labels(data, it[:8], s2, e2, m2)
        for b in range(8):
            for g in range(G):
                if lab[b, g] == IGN:
                    continue
                inter = (torch.minimum(e2[b, g], data.gt_e[b]) - torch.maximum(s2[b, g], data.gt_s[b])).clamp(min=0)
                union = (data.gt_e[b] - data.gt_s[b]) + (e2[b, g] - s2[b, g]) - inter
                iou = torch.where(data.gt_m[b], inter / union.clamp(min=1e-6), torch.zeros_like(inter))
                j = int(iou.argmax())
                assert iou[j] >= IOU_TAU and data.find[b, j] == lab[b, g]


def test_grid_and_jitter_views():
    data = _data()
    it = torch.arange(6)
    K = E.grid_k(data, np.arange(12))
    med = float(data.gt_m[:12].sum(1).float().median())
    assert K == max(1, min(int(round(med)), data.cfg['max_gt']))
    s, e, m = E.grid_cells(data, it, K)
    assert s.shape == (6, K) and m.all() and torch.allclose(s[:, 0], torch.zeros(6)) and torch.allclose(e[:, -1], torch.full((6,), data.cfg['window']))
    assert torch.allclose(e[:, :-1], s[:, 1:])                                # the cells tile the window exactly
    gen = torch.Generator(); gen.manual_seed(0)
    a0 = boundary_iou(*E.jitter_gold(data, it, 0.0, gen), data.gt_s[it], data.gt_e[it], data.gt_m[it])
    a1 = boundary_iou(*E.jitter_gold(data, it, 0.5, gen), data.gt_s[it], data.gt_e[it], data.gt_m[it])
    assert torch.allclose(a0, torch.ones_like(a0)) and a1.mean() < 0.95
    # the jitter target excludes recordings without detector cycles (SynthData: the first two)
    mt = E.match_jitter_sigma(data, np.arange(12), seed=0, grid=(0.05, 0.3, 1.0), batch=6)
    mt2 = E.match_jitter_sigma(data, np.arange(2, 12), seed=0, grid=(0.05, 0.3, 1.0), batch=6)
    assert mt['n_recordings'] == 10 and abs(mt['target'] - mt2['target']) < 1e-9
    assert mt['sigma'] in (0.05, 0.3, 1.0) and len(mt['hist_target']) == 10 and 0 <= mt['valid_label_share'] <= 1
    for variant, vp in (('det', None), ('edt', None), ('jit', {'sigma': 0.3}), ('grid', {'K': K})):
        C, phase, mask, tgt = E.view_batch(data, it, variant, gen, vp)
        G = data.cfg['max_gt']
        assert C.shape == (6, G, 768) and phase.shape == (6, G) and mask.shape == (6, G) and tgt.shape == (6, G)
        assert ((tgt == IGN) | mask).all()
    # the det view equals the executed-cascade inputs (detector cycles pooled as _pool_seg does)
    C, phase, mask, _ = E.view_batch(data, it, 'det', gen, None)
    C2, phase2, mask2 = R.pool_cycles(data, it, data.seg_s[it], data.seg_e[it], data.seg_m[it])
    assert torch.allclose(C, C2) and torch.equal(phase, phase2) and torch.equal(mask, mask2)
    vw = E.view_weights()
    assert abs(sum(vw.values()) - 1.0) < 1e-9 and abs(vw['detector'] - 0.5 / 31) < 1e-9


def test_training_variants_mixture_and_grid_never_sees_a_gold_batch():
    data = _data()
    tr, ev = np.arange(12), np.arange(12, 24)
    K = E.grid_k(data, tr)
    calls = {'gold': 0}
    orig = E.gold_batch

    def spy(d, idx_t):
        calls['gold'] += 1
        return orig(d, idx_t)
    E.gold_batch = spy
    try:
        E.train_variant(data, tr, 3, 2, 'grid', {'K': K}, eval_idx=ev, rec=REC_FAST)
        assert calls['gold'] == 0                                     # grid: p_gold = 0, annotations are labels only
        E.train_variant(data, tr, 3, 2, 'sq', None, eval_idx=ev, rec=REC_FAST)
        assert calls['gold'] > 0
    finally:
        E.gold_batch = orig
    for variant, vp in (('det', None), ('edt', None), ('jit', {'sigma': 0.3})):
        model, curve = E.train_variant(data, tr, 3, 2, variant, vp, eval_idx=ev, rec=REC_FAST)
        assert len(curve) == 2 and all(np.isfinite(curve))
        l1 = E.eval_loss_mixture(model, data, ev, variant, vp, seed=5)
        l2 = E.eval_loss_mixture(model, data, ev, variant, vp, seed=5)
        assert l1 == l2
    info = E.select_epoch_variant(data, 'edt', None, seed=1, rec=REC_FAST)
    assert info['e_star'] in (1, 2) and info['p_gold'] == 0.5 and info['variant'] == 'edt'
    acc = RE.detector_executed_accuracy(model, data, ev, fixed_view=RE.fixed_view_for('grid', {'K': K}))
    assert 0.0 <= acc <= 1.0
    gf = E.geometry_floor(data, tr, ev)
    assert all(0 <= v <= 1 or np.isnan(v) for v in gf.values())
    ho = E.heldout_family_accuracy(model, data, ev, batch=8)
    assert 0.0 <= ho <= 1.0


def _run_variants(tmp, const=1):
    data = _data()
    tr, ev = np.arange(12), np.arange(12, 24)
    sp = os.path.join(tmp, 'out', 'scorers_icbhi_audioset_test_seed42.pt')
    scorers = M.train_all_scorers(data, tr, 42, hp=HP_FAST)
    RM.save_scorers(scorers, sp)
    loaded = RM.load_scorers(sp, data)
    K = E.grid_k(data, tr)
    paths = {}
    for variant in E.VARIANTS:
        torch.manual_seed(0)
        clf = Clf(data.cfg)
        op = RE.out_path_for(os.path.join(tmp, 'test'), 'icbhi', 'audioset', 42, variant)
        os.makedirs(os.path.dirname(op), exist_ok=True)
        RM.run_seed(data, 42, tr, ev, op, clf=clf, scorers=loaded, batch=8, const_label=const,
                    fixed_view=RE.fixed_view_for(variant, {'K': K}))
        paths[variant] = op
    return data, paths, scorers, loaded


def test_variants_are_paired_saved_scorers_reload_and_part3_files_are_untouched():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        p3 = os.path.join(tmp, 'test', 'method_icbhi_audioset_seed42.npz')
        os.makedirs(os.path.dirname(p3)); open(p3, 'wb').write(b'part3')
        before = hashlib.sha256(open(p3, 'rb').read()).hexdigest()
        data, paths, scorers, loaded = _run_variants(tmp)
        assert hashlib.sha256(open(p3, 'rb').read()).hexdigest() == before          # never written by Part 4
        assert os.path.basename(paths['sq']) == 'method_icbhi_audioset-sq_seed42.npz'
        Z = {v: np.load(p) for v, p in paths.items()}
        z0 = Z['sq']
        for v, z in Z.items():
            assert (z['idx'] == z0['idx']).all() and np.allclose(z['cand_iou'], z0['cand_iou'])
            assert (z['cand_kind'] == z0['cand_kind']).all() and (z['SC_kind'] == z0['SC_kind']).all()
            assert (z['random_kind'] == z0['random_kind']).all()
            assert (z['const_dpred'] == 1).all() and (z['const_diag'] == (z['diag_true'] == 1)).all()
        # the grid head is executed on the same fixed grid for every arm
        zg = Z['grid']
        for arm in M.SEG_ARMS:
            assert (zg[f'{arm}_dpred'] == zg['detector_dpred']).all()
        # saved scorers reload to identical scores
        gen = torch.Generator(); gen.manual_seed(1)
        it = torch.arange(12, 20)
        cands = R.candidates(data, it, gen, n_perturb=M.N_PERTURB)
        a = M.score_all(scorers, data, it, cands); b = M.score_all(loaded, data, it, cands)
        for arm in a:
            assert torch.allclose(a[arm], b[arm], atol=1e-6)
        # the constant label depends on the training indices only
        assert RM.constant_label(data, np.arange(12)) == RM.constant_label(data, np.arange(12))
        d2 = _data(); d2.diag[12:] = 2
        assert RM.constant_label(d2, np.arange(12)) == RM.constant_label(data, np.arange(12))


def test_part4_freeze_gate():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        old = dict(os.environ)
        try:
            os.environ['PV3_PREREG'] = os.path.join(tmp, 'PREREGISTRATION.md')
            RE.ROOT = tmp
            os.makedirs(os.path.join(tmp, 'paper_out')); os.makedirs(os.path.join(tmp, 'test'))
            open(os.environ['PV3_PREREG'], 'w').write('# Part 4 (DRAFT 2026-10-06)\n')
            for setup in (lambda: None,
                          lambda: open(os.environ['PV3_PREREG'], 'w').write('# Part 4 (FROZEN 2030-01-01 00:00)\n')):
                setup()
                try:
                    RE.freeze_gate_p4(); assert False, 'gate passed'
                except SystemExit:
                    pass
            json.dump({'circor_e6_confirmatory': True}, open(os.path.join(tmp, 'paper_out', 'edt_thresholds.json'), 'w'))
            # a Part-3 test file older than the freeze: refused
            old_file = os.path.join(tmp, 'test', 'method_icbhi_audioset_seed42.npz'); open(old_file, 'wb').write(b'x')
            try:
                RE.freeze_gate_p4(test_dir=os.path.join(tmp, 'test')); assert False, 'gate passed with a pre-freeze test file'
            except SystemExit:
                pass
            os.remove(old_file)
            open(os.environ['PV3_PREREG'], 'w').write('# Part 4 (FROZEN 2000-01-01 00:00)\n')
            RE.freeze_gate_p4(test_dir=os.path.join(tmp, 'test'))
            time.sleep(0.01)
        finally:
            os.environ.clear(); os.environ.update(old)


def test_edt_tables_scoring_and_placeholder():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        old = dict(os.environ)
        try:
            data, paths, _, _ = _run_variants(tmp)
            for ds in ('sprsound', 'circor'):
                for v, p in paths.items():
                    shutil.copy(p, p.replace('icbhi', ds))
            os.environ['PV3_ROOT'] = tmp
            os.environ['PV3_PREREG'] = os.path.join(tmp, 'PREREGISTRATION.md')
            out = os.path.join(tmp, 'paper_out')
            ET.N_SEEDS_TEST = len(paths['sq']) if isinstance(paths['sq'], list) else len(glob.glob(paths['sq'].replace('seed42', 'seed*')))
            ET.TEST_SEEDS = tuple(sorted(int(f.rsplit('seed', 1)[1][:-4]) for f in
                                         glob.glob(os.path.join(tmp, 'test', 'method_icbhi_audioset-sq_seed*.npz'))))
            for ds in ('icbhi', 'sprsound', 'circor'):                       # the jitter-match record edt_train.bat writes
                json.dump({'e_star': 3, 'sigma': 0.1, 'variant': 'jit', 'jit_match': {'sigma': 0.1, 'target': 0.30, 'achieved': 0.31}},
                          open(os.path.join(tmp, 'out', f'estar_{ds}_audioset_jit.json'), 'w'))
            # the Part-3 loader must never pick up the tagged Part-4 files
            assert not any('-sq_' in f or '-edt_' in f for f in glob.glob(os.path.join(tmp, 'test', 'method_icbhi_audioset_seed*.npz')))
            # test mode refuses without the dev thresholds, then on a DRAFT Part 4, then on a status mismatch
            try:
                ET.main([out, 'test']); assert False
            except SystemExit:
                pass
            # dev mode on the same files (copied as seed 42 dev files)
            for ds in ('icbhi', 'sprsound', 'circor'):
                for v in E.VARIANTS:
                    src = paths[v].replace('icbhi', ds)
                    dst = os.path.join(tmp, 'dev', os.path.basename(src))
                    os.makedirs(os.path.dirname(dst), exist_ok=True); shutil.copy(src, dst)
            ET.main([out, 'dev'])
            thr = json.load(open(os.path.join(out, 'edt_thresholds.json')))
            assert 'jit_match' in thr
            h = ET.scoring_hash()
            open(os.environ['PV3_PREREG'], 'w').write('# Part 4 (DRAFT)\nscoring hash %s\n' % h)
            try:
                ET.main([out, 'test']); assert False                       # DRAFT refused
            except SystemExit:
                pass
            open(os.environ['PV3_PREREG'], 'w').write('# Part 4 (FROZEN now)\nscoring hash 000000000000\n')
            try:
                ET.main([out, 'test']); assert False                       # wrong scoring hash refused
            except SystemExit:
                pass
            open(os.environ['PV3_PREREG'], 'w').write('# Part 4 (FROZEN now)\nscoring hash %s\n' % h)
            ET.main([out, 'test'])
            for f in ('tab_edt.tex', 'numbers_edt.tex', 'prereg_edt_rows.tex', 'edt_summary.json'):
                assert os.path.exists(os.path.join(out, f)), f
            lines = [l for l in open(os.path.join(out, 'numbers_edt.tex')) if l.strip()]
            real = [l.split('{')[1].split('}')[0].lstrip('\\') for l in lines]
            assert all('?' not in l for l in lines) and 'SprsoundEdtEdtDetSqDetDiag' in real and 'SprsoundEdtEdtDetSqDetMacroLo' in real
            assert open(os.path.join(out, 'prereg_edt_rows.tex')).readline().strip() == '% mode=test'
            summ = json.load(open(os.path.join(out, 'edt_summary.json')))
            assert [h['h'] for h in summ['hypotheses']] == ['E1', 'E2', 'E3', 'E5']
            assert set(summ['readings']) == {'E2b', 'E2c', 'E2d', 'E4', 'E6', 'E7'}
            # identical heads (same random init): E2's search-space contrast is zero, so E2 must fail; E3 must hold
            assert not [h for h in summ['hypotheses'] if h['h'] == 'E2'][0]['ok']
            assert [h for h in summ['hypotheses'] if h['h'] == 'E3'][0]['ok']
            rows = open(os.path.join(out, 'prereg_edt_rows.tex')).read()
            assert rows.count('\\\\') == 10
            ph = os.path.join(tmp, 'ph')
            ET.main([ph, 'placeholder'])
            names = [l.split('{')[1].split('}')[0].lstrip('\\') for l in open(os.path.join(ph, 'numbers_edt.tex')) if l.strip()]
            assert set(real) <= set(names), set(real) - set(names)
            assert len(set(names)) == len(names) and not (set(names) & set(MT.all_macro_names()))
        finally:
            os.environ.clear(); os.environ.update(old)


if __name__ == '__main__':
    import inspect
    fns = [f for n, f in sorted(globals().items()) if n.startswith('test_') and inspect.isfunction(f)]
    for f in fns:
        f(); print('ok', f.__name__)
    print('ALL TESTS PASSED (%d)' % len(fns))
