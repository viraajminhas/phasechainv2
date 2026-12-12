"""Part 12 tests: hash coverage of the import closure, Part-10 seeding of the target taggers, presence collapse, contrast
algebra, the scorer's gate, completeness, refusals, one-read marker and manifest, and the fixed sequence.
  python tests/test_part12.py"""
import ast
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, 'tests'))
from layout import locate as _loc  # noqa: E402
import part12_gate as GATE      # noqa: E402
import score_part12 as SC       # noqa: E402
from test_part10 import local_imports   # noqa: E402

NO = 6


def test_hash_covers_import_closure():
    todo = ['run_crosspop.py', 'score_part12.py', 'make_part12_tables.py', 'make_part12_rehearsal.py', 'freeze_part12.py']
    seen = set()
    while todo:
        f = todo.pop()
        if f in seen:
            continue
        seen.add(f)
        todo += sorted(local_imports(_loc(HERE, f)))
    missing = sorted(seen - set(GATE.HASHED))
    assert not missing, 'not hashed: %s' % missing
    assert all(os.path.exists(_loc(HERE, f)) for f in GATE.HASHED)


def test_target_taggers_seeded_as_part10():
    def calls(path, fn):
        tree = ast.parse(open(_loc(HERE, path), encoding='utf-8').read())
        f = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == fn)
        out = {}
        for n in ast.walk(f):
            if isinstance(n, ast.Call):
                name = n.func.attr if isinstance(n.func, ast.Attribute) else getattr(n.func, 'id', '')
                if name in ('patient_folds', 'nested_subsets', 'crossfit_models'):
                    out.setdefault(name, []).append(ast.unparse(n).replace('RA.', '').replace('tgt', 'data'))
        return out
    a, b = calls('run_crosspop.py', 'run_one'), calls('run_alloc.py', 'train_grid')
    assert a['patient_folds'] == b['patient_folds']
    assert a['nested_subsets'] == b['nested_subsets']
    assert [x.replace('10000 * g + 10', 'salt + 10').replace('10000 * g + 50', 'salt + 50') for x in a['crossfit_models']] == b['crossfit_models']


def test_collapse():
    import run_crosspop as RCP
    sets = RCP.SETS['sprsound']
    lab = torch.tensor([[2, 0, 5, 0], [0, 0, 0, 0], [6, 0, 0, 0]]); m = torch.tensor([[1, 1, 1, 0], [1, 0, 0, 0], [1, 0, 0, 0]], dtype=torch.bool)
    X = RCP.collapse_labels(lab, m, sets)
    assert X.tolist() == [[1, 1, 1], [0, 0, 0], [1, 1, 1]]
    ul = torch.full((1, 2, 7), -5.0); ul[0, 0, 2] = 5.0; ul[0, 1, 4] = 5.0
    P = RCP.collapse_probs(ul, torch.tensor([[True, True]]), sets)
    assert P[0, 0] > 0.99 and P[0, 1] > 0.99
    P = RCP.collapse_probs(ul, torch.tensor([[True, False]]), sets)
    assert P[0, 0] > 0.99 and P[0, 1] < 0.01
    assert RCP.typ(np.array([0, 1, 4, 6]), sets).tolist() == [0, 2, 1, 3]
    assert RCP.typ(np.array([0, 1, 2, 3]), RCP.SETS['hflung']).tolist() == [0, 1, 2, 3]


def synth(seed, h, mode='pass', n=40, C=4):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, C, n); y[:2] = SC.IGN
    rnd = lambda: rng.integers(0, C, (NO, NO, n))
    near = lambda p: np.where(rng.random(n) < p, y, (y + 1) % C)
    z = dict(idx=np.arange(n), patient=np.repeat(np.arange(n // 4), 4) + 100 * (seed % 7), split=np.zeros(n, int), y=y, const=0,
             part12_hash=h, opts=np.array(SC.KEYS), n_train_S=np.arange(5), n_train_L=np.arange(5), seg_f1=np.linspace(0.4, 0.7, NO),
             lab_type_acc=np.linspace(0.5, 0.9, NO), v00=rnd(), v10=rnd(), v01=rnd(), v01r=rnd(), v11=rnd(), v10r=rnd(), v10r_own=rnd(),
             v01r_own=rnd(), p00=rng.random((NO, NO, n, C)).astype(np.float32))
    if mode == 'pass':
        z['v00'][0, 0] = near(0.5); z['v00'][5, 0] = near(0.5); z['v00'][0, 5] = near(0.9); z['v00'][5, 5] = near(0.9)
        z['v01'][0, 0] = z['v00'][0, 0].copy(); z['v10'][0, 0] = near(0.55); z['v01r'][0, 0] = near(0.95); z['v10r'][0, 0] = near(0.6)
    if mode == 'null':
        z['v00'][0, 5] = z['v00'][5, 0].copy()
    return z


def test_contrasts():
    z = synth(3, 'x'); ok = z['y'] != SC.IGN
    c = lambda k, i, j: (z[k][i, j] == z['y']).astype(float)
    assert np.allclose(SC.contrast(z, z, 'R1')[ok], (c('v00', 0, 5) - c('v00', 5, 0))[ok])
    assert np.allclose(SC.contrast(z, z, 'R2')[ok], ((c('v00', 0, 5) - c('v00', 0, 0)) - (c('v01', 0, 0) - c('v00', 0, 0)))[ok])
    assert np.allclose(SC.contrast(z, z, 'R4')[ok], ((c('v01r', 0, 0) - c('v00', 0, 0)) - (c('v01', 0, 0) - c('v00', 0, 0)))[ok])
    r3 = SC.contrast(z, z, 'R3')[ok]
    assert np.allclose(r3, 0) or np.allclose(r3, (c('v00', 5, 0) - c('v00', 0, 5))[ok])


def run(d, const, out, env):
    return subprocess.run([sys.executable, _loc(HERE, 'score_part12.py'), d, const, out], capture_output=True, text=True, env=env)


def setup(d, seeds):
    os.makedirs(os.path.join(d, 'cf'), exist_ok=True)
    const = os.path.join(d, 'c.json'); json.dump({'run_seeds': {'hf2spr': seeds, 'spr2hf': seeds, 'spr2ext': seeds}}, open(const, 'w'))
    prereg = os.path.join(d, 'P.md'); env = dict(os.environ, PV3_PREREG=prereg); env.pop('PV3_CRASHFIX', None)
    open(prereg, 'w').write('# Part 12 (FROZEN 2026-10-01 00:00 -0400): x\nPart-12 hash: %s\nConstants sha256: %s\n' % (GATE.part12_hash(), GATE.sha256(const)))
    return const, prereg, env


def save(d, direction, s, g, zo, zd):
    np.savez_compressed(os.path.join(d, 'cf', 'crosspop_%s_s%d_g%d_out.npz' % (direction, s, g)), **zo)
    np.savez_compressed(os.path.join(d, 'cf', 'crosspop_%s_s%d_g%d_dev.npz' % (direction, s, g)), **zd)


def test_gate_refusals_marker_sequence():
    h = GATE.part12_hash()
    with tempfile.TemporaryDirectory() as d:
        const, prereg, env = setup(d, [1, 2]); out = os.path.join(d, 'out')
        for direction in SC.DIRS + SC.EXTRA:
            for s in (1, 2):
                for g in range(5):
                    if (direction, s, g) == ('spr2hf', 2, 4):
                        continue                                                    # one file missing
                    save(d, direction, s, g, synth(100 * s + g, h), synth(900 + 100 * s + g, h))
        r = run(d, const, out, env); assert r.returncode != 0 and 'missing' in r.stdout + r.stderr
        save(d, 'spr2hf', 2, 4, synth(204, 'wronghash'), synth(1204, h))
        r = run(d, const, out, env); assert r.returncode != 0 and 'hash' in r.stdout + r.stderr
        assert not os.path.exists(os.path.join(d, 'cf', 'SCORED.marker'))
        save(d, 'spr2hf', 2, 4, synth(204, h), synth(1204, h))
        r = run(d, const, out, env); assert r.returncode == 0, r.stderr
        S = json.load(open(os.path.join(out, 'part12_summary.json')))
        assert S['tests']['R1']['passed'] and S['tests']['R2']['passed'] and S['tests']['R5']['passed'], S['tests']
        assert S['tests']['R2']['dirs'] == ['hf2spr'] and S['tests']['R1']['dirs'] == ['hf2spr', 'spr2hf']
        assert 'r2_both' in S['readings'] and set(S['readings']['r2_both']['per_dir']) == {'hf2spr', 'spr2hf'}
        assert len(json.loads(open(os.path.join(d, 'cf', 'SCORED.marker')).read().splitlines()[-1])['manifest']) == 60
        assert 'R1' in S['readings_ext'] and 'auroc_lab' in S['readings_ext']
        r2 = run(d, const, out, env); assert r2.returncode != 0 and 'already scored' in r2.stdout + r2.stderr
        t = subprocess.run([sys.executable, _loc(HERE, 'make_part12_tables.py'), os.path.join(out, 'part12_summary.json'),
                            os.path.join(d, 'n.tex'), os.path.join(d, 'sc.json')], capture_output=True, text=True)
        assert t.returncode == 0, t.stderr
        assert len(json.load(open(os.path.join(d, 'sc.json')))['hypotheses']) == 5


def test_sequence_stops_at_r1():
    h = GATE.part12_hash()
    with tempfile.TemporaryDirectory() as d:
        const, prereg, env = setup(d, [1])
        for direction in SC.DIRS + SC.EXTRA:
            for g in range(5):
                save(d, direction, 1, g, synth(g, h, 'null'), synth(90 + g, h, 'null'))
        r = run(d, const, os.path.join(d, 'out'), env); assert r.returncode == 0, r.stderr
        T = json.load(open(os.path.join(d, 'out', 'part12_summary.json')))['tests']
        assert not T['R1']['rejected'] and not T['R2']['tested'] and not T['R4']['tested']


if __name__ == '__main__':
    for k, v in list(globals().items()):
        if k.startswith('test_'):
            v(); print('ok', k)
