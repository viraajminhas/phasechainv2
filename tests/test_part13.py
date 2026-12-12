"""Part 13 tests: hash coverage of the import closure, Part-10 seeding of the target taggers, the ICBHI split rules, the
weak segmenter's fixed keep mask, contrast and decision algebra, the scorer's gate, completeness, refusals, one-read
marker and manifest, the fixed sequence, and the tables.
  python tests/test_part13.py"""
import ast
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, 'tests'))
from layout import locate as _loc  # noqa: E402
import part13_gate as GATE      # noqa: E402
import score_part13 as SC       # noqa: E402
from test_part10 import local_imports   # noqa: E402

NS, NL = SC.NS, SC.NL


def test_hash_covers_import_closure():
    todo = ['run_mca.py', 'score_part13.py', 'make_part13_tables.py', 'make_part13_rehearsal.py', 'freeze_part13.py', 'build_icbhi_rec.py']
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
    a, b = calls('run_mca.py', 'run_one'), calls('run_alloc.py', 'train_grid')
    assert a['patient_folds'] == b['patient_folds']
    assert a['nested_subsets'] == b['nested_subsets']
    assert [x.replace('10000 * g + 10', 'salt + 10').replace('10000 * g + 50', 'salt + 50') for x in a['crossfit_models']] == b['crossfit_models']


class FakeData:
    def __init__(self):
        rng = np.random.default_rng(0)
        self.patient = np.repeat(np.arange(60), 3)
        self.split = np.where(self.patient < 20, 2, np.where(self.patient % 7 == 0, 1, 0))
        self.N = len(self.patient)

    def idx(self, which):
        return np.where(self.split == which)[0]


def test_icbhi_splits():
    import run_mca as RM
    data = FakeData(); seen = []
    for g in range(5):
        fit, dev, out = RM.icbhi_splits(data, g)
        assert not set(data.patient[fit]) & set(data.patient[out])
        assert not np.isin(out, data.idx(1)).any() and np.isin(dev, data.idx(1)).all()
        seen += out.tolist()
    val_p = set(data.patient[data.idx(1)])
    pool = [i for i in range(data.N) if data.split[i] != 1 and data.patient[i] not in val_p]
    assert sorted(seen) == pool, 'every eligible row is an outcome exactly once'


def test_weak_keep_fixed():
    import hashlib
    rid, u = '101_1b1_Al_sc_Meditron', 3
    k = int(hashlib.md5(('part13weak_%s_%d' % (rid, u)).encode()).hexdigest(), 16) % 100 < 10
    src = open(_loc(HERE, 'run_mca.py'), encoding='utf-8').read()
    assert "'part13weak_%s_%d' % (rid, u)" in src and 'WEAK_KEEP = 10' in src and isinstance(k, bool)


def synth(seed, h, mode='pass', n=40, C=4):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, C, n); y[:2] = SC.IGN
    rnd = lambda: rng.integers(0, C, (NS, NL, n))
    near = lambda p: np.where(rng.random(n) < p, y, (y + 1) % C)
    z = dict(idx=np.arange(n), patient=np.repeat(np.arange(n // 4), 4) + 100 * (seed % 7), split=np.zeros(n, int), y=y, const=0,
             part13_hash=h, n_pilot=np.array([5, 6]), n_const_p=np.array(0), seg_f1=np.linspace(0.3, 0.7, NS),
             lab_type_acc=np.linspace(0.5, 0.9, NL), p00=rng.random((NS, NL, n, C)).astype(np.float32))
    for k in SC.KEYS:
        z[k] = rnd()
    if mode == 'pass':
        z['v00'][0, 0] = near(0.5); z['v00'][6, 0] = near(0.5); z['v00'][0, 5] = near(0.9)
        z['v01'][0, 0] = z['v00'][0, 0].copy(); z['v10'][0, 0] = near(0.6)              # textbook names boundaries (wrongly)
        z['v01r'][0, 0] = near(0.95); z['v10r'][0, 0] = near(0.55); z['v01r_own'][0, 0] = near(0.45)
        z['v01r_p'][0, 0] = near(0.92); z['v10r_p'][0, 0] = near(0.55)
        z['v00'][2, 0] = near(0.6); z['v00'][0, 1] = near(0.5)                           # the retraining pilot names boundaries
        z['v00'][1, 0] = near(0.2); z['v00'][1, 5] = near(0.3)                           # weak segmenter: boundaries pay
        z['v10r'][1, 0] = near(0.9); z['v01r'][1, 0] = near(0.3)
    if mode == 'null':
        z['v00'][0, 5] = z['v00'][6, 0].copy()
    for k in SC.KEYS:                       # second consumer family: the same predictions (tests the plumbing)
        z['g_' + k] = z[k].copy()
    z['g_n_const_p'] = np.array(0)
    ptrue = dict(v00=0.6, v10=0.55, v01=0.5, v01r=0.8 if mode == 'pass' else 0.3, v10r=0.6, v01r_own=0.4, v10r_own=0.5,
                 v01r_p=0.75, v10r_p=0.55)
    yy = np.where(y == SC.IGN, 0, y)
    for k in SC.PKEYS:
        P = np.full((2, n, C), (1 - ptrue[k]) / (C - 1), np.float32); P[:, np.arange(n), yy] = ptrue[k]
        z['pr_' + k] = P; z['g_pr_' + k] = P.copy()
    return z


def test_contrasts_and_decisions():
    z = synth(3, 'x', 'pass'); ok = z['y'] != SC.IGN
    c = lambda k, i, j: (z[k][i, j] == z['y']).astype(float)
    assert np.allclose(SC.contrast(z, z, 'M1')[ok], (c('v00', 0, 5) - c('v00', 6, 0))[ok])
    assert SC.choice(z, 0, 'fixed') == 'seg' and SC.choice(z, 0, 'matched') == 'lab' and SC.choice(z, 0, 'retrain-pilot') == 'seg'
    assert SC.choice(z, 1, 'matched') == 'seg'
    assert np.allclose(SC.contrast(z, z, 'M2')[ok], (c('v00', 0, 5) - c('v00', 6, 0))[ok])
    assert np.allclose(SC.contrast(z, z, 'M5')[ok], (c('v00', 0, 5) - c('v00', 6, 0))[ok])
    assert np.allclose(SC.contrast(z, z, 'M6')[ok], (c('v00', 6, 0) - c('v00', 1, 5))[ok])
    assert np.allclose(SC.contrast(z, z, 'BL')[ok], (c('v01r', 0, 0) - c('v01', 0, 0))[ok])
    assert np.allclose(SC.contrast(z, z, 'BH')[ok], (c('v00', 0, 0) - c('v01r_own', 0, 0))[ok])
    zg = dict(z); zg['g_v00'] = z['v00'].copy(); zg['g_v00'][0, 5] = z['v00'][6, 0]; zg['g_v00'][6, 0] = z['v00'][0, 5]
    assert np.allclose(SC.contrast(zg, zg, 'G2')[ok], (c('v00', 6, 0) - c('v00', 0, 5))[ok]), 'G2 reads the g_ corners'
    assert np.allclose(SC.contrast(z, z, 'GL')[ok], SC.contrast(z, z, 'BL')[ok])
    zd = dict(z); zd['v01r'] = z['v01r'].copy(); zd['v01r'][0, 0] = zd['v00'][0, 0]; zd['v10r'] = z['v10r'].copy(); zd['v10r'][0, 0] = zd['v00'][0, 0]
    assert SC.choice(zd, 0, 'matched') == 'lab', 'ties go to findings'


def test_margin_side():
    rng = np.random.default_rng(0)
    rows = {d: [(1, np.arange(50), np.full(50, -0.005))] for d in SC.DIRS}
    assert SC.T_stat(rows, 500, rng, 'greater', 0.01)['p'] < 0.01
    assert SC.T_stat(rows, 500, rng, 'greater', 0.0)['p'] > 0.9


def run(d, const, out, env):
    return subprocess.run([sys.executable, _loc(HERE, 'score_part13.py'), d, const, out], capture_output=True, text=True, env=env)


def setup(d, seeds):
    os.makedirs(os.path.join(d, 'cf'), exist_ok=True)
    const = os.path.join(d, 'c.json'); json.dump({'run_seeds': {k: seeds for k in SC.DIRS}}, open(const, 'w'))
    prereg = os.path.join(d, 'P.md'); env = dict(os.environ, PV3_PREREG=prereg); env.pop('PV3_CRASHFIX', None)
    open(prereg, 'w').write('# Part 13 (FROZEN 2026-10-01 00:00 -0400): x\nPart-13 hash: %s\nConstants sha256: %s\n' % (GATE.part13_hash(), GATE.sha256(const)))
    return const, prereg, env


def save(d, direction, s, g, zo, zd):
    np.savez_compressed(os.path.join(d, 'cf', 'mca_%s_s%d_g%d_out.npz' % (direction, s, g)), **zo)
    np.savez_compressed(os.path.join(d, 'cf', 'mca_%s_s%d_g%d_dev.npz' % (direction, s, g)), **zd)


def test_gate_refusals_marker_sequence_tables():
    h = GATE.part13_hash()
    with tempfile.TemporaryDirectory() as d:
        const, prereg, env = setup(d, [1, 2]); out = os.path.join(d, 'out')
        for direction in SC.DIRS:
            for s in (1, 2):
                for g in range(5):
                    if (direction, s, g) == ('spr2icbhi', 2, 4):
                        continue
                    save(d, direction, s, g, synth(100 * s + g, h), synth(900 + 100 * s + g, h))
        r = run(d, const, out, env); assert r.returncode != 0 and 'missing' in r.stdout + r.stderr
        save(d, 'spr2icbhi', 2, 4, synth(204, 'wronghash'), synth(1204, h))
        r = run(d, const, out, env); assert r.returncode != 0 and 'hash' in r.stdout + r.stderr
        assert not os.path.exists(os.path.join(d, 'cf', 'SCORED.marker'))
        save(d, 'spr2icbhi', 2, 4, synth(204, h), synth(1204, h))
        r = run(d, const, out, env); assert r.returncode == 0, r.stderr
        S = json.load(open(os.path.join(out, 'part13_summary.json')))
        assert S['tests']['M1']['passed'] and S['tests']['M2']['passed'], S['tests']
        assert len(json.loads(open(os.path.join(d, 'cf', 'SCORED.marker')).read().splitlines()[-1])['manifest']) == 40
        r2 = run(d, const, out, env); assert r2.returncode != 0 and 'already scored' in r2.stdout + r2.stderr


def test_sequence_in_process():
    h = 'x'
    Z = {}
    for direction in SC.DIRS:
        for s in (1, 2):
            for g in range(5):
                Z[direction, s, g] = (synth(100 * s + g + (7 if direction == SC.DIRS[1] else 0), h), synth(900 + 100 * s + g, h))
    res = SC.run_tests(Z, 400, np.random.default_rng(1))
    assert res['M1']['passed'] and res['M2']['passed'] and res['M2']['tested']
    assert list(res) == [k for k, _, _ in SC.TESTS]
    Zn = {k: (synth(k[1] * 10 + k[2], h, 'null'), synth(k[1] * 10 + k[2] + 500, h, 'null')) for k in Z}
    res = SC.run_tests(Zn, 400, np.random.default_rng(1))
    first = SC.TESTS[0][0]
    assert not res[first]['rejected'] and all(not v['tested'] for k, v in res.items() if k != first)
    with tempfile.TemporaryDirectory() as d:
        S = dict(tests=SC.run_tests(Z, 200, np.random.default_rng(2)),
                 readings={k: SC.T_stat(SC.rows_for(Z, k), 100, np.random.default_rng(3)) for k in SC.READINGS + SC.READINGS_G + SC.READINGS_Q},
                 decisions=SC.decision_table(Z), seg_f1={dd: dict(src=0.4, weak=0.2, full=0.7) for dd in SC.DIRS},
                 counts={dd: dict(n_records=40, n_patients=10, n_pilot=[5, 6], n_const_pilot_refits=0) for dd in SC.DIRS})
        for name, (i, j) in (('abn_src', (0, 0)), ('abn_lab', (0, 5)), ('abn_seg', (6, 0)), ('abn_both', (6, 5))):
            S['readings'][name] = SC.T_stat(SC.rows_abn(Z, i, j), 100, np.random.default_rng(4))
        p = os.path.join(d, 's.json'); json.dump(S, open(p, 'w'), default=float)
        t = subprocess.run([sys.executable, _loc(HERE, 'make_part13_tables.py'), p, os.path.join(d, 'n.tex'), os.path.join(d, 'sc.json')],
                           capture_output=True, text=True)
        assert t.returncode == 0, t.stderr
        assert len(json.load(open(os.path.join(d, 'sc.json')))['hypotheses']) == len(SC.TESTS)
        tex = open(os.path.join(d, 'n.tex')).read()
        assert '\\PeMTwoStatus' in tex and '\\PeFindMatchedTrHI' in tex and '\\PeRightRetrainPilotTrSI' in tex
        assert '\\PeGTwo}' in tex and '\\PeQLoStatus' in tex and '\\PeGQHiStatus' in tex and '\\PeFindMatchedGTrHI' in tex
        assert '\\PeCreditLabRefitG' in tex and '\\PeQDstarLabG' in tex


if __name__ == '__main__':
    for k, v in list(globals().items()):
        if k.startswith('test_'):
            v(); print('ok', k)
