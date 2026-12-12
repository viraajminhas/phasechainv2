"""Part 14 tests: hash closure, crossfit_two is run_alloc.crossfit_models restricted to two fractions, contrasts, the
scorer's gate, refusals, one-read marker and manifest, the fixed sequence and the tables.
  python tests/test_part14.py"""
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
import part14_gate as GATE      # noqa: E402
import score_part14 as SC       # noqa: E402
from test_part10 import local_imports   # noqa: E402


def test_hash_covers_import_closure():
    todo = ['run_heads14.py', 'score_part14.py', 'make_part14_tables.py', 'make_part14_rehearsal.py', 'freeze_part14.py']
    seen = set()
    while todo:
        f = todo.pop()
        if f in seen:
            continue
        seen.add(f)
        todo += sorted(local_imports(_loc(HERE, f)))
    assert not sorted(seen - set(GATE.HASHED)), sorted(seen - set(GATE.HASHED))
    assert all(os.path.exists(_loc(HERE, f)) for f in GATE.HASHED)


def test_crossfit_two_is_part10_code():
    def body(path, fn):
        tree = ast.parse(open(_loc(HERE, path), encoding='utf-8').read())
        f = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == fn)
        loop = next(n for n in f.body if isinstance(n, ast.For))
        return ast.unparse(loop.body[0]) + ast.unparse(ast.Module(body=loop.body[1:], type_ignores=[]))
    a = body('run_heads14.py', 'crossfit_two').replace('RA.', '')
    b = body('run_alloc.py', 'crossfit_models')
    assert a == b, 'crossfit_two must train exactly what crossfit_models trains for each fraction'


def synth(seed, h, mode='pass', n=40, C=4):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, C, n); y[:2] = SC.IGN
    near = lambda p: np.where(rng.random(n) < p, y, (y + 1) % C)
    z = dict(idx=np.arange(n), patient=np.repeat(np.arange(n // 4), 4) + 100 * (seed % 7), split=np.zeros(n, int), y=y, const=0,
             part14_hash=h, fracs=np.array([0.0625, 1.0]), n_train_S=np.array([3, 40]), estar=np.array([4, 4]),
             estar_files=np.array(['a', 'b']), seg_f1=np.array([0.4, 0.7]))
    if mode == 'pass':
        z['sq_seg'] = np.stack([near(0.4), near(0.6)]); z['lrn_seg_lo'] = near(0.7); z['lrn_seg_hi'] = near(0.75)
        z['lrn1_seg_hi'] = near(0.8); z['sq_orc'] = near(0.9); z['lrn_orc'] = near(0.85); z['lrn1_orc'] = near(0.85)
    else:
        a = near(0.5)
        z['sq_seg'] = np.stack([a, a]); z['lrn_seg_lo'] = a.copy(); z['lrn_seg_hi'] = a.copy(); z['lrn1_seg_hi'] = a.copy()
        z['sq_orc'] = near(0.5); z['lrn_orc'] = near(0.5); z['lrn1_orc'] = near(0.5)
    return z


def test_contrasts():
    z = synth(3, 'x'); ok = z['y'] != SC.IGN
    c = lambda k, i=None: ((z[k] if i is None else z[k][i]) == z['y']).astype(float)
    assert np.allclose(SC.contrast(z, 'H1')[ok], (c('lrn_seg_lo') - c('sq_seg', 0))[ok])
    assert np.allclose(SC.contrast(z, 'H2')[ok], (c('lrn1_seg_hi') - c('sq_seg', 1))[ok])
    assert np.allclose(SC.contrast(z, 'H3')[ok], (c('sq_orc') - c('lrn_orc'))[ok])
    # the lemma's identity: C_perf - D* = H1
    assert np.allclose((SC.contrast(z, 'c_perf') - SC.contrast(z, 'd_star'))[ok], SC.contrast(z, 'H1')[ok])


def run(d, const, out, env):
    return subprocess.run([sys.executable, _loc(HERE, 'score_part14.py'), d, const, out], capture_output=True, text=True, env=env)


def test_gate_refusals_marker_tables():
    h = GATE.part14_hash()
    with tempfile.TemporaryDirectory() as d:
        os.makedirs(os.path.join(d, 'cf'))
        const = os.path.join(d, 'c.json'); json.dump({'run_seeds': {'hflung': [1, 2], 'icbhi_rec': [1, 2]}}, open(const, 'w'))
        prereg = os.path.join(d, 'P.md'); env = dict(os.environ, PV3_PREREG=prereg); env.pop('PV3_CRASHFIX', None)
        open(prereg, 'w').write('# Part 14 (FROZEN 2026-10-01 00:00 -0400): x\nPart-14 hash: %s\nConstants sha256: %s\n' % (h, GATE.sha256(const)))
        save = lambda ds, s, g, z: np.savez_compressed(os.path.join(d, 'cf', 'heads14_%s_s%d_g%d.npz' % (ds, s, g)), **z)
        for ds in SC.DS:
            for s in (1, 2):
                for g in range(5):
                    if (ds, s, g) != ('hflung', 2, 4):
                        save(ds, s, g, synth(10 * s + g + (5 if ds == 'hflung' else 0), h))
        out = os.path.join(d, 'out')
        r = run(d, const, out, env); assert r.returncode != 0 and 'missing' in r.stdout + r.stderr
        save('hflung', 2, 4, synth(24, 'wrong'))
        r = run(d, const, out, env); assert r.returncode != 0 and 'hash' in r.stdout + r.stderr
        assert not os.path.exists(os.path.join(d, 'cf', 'SCORED.marker'))
        save('hflung', 2, 4, synth(29, h))
        r = run(d, const, out, env); assert r.returncode == 0, r.stderr
        S = json.load(open(os.path.join(out, 'part14_summary.json')))
        assert S['tests']['H1']['passed'] and S['tests']['H2']['passed'], S['tests']
        assert len(json.loads(open(os.path.join(d, 'cf', 'SCORED.marker')).read().splitlines()[-1])['manifest']) == 20
        r2 = run(d, const, out, env); assert r2.returncode != 0 and 'already scored' in r2.stdout + r2.stderr
        t = subprocess.run([sys.executable, _loc(HERE, 'make_part14_tables.py'), os.path.join(out, 'part14_summary.json'),
                            os.path.join(d, 'n.tex'), os.path.join(d, 'sc.json')], capture_output=True, text=True)
        assert t.returncode == 0, t.stderr
        assert '\\PfHOneStatus' in open(os.path.join(d, 'n.tex')).read()


def test_sequence_stops():
    Z = {(ds, s, g): synth(10 * s + g, 'x', 'null') for ds in SC.DS for s in (1, 2) for g in range(5)}
    res = SC.run_tests(Z, 300, np.random.default_rng(0))
    assert not res['H1']['rejected'] and not res['H2']['tested'] and not res['H3']['tested']


if __name__ == '__main__':
    for k, v in list(globals().items()):
        if k.startswith('test_'):
            v(); print('ok', k)
