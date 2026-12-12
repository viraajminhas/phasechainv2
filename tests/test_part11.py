"""Part 11 tests: hash coverage of the import closure, Part-10 segmenter seeding, the contrast algebra, the scorer's gate,
completeness, key/shape/validation refusals, one-read marker and manifest, crash-fix path, the fixed sequence in several
branches, and the macro generator.   python tests/test_part11.py"""
import ast
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, 'tests'))
import part11_gate as GATE      # noqa: E402
import score_part11 as SC       # noqa: E402
from test_part10 import local_imports   # noqa: E402

FR = 5


def test_hash_covers_import_closure():
    todo = ['run_misled.py', 'score_part11.py', 'make_part11_tables.py', 'make_part11_rehearsal.py', 'freeze_part11.py']
    seen = set()
    while todo:
        f = todo.pop()
        if f in seen:
            continue
        seen.add(f)
        todo += sorted(local_imports(os.path.join(HERE, f)))
    missing = sorted(seen - set(GATE.HASHED))
    assert not missing, 'not hashed: %s' % missing
    assert all(os.path.exists(os.path.join(HERE, f)) for f in GATE.HASHED)


def test_segmenters_seeded_as_part10():
    """run_misled.run_one calls patient_folds, nested_subsets (segmenter subsets) and crossfit_models with the same
    arguments as run_alloc.train_grid builds Part 10's segmenters (salt = 10000 g)."""
    def calls(path, fn):
        tree = ast.parse(open(os.path.join(HERE, path), encoding='utf-8').read())
        f = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == fn)
        out = {}
        for n in ast.walk(f):
            if isinstance(n, ast.Call):
                name = n.func.attr if isinstance(n.func, ast.Attribute) else getattr(n.func, 'id', '')
                if name in ('patient_folds', 'nested_subsets', 'crossfit_models'):
                    out.setdefault(name, []).append(ast.unparse(n).replace('RA.', ''))
        return out
    a, b = calls('run_misled.py', 'run_one'), calls('run_alloc.py', 'train_grid')
    assert a['patient_folds'] == b['patient_folds']
    assert a['nested_subsets'][0] == b['nested_subsets'][0]
    assert a['crossfit_models'][0].replace('10000 * g + 10', 'salt + 10') == b['crossfit_models'][0]
    src = open(os.path.join(HERE, 'run_alloc.py'), encoding='utf-8').read()
    assert 'salt = 10000 * g\n' in src


def synth(seed, h, n=40, C=3, mode='pass'):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, C, n); y[:2] = SC.IGN
    rnd = lambda: rng.integers(0, C, n)
    near = lambda p: np.where(rng.random(n) < p, y, (y + 1) % C)
    z = dict(idx=np.arange(n), patient=np.repeat(np.arange(n // 4), 4) + 100 * (seed % 7), split=np.where(np.arange(n) < 8, 2, 0),
             y=y, const=0, part11_hash=h, fracs=np.array([0.0625, 0.125, 0.25, 0.5, 1.0]), n_train_S=np.arange(FR),
             seg_f1=np.linspace(0.5, 0.9, FR), sq_seg=np.stack([rnd() for _ in range(FR)]), sq_orc=rnd(), sq_det=rnd(),
             lrn_seg_lo=rnd(), lrn_seg_hi=rnd(), lrn_orc=rnd(), lrn1_seg_hi=rnd(), lrn1_orc=rnd(), geo_orc=rnd(), geo_det=rnd())
    if mode in ('pass', 'm2fail'):
        z['sq_orc'] = y.copy()                                       # large sq ceiling: M1
        z['sq_seg'][-1] = near(0.4); z['sq_seg'][0] = z['sq_seg'][-1].copy()   # flat learning curve: M3
        z['lrn_seg_lo'] = near(0.85)                                 # M4
        z['lrn_orc'] = z['lrn_seg_lo'].copy()                        # small lrn ceiling: M2
        if mode == 'm2fail':                                         # lrn ceiling as large as sq's: M2 contrast 0
            z['lrn_seg_lo'] = z['sq_seg'][0].copy(); z['lrn_orc'] = y.copy()
    if mode == 'null':
        z['sq_orc'] = z['sq_seg'][-1].copy()
    return z


def test_contrast_algebra():
    z = synth(3, 'x')
    c = lambda p: (p == z['y']).astype(float)
    ok = z['y'] != SC.IGN
    want = {'M1': c(z['sq_orc']) - c(z['sq_seg'][-1]),
            'M2': (c(z['sq_orc']) - c(z['sq_seg'][0])) - (c(z['lrn_orc']) - c(z['lrn_seg_lo'])),
            'M3': (c(z['sq_seg'][-1]) - c(z['sq_seg'][0])) - 0.5 * (c(z['sq_orc']) - c(z['sq_seg'][-1])),
            'M4': c(z['lrn_seg_lo']) - c(z['sq_seg'][-1])}
    for k, w in want.items():
        rows = SC.rows_for({(1, 0): z}, k)
        assert np.allclose(rows[0][2], w[ok]), k
    rows = SC.rows_for({(1, 0): z}, 'M3', intra=True)
    assert len(rows[0][2]) == ((z['split'] == 2) & ok).sum()


def run(d, const, out, env):
    return subprocess.run([sys.executable, os.path.join(HERE, 'score_part11.py'), d, const, out], capture_output=True, text=True, env=env)


def setup(d, seeds):
    os.makedirs(os.path.join(d, 'cf'), exist_ok=True)
    const = os.path.join(d, 'c.json'); json.dump({'run_seeds': {'cf': seeds}}, open(const, 'w'))
    prereg = os.path.join(d, 'P.md'); env = dict(os.environ, PV3_PREREG=prereg)
    env.pop('PV3_CRASHFIX', None)
    return const, prereg, env


def frozen(prereg, h, const):
    open(prereg, 'w').write('# Part 11 (FROZEN 2026-10-01 00:00 -0400): x\nPart-11 hash: %s\nConstants sha256: %s\n' % (h, GATE.sha256(const)))


def save(d, s, g, z):
    np.savez_compressed(os.path.join(d, 'cf', 'misled_cf_s%d_g%d.npz' % (s, g)), **z)


def test_gate_refusals_marker_manifest_tables():
    h = GATE.part11_hash()
    with tempfile.TemporaryDirectory() as d:
        const, prereg, env = setup(d, [1, 2]); out = os.path.join(d, 'out')
        open(prereg, 'w').write('# Part 10 ...\n')
        assert run(d, const, out, env).returncode != 0                                     # not frozen
        open(prereg, 'w').write('# Part 11 (FROZEN 2026-10-01 00:00 -0400): x\nPart-11 hash: %s\nConstants sha256: %s\n' % (h, '0' * 64))
        assert run(d, const, out, env).returncode != 0                                     # wrong constants sha
        frozen(prereg, h, const)
        for s in (1, 2):
            for g in range(4):                                                             # group 4 missing
                save(d, s, g, synth(10 * s + g, h))
        r = run(d, const, out, env); assert r.returncode != 0 and 'missing' in r.stdout + r.stderr
        mk = os.path.join(d, 'cf', 'SCORED.marker')
        save(d, 1, 4, synth(14, 'wronghash')); save(d, 2, 4, synth(24, h))
        r = run(d, const, out, env); assert r.returncode != 0 and 'hash' in r.stdout + r.stderr
        z = synth(14, h); z['split'][5] = 1; save(d, 1, 4, z)                            # a validation row
        r = run(d, const, out, env); assert r.returncode != 0 and 'VALIDATION' in r.stdout + r.stderr
        z = synth(14, h); del z['lrn1_orc']; save(d, 1, 4, z)                            # a missing key
        r = run(d, const, out, env); assert r.returncode != 0
        z = synth(14, h); z['lrn_orc'] = z['lrn_orc'][:-1]; save(d, 1, 4, z)             # a wrong shape
        r = run(d, const, out, env); assert r.returncode != 0
        assert not os.path.exists(mk)
        save(d, 1, 4, synth(14, h))
        r = run(d, const, out, env); assert r.returncode == 0, r.stderr
        m = json.loads(open(mk).read().strip().splitlines()[-1])
        assert m['part11_hash'] == h and len(m['manifest']) == 10
        S = json.load(open(os.path.join(out, 'part11_summary.json')))
        assert all(S['tests'][k]['passed'] for k in ('M1', 'M2', 'M3', 'M4')), S['tests']
        assert S['tests']['M1']['T'] > 0 and S['tests']['M3']['T'] < 0
        r2 = run(d, const, out, env); assert r2.returncode != 0 and 'already scored' in r2.stdout + r2.stderr
        r3 = run(d, const, out, dict(env, PV3_CRASHFIX='1'))                              # summary exists: still refused
        assert r3.returncode != 0
        os.remove(os.path.join(d, 'cf', 'part11_summary.json'))                           # a crash before the summary
        r4 = run(d, const, out, dict(env, PV3_CRASHFIX='1')); assert r4.returncode == 0, r4.stderr
        assert len(open(mk).read().strip().splitlines()) == 2                              # both reads are logged
        t = subprocess.run([sys.executable, os.path.join(HERE, 'make_part11_tables.py'), os.path.join(out, 'part11_summary.json'),
                            os.path.join(d, 'n.tex'), os.path.join(d, 'sc.json')], capture_output=True, text=True)
        assert t.returncode == 0, t.stderr
        hy = json.load(open(os.path.join(d, 'sc.json')))['hypotheses']
        assert len(hy) == 4 and all(x['ok'] for x in hy)
        assert '\\newcommand{\\PmMFourStatus}{pass}' in open(os.path.join(d, 'n.tex')).read()


def sequence_run(mode, seeds=(1,)):
    h = GATE.part11_hash()
    with tempfile.TemporaryDirectory() as d:
        const, prereg, env = setup(d, list(seeds)); frozen(prereg, h, const)
        for s in seeds:
            for g in range(5):
                save(d, s, g, synth(10 * s + g, h, mode=mode))
        r = run(d, const, os.path.join(d, 'out'), env); assert r.returncode == 0, r.stderr
        return json.load(open(os.path.join(d, 'out', 'part11_summary.json')))['tests']


def test_fixed_sequence_stops_at_m1():
    T = sequence_run('null')
    assert not T['M1']['rejected'] and not T['M2']['tested'] and not T['M3']['tested'] and not T['M4']['tested']


def test_fixed_sequence_stops_at_m2():
    T = sequence_run('m2fail', seeds=(1, 2))
    assert T['M1']['rejected'] and T['M2']['tested'] and not T['M2']['rejected']
    assert not T['M3']['tested'] and not T['M3']['rejected'] and not T['M4']['tested']


def test_m3_direction():
    """M3 is one-sided 'less': a learning curve that attains the whole ceiling must not reject."""
    rng = np.random.default_rng(0)
    rows = [(s, np.repeat(np.arange(20), 2), rng.normal(0.05, 0.1, 40)) for s in range(3)]
    assert SC.T_stat(rows, 500, rng, 'less')['p'] > 0.5
    rows = [(s, np.repeat(np.arange(20), 2), rng.normal(-0.05, 0.1, 40)) for s in range(3)]
    assert SC.T_stat(rows, 500, rng, 'less')['p'] < 0.05


if __name__ == '__main__':
    for k, v in list(globals().items()):
        if k.startswith('test_'):
            v(); print('ok', k)
