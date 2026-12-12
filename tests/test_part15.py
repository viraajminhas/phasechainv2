"""Part 15 tests: hash closure, ECG presence and matching helpers, contrasts, the scorer's refusals and one-read marker,
the fixed sequence, tables.  python tests/test_part15.py"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, 'tests'))
from layout import locate as _loc  # noqa: E402
import part15_gate as GATE      # noqa: E402
import score_part15 as SC       # noqa: E402
from test_part10 import local_imports   # noqa: E402


def test_hash_covers_import_closure():
    todo = ['run_ecg15.py', 'score_part15.py', 'make_part15_tables.py', 'make_part15_rehearsal.py', 'freeze_part15.py', 'ecg/models.py', 'ecg/prep.py']
    seen = set()
    while todo:
        f = todo.pop()
        if f in seen:
            continue
        seen.add(f)
        todo += sorted(local_imports(_loc(HERE, f)))
    assert not sorted(seen - set(GATE.HASHED)), sorted(seen - set(GATE.HASHED))


def test_ecg_helpers():
    from ecg import models as EM
    rp = np.array([[100, 300, 500, -1]]); bc = np.array([[0, 1, 2, -1]], np.int8)
    assert EM.annotated_presence(bc).tolist() == [[1.0, 1.0, 1.0]]
    assert EM.gold_presence_on([np.array([102, 498])], rp, bc).tolist() == [[0.0, 1.0, 0.0]]       # 300 missed: no S
    assert EM.gold_presence_on([np.array([150])], rp, bc).tolist() == [[0.0, 0.0, 0.0]]            # 50 samples off: within 150 ms of 100 (normal)
    assert abs(EM.detection_f1([np.array([100, 300, 500])], rp) - 1.0) < 1e-9
    P = EM.presence([np.array([[0.9, 0.05, 0.05], [0.1, 0.8, 0.1]])])
    assert np.allclose(P, [[0.8, 0.1, 0.08]])


def synth(seed, h, mode='pass', n=40):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 4, n)
    near = lambda p: np.where(rng.random(n) < p, y, (y + 1) % 4)
    z = dict(idx=np.arange(n), patient=np.array(['p%d' % (i // 4 + 10 * (seed % 5)) for i in range(n)]), y=y, const=0, part15_hash=h,
             opts=np.array(['src', '0.0625', '1']), n_fallback=np.array([0, 0]), n_sub=np.array([1, 4, 1, 4]), seg_f1=np.array([0.8, 0.7, 0.9]),
             beat_acc=np.array([0.8, 0.7, 0.9]))
    for k in SC.KEYS:
        z[k] = rng.integers(0, 4, (3, 3, n))
    yy = y
    for k in SC.PKEYS:
        pt = {'v01r': 0.8, 'v01': 0.5, 'v00': 0.6, 'v01r_own': 0.4}.get(k, 0.5) if mode == 'pass' else 0.25
        P = np.full((n, 4), (1 - pt) / 3, np.float32); P[np.arange(n), yy] = pt
        z['pr_' + k] = P
    if mode == 'pass':
        z['v00'][0, 0] = near(0.6); z['v01r_own'][0, 0] = near(0.4); z['v00'][0, 2] = near(0.9); z['v00'][2, 0] = near(0.6)
        z['v01r'][0, 0] = near(0.9); z['v10r'][0, 0] = near(0.6); z['v01'][0, 0] = near(0.5); z['v10'][0, 0] = near(0.7)
        z['e2e'] = near(0.5)
    else:
        z['pr_v01r'] = z['pr_v01'].copy(); z['pr_v01r'][np.arange(n), yy] = 0.05
        z['e2e'] = near(0.5)
    return z


def test_contrasts():
    z = synth(1, 'x')
    c = lambda k, i, j: (z[k][i, j] == z['y']).astype(float)
    assert np.allclose(SC.contrast(z, z, 'E1'), c('v00', 0, 0) - c('v01r_own', 0, 0))
    assert np.allclose(SC.contrast(z, z, 'E4'), c('v00', 0, 2) - (z['e2e'] == z['y']))
    assert SC.choice(z, 'textbook') == 'seg' and SC.choice(z, 'matched') == 'lab'


def test_scorer_and_sequence():
    h = GATE.part15_hash()
    with tempfile.TemporaryDirectory() as d:
        os.makedirs(os.path.join(d, 'cf'))
        const = os.path.join(d, 'c.json'); json.dump({'run_seeds': {k: [1, 2] for k in SC.DIRS}}, open(const, 'w'))
        prereg = os.path.join(d, 'P.md'); env = dict(os.environ, PV3_PREREG=prereg); env.pop('PV3_CRASHFIX', None)
        open(prereg, 'w').write('# Part 15 (FROZEN 2026-10-01 00:00 -0400): x\nPart-15 hash: %s\nConstants sha256: %s\n' % (h, GATE.sha256(const)))
        for dd in SC.DIRS:
            for s in (1, 2):
                for g in range(5):
                    for part in ('out', 'dev'):
                        np.savez_compressed(os.path.join(d, 'cf', 'ecg15_%s_s%d_g%d_%s.npz' % (dd, s, g, part)), **synth(100 * s + g + (7 if part == 'dev' else 0), h))
        r = subprocess.run([sys.executable, _loc(HERE, 'score_part15.py'), d, const, os.path.join(d, 'out')], capture_output=True, text=True, env=env)
        assert r.returncode == 0, r.stderr
        S = json.load(open(os.path.join(d, 'out', 'part15_summary.json')))
        assert S['tests']['QL']['passed'] and S['tests']['E1']['passed'], S['tests']
        r2 = subprocess.run([sys.executable, _loc(HERE, 'score_part15.py'), d, const, os.path.join(d, 'out')], capture_output=True, text=True, env=env)
        assert r2.returncode != 0 and 'already scored' in r2.stdout + r2.stderr
        t = subprocess.run([sys.executable, _loc(HERE, 'make_part15_tables.py'), os.path.join(d, 'out', 'part15_summary.json'),
                            os.path.join(d, 'n.tex'), os.path.join(d, 'sc.json')], capture_output=True, text=True)
        assert t.returncode == 0, t.stderr
    Z = {(dd, s, g): (synth(10 * s + g, 'x', 'null'), synth(10 * s + g + 5, 'x', 'null')) for dd in SC.DIRS for s in (1, 2) for g in range(5)}
    res = SC.run_tests(Z, 300, np.random.default_rng(0))
    assert not res['QL']['rejected'] and not res['QH']['tested']


if __name__ == '__main__':
    for k, v in list(globals().items()):
        if k.startswith('test_'):
            v(); print('ok', k)
