"""Part 16 tests: hash closure, contrasts, the scorer's refusals (missing file, wrong hash, mismatched rows), one-read
marker, tables.  python tests/test_part16.py"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, 'tests'))
from layout import locate as _loc  # noqa: E402
import part16_gate as GATE      # noqa: E402
import score_part16 as SC       # noqa: E402
from test_part10 import local_imports   # noqa: E402


def test_hash_covers_import_closure():
    todo = ['run_e2e16.py', 'score_part16.py', 'make_part16_tables.py', 'make_part16_rehearsal.py', 'freeze_part16.py']
    seen = set()
    while todo:
        f = todo.pop()
        if f in seen:
            continue
        seen.add(f)
        todo += sorted(local_imports(_loc(HERE, f)))
    assert not sorted(seen - set(GATE.HASHED)), sorted(seen - set(GATE.HASHED))


def pipe(seed, part, n=40, good=0.8):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 4, n)
    near = lambda p: np.where(rng.random(n) < p, y, (y + 1) % 4)
    G = (6, 6) if part == 12 else (7, 6)
    v = rng.integers(0, 4, G + (n,))
    v[0, 0] = near(0.5); v[0, 5] = near(good)
    v[(5, 5) if part == 12 else (6, 5)] = near(good)
    return dict(idx=np.arange(n), y=y, patient=np.repeat(np.arange(n // 4), 4), v00=v)


def e2e(zp, seed, h, acc=0.6):
    rng = np.random.default_rng(seed + 999)
    y = zp['y']
    return dict(idx=zp['idx'], y=y, e2e=np.where(rng.random(len(y)) < acc, y, (y + 1) % 4), epochs=np.array(4), part16_hash=h)


def test_contrasts():
    zp = pipe(1, 12); ze = e2e(zp, 1, 'x')
    a = lambda v: (v == zp['y']).astype(float)
    assert np.allclose(SC.contrast(zp, ze, 12, 'W3'), a(zp['v00'][5, 5]) - a(ze['e2e']))
    zp13 = pipe(2, 13); ze13 = e2e(zp13, 2, 'x')
    a13 = lambda v: (v == zp13['y']).astype(float)
    assert np.allclose(SC.contrast(zp13, ze13, 13, 'W3'), a13(zp13['v00'][6, 5]) - a13(ze13['e2e']))


def test_scorer_gate_marker_tables():
    h = GATE.part16_hash()
    with tempfile.TemporaryDirectory() as d:
        ed, p12, p13 = (os.path.join(d, x) for x in ('e', 'p12', 'p13'))
        for x in (os.path.join(ed, 'cf'), p12, p13):
            os.makedirs(x)
        const = os.path.join(d, 'c.json'); json.dump({'run_seeds': {t: [1, 2] for t in ('sprsound', 'hflung', 'icbhi_rec')}}, open(const, 'w'))
        prereg = os.path.join(d, 'P.md'); env = dict(os.environ, PV3_PREREG=prereg); env.pop('PV3_CRASHFIX', None)
        open(prereg, 'w').write('# Part 16 (FROZEN 2026-10-01 00:00 -0400): x\nPart-16 hash: %s\nConstants sha256: %s\n' % (h, GATE.sha256(const)))
        made = set()
        for dd, (t, part) in SC.DIRS.items():
            for s in (1, 2):
                for g in range(5):
                    zp = pipe(100 * s + g + (0 if part == 12 else 50), part)
                    f = (os.path.join(p12, 'crosspop_%s_s%d_g%d_out.npz' % (dd, s, g)) if part == 12 else os.path.join(p13, 'mca_%s_s%d_g%d_out.npz' % (dd, s, g)))
                    np.savez_compressed(f, **zp)
                    if (t, s, g) not in made:
                        np.savez_compressed(os.path.join(ed, 'cf', 'e2e16_%s_s%d_g%d.npz' % (t, s, g)), **e2e(zp, s * 10 + g, h)); made.add((t, s, g))
        run = lambda: subprocess.run([sys.executable, _loc(HERE, 'score_part16.py'), ed, p12, p13, const, os.path.join(d, 'out')],
                                     capture_output=True, text=True, env=env)
        bad = dict(np.load(os.path.join(ed, 'cf', 'e2e16_sprsound_s1_g0.npz'))); good = dict(bad)
        bad['idx'] = bad['idx'] + 1                               # rows that differ from the pipeline file's
        np.savez_compressed(os.path.join(ed, 'cf', 'e2e16_sprsound_s1_g0.npz'), **bad)
        r = run(); assert r.returncode != 0 and 'differ' in r.stdout + r.stderr
        np.savez_compressed(os.path.join(ed, 'cf', 'e2e16_sprsound_s1_g0.npz'), **good)
        os.remove(os.path.join(ed, 'cf', 'e2e16_hflung_s2_g4.npz'))
        r = run(); assert r.returncode != 0 and 'missing' in r.stdout + r.stderr
        a = dict(np.load(os.path.join(p12, 'crosspop_spr2hf_s2_g4_out.npz')))
        np.savez_compressed(os.path.join(ed, 'cf', 'e2e16_hflung_s2_g4.npz'), **e2e(a, 99, 'wrong'))
        r = run(); assert r.returncode != 0 and 'hash' in r.stdout + r.stderr
        np.savez_compressed(os.path.join(ed, 'cf', 'e2e16_hflung_s2_g4.npz'), **e2e(a, 99, h))
        r = run(); assert r.returncode == 0, r.stderr
        S = json.load(open(os.path.join(d, 'out', 'part16_summary.json')))
        assert S['tests']['W3']['passed'], S['tests']
        r2 = run(); assert r2.returncode != 0 and 'already scored' in r2.stdout + r2.stderr
        t = subprocess.run([sys.executable, _loc(HERE, 'make_part16_tables.py'), os.path.join(d, 'out', 'part16_summary.json'),
                            os.path.join(d, 'n.tex'), os.path.join(d, 'sc.json')], capture_output=True, text=True)
        assert t.returncode == 0, t.stderr


if __name__ == '__main__':
    for k, v in list(globals().items()):
        if k.startswith('test_'):
            v(); print('ok', k)
