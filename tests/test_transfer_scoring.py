"""CPU test of make_transfer_tables.py on synthetic run_transfer.py outputs: dev writes thresholds; test refuses without
the freeze and hash, then scores and writes every output (letters-only macro names)."""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from layout import locate as _loc  # noqa: E402
SEEDS = [42, 123, 456, 789, 1234]


def fake(root, sub, targets, rng):
    d = os.path.join(root, sub); os.makedirs(d, exist_ok=True)
    n = 90; Y = {t: rng.integers(0, 4, n) for t in targets}           # labels fixed across seeds, as in real outputs
    for s in SEEDS:
        z = {}
        for t in targets:
            y = Y[t]
            good = lambda p: np.where(rng.uniform(size=n) < p, y, (y + 1) % 4)
            z.update({f'{t}_y': y, f'{t}_patient': np.repeat(np.arange(30), 3), f'{t}_idx': np.arange(n),
                      f'{t}_pc': good(0.4), f'{t}_clip': good(0.45), f'{t}_sq': good(0.3), f'{t}_const': np.zeros(n, int),
                      f'{t}_pc_own': good(0.75), f'{t}_clip_own': good(0.6), f'{t}_const_own': np.zeros(n, int)})
        import run_transfer
        z['part9_hash'] = run_transfer.part9_hash()
        np.savez(os.path.join(d, f'tr_seed{s}.npz'), **z)


def run(args, env):
    return subprocess.run([sys.executable, _loc(HERE, 'make_transfer_tables.py')] + args, env=env, capture_output=True, text=True)


def test_dev_then_test():
    import run_transfer
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as root:
        fake(root, 'dev', ['hfval', 'sprval'], rng); fake(root, 'test', ['hf', 'spr2022', 'spr2023'], rng)
        prereg = os.path.join(root, 'PREREG.md'); open(prereg, 'w').write('# Part 9 (DRAFT)\n')
        env = dict(os.environ, PV3_TR_ROOT=root, PV3_PREREG=prereg)
        r = run(['dev'], env); assert r.returncode == 0, r.stdout + r.stderr
        thr = json.load(open(os.path.join(root, 'paper_out', 'transfer_thresholds.json')))
        assert set(thr) == {'hf', 'spr2022', 'spr2023'}
        assert run(['test'], env).returncode != 0
        open(prereg, 'w').write('# Part 9 (FROZEN 2026-10-08 10:00 -0400)\nhash deadbeef\n')
        r = run(['test'], env); assert r.returncode != 0 and 'hash' in (r.stdout + r.stderr)
        open(prereg, 'w').write('# Part 9 (FROZEN 2026-10-08 10:00 -0400)\nhash %s\n' % run_transfer.part9_hash())
        assert run(['dev'], env).returncode != 0
        r = run(['test'], env); assert r.returncode == 0, r.stdout + r.stderr
        S = json.load(open(os.path.join(root, 'paper_out', 'transfer_summary.json')))
        assert {h['h'] for h in S['hypotheses']} == {'BHF', 'BSPRTwentyTwo', 'BSPRTwentyThree'}
        tex = open(os.path.join(root, 'paper_out', 'numbers_transfer.tex')).read()
        names = [ln.split('{')[1].lstrip(chr(92)).rstrip('}') for ln in tex.splitlines() if ln.startswith(chr(92) + 'newcommand')]
        assert names and all(n.isalpha() for n in names), [n for n in names if not n.isalpha()]


if __name__ == '__main__':
    test_dev_then_test(); print('ok')
