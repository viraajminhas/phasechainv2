"""CPU test of make_hf_tables.py on synthetic run_hf.py / anchor_hf.py outputs: dev writes thresholds; test refuses
without the freeze and hash, then scores and writes every output once frozen."""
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


def fake(root, sub, rng):
    d = os.path.join(root, sub); os.makedirs(d, exist_ok=True)
    n = 120; y = rng.integers(0, 4, n); pat = np.repeat(np.arange(30), 4)
    rid = np.array(['hf_steth_x%d' % i if i % 2 else 'hf_trunc_y%d' % i for i in range(n)])
    for s in SEEDS:
        z = dict(idx=np.arange(n), rid=rid, patient=pat, y=y, const=0, has_find=np.ones(n, bool),
                 det_unreached=rng.uniform(0, 1, n))
        good = lambda p: np.where(rng.uniform(size=n) < p, y, (y + 1) % 4)
        z.update(cc_diag=good(0.8), det_diag=good(0.5), lrn_diag=good(0.6), orc_diag=good(0.6), geo_diag=good(0.4),
                 cc_diag_goldseg=good(0.85), cc_diag_annot=good(0.95), v00=good(0.6), v10=good(0.65), v01=good(0.9), v11=good(0.95))
        for a, base in (('cc', 0.5), ('det', 0.1), ('lrn', 0.45), ('orc', 0.6)):
            z[f'{a}_f1'] = np.clip(rng.normal(base, 0.1, n), 0, 1)
        np.savez(os.path.join(d, f'hf_seed{s}.npz'), **z)
        counts = rng.integers(0, 5, (n, 4, 3)); scope = np.ones((n, 4), bool)
        np.savez(os.path.join(d, f'anchor_seed{s}.npz'), idx=np.arange(n), patient=pat, counts=counts, scope=scope,
                 seg_tp=rng.integers(0, 50, (n, 4)), seg_fp=rng.integers(0, 10, (n, 4)), seg_fn=rng.integers(0, 10, (n, 4)))


def run(args, env):
    return subprocess.run([sys.executable, _loc(HERE, 'make_hf_tables.py')] + args, env=env, capture_output=True, text=True)


def test_dev_then_test():
    import run_hf
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as root:
        fake(root, 'dev', rng); fake(root, 'test', rng)
        prereg = os.path.join(root, 'PREREG.md'); open(prereg, 'w').write('# Part 8 (DRAFT)\n')
        env = dict(os.environ, PV3_HF_ROOT=root, PV3_PREREG=prereg)
        r = run(['dev'], env); assert r.returncode == 0, r.stdout + r.stderr
        thr = json.load(open(os.path.join(root, 'paper_out', 'hf_thresholds.json')))
        assert {'P1', 'P2', 'P4', 'P6'} <= set(thr)
        r = run(['test'], env); assert r.returncode != 0
        open(prereg, 'w').write('# Part 8 (FROZEN 2026-10-08 10:00 -0400)\nhash deadbeef\n')
        r = run(['test'], env); assert r.returncode != 0 and 'hash' in (r.stdout + r.stderr)
        open(prereg, 'w').write('# Part 8 (FROZEN 2026-10-08 10:00 -0400)\nhash %s\n' % run_hf.part8_hash())
        r = run(['dev'], env); assert r.returncode != 0
        r = run(['test'], env); assert r.returncode == 0, r.stdout + r.stderr
        S = json.load(open(os.path.join(root, 'paper_out', 'hf_summary.json')))
        assert {h['h'] for h in S['hypotheses']} >= {'P2', 'P3', 'P5', 'P7'}, S['hypotheses']
        assert 'steth_only' in S['reading'] and 'shapley' in S['reading']
        tex = open(os.path.join(root, 'paper_out', 'numbers_hf.tex')).read()
        assert '\\newcommand{\\HfPTwo}' in tex
        names = [ln.split('{')[1].lstrip(chr(92)).rstrip('}') for ln in tex.splitlines() if ln.startswith(chr(92) + 'newcommand')]
        assert names and all(n.isalpha() for n in names), [n for n in names if not n.isalpha()]


if __name__ == '__main__':
    test_dev_then_test(); print('ok')
