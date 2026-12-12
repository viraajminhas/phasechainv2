"""CPU test of make_compose_tables.py on synthetic run_compose.py outputs: dev writes thresholds, test refuses
without a freeze/hash, then scores and writes every output once frozen."""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from layout import locate as _loc  # noqa: E402
import make_compose_tables as MC   # noqa: E402

SEEDS = [42, 123, 456, 789, 1234]


def fake(root, sub, rng):
    os.makedirs(os.path.join(root, sub), exist_ok=True)
    for ds, comp, mapok in (('icbhi', False, False), ('sprsound', True, True), ('circor', False, True)):
        n = 60
        idx = np.arange(n); pat = np.repeat(np.arange(20), 3); y = rng.integers(0, 3, n)
        for s in SEEDS:
            z = dict(idx=idx, patient=pat, y=y, has_find=np.ones(n, bool), composable=comp, map_ok=mapok,
                     acc_map=1.0, acc_maj=0.7, mixed=0.2 if comp else 0.0, const=0)
            for k in ('cc_f1', 'sq_det_f1', 'edt_det_f1', 'sq_orc_f1', 'tag_orc_f1', 'cc_rec', 'cc_prec', 'sq_det_rec', 'sq_det_prec'):
                z[k] = rng.uniform(0, 1, n) + (0.4 if k.startswith('cc') else 0)
            if mapok:
                for k in ('cc_diag', 'onto_diag', 'sq_det_diag', 'edt_det_diag', 'sq_orc_diag', 'cc_diag_goldseg', 'cc_diag_annot', 'onto_diag_annot'):
                    z[k] = np.where(rng.uniform(size=n) < (0.9 if k.startswith('cc') else 0.6), y, (y + 1) % 3)
            np.savez(os.path.join(root, sub, f'compose_{ds}_seed{s}.npz'), **z)
            np.savez(os.path.join(root, sub, f'method_{ds}_audioset_seed{s}.npz'), idx=idx, SC_df1=rng.uniform(0, 1, n))


def run(args, env):
    return subprocess.run([sys.executable, _loc(HERE, 'make_compose_tables.py')] + args, env=env,
                          capture_output=True, text=True)


def test_dev_then_test():
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as root:
        fake(root, 'dev', rng); fake(root, 'test', rng)
        out = os.path.join(root, 'paper_out'); prereg = os.path.join(root, 'PREREG.md')
        open(prereg, 'w').write('# Part 6 (DRAFT)\n')
        env = dict(os.environ, PV3_ROOT=root, PV3_PREREG=prereg)
        r = run([out, 'dev'], env); assert r.returncode == 0, r.stderr
        thr = json.load(open(os.path.join(out, 'compose_thresholds.json')))
        assert thr['sprsound/C1']['qualifies'] and thr['sprsound/C1']['t'] <= 0.10
        r = run([out, 'test'], env); assert r.returncode != 0 and 'not FROZEN' in (r.stdout + r.stderr)
        open(prereg, 'w').write('# Part 6 (FROZEN 2026-10-07 18:00 -0400)\nScoring hash: deadbeef\n')
        r = run([out, 'test'], env); assert r.returncode != 0 and 'scoring hash' in (r.stdout + r.stderr)
        r = run([out, 'dev'], env); assert r.returncode != 0 and 'FROZEN' in (r.stdout + r.stderr)
        open(prereg, 'w').write('# Part 6 (FROZEN 2026-10-07 18:00 -0400)\nScoring hash: %s\n' % MC.scoring_hash())
        r = run([out, 'test'], env); assert r.returncode == 0, r.stdout + r.stderr
        S = json.load(open(os.path.join(out, 'compose_summary.json')))
        hs = {h['h'] for h in S['hypotheses']}
        assert {'C1', 'C3', 'C4', 'C5'} <= hs, hs
        assert 'C3' in S['sprsound']['diff'] and 'C3' in S['circor']['diff']          # circor exploratory, still reported
        rows = open(os.path.join(out, 'prereg_compose_rows.tex')).read()
        assert 'circor' not in [l.split(' & ')[1] for l in rows.splitlines() if l.startswith('C3')]
        tex = open(os.path.join(out, 'numbers_compose.tex')).read()
        assert '\\newcommand{\\CcSprsoundCThree}' in tex and not any(ch.isdigit() for ch in
                                                                     [l.split('{')[1] for l in tex.splitlines()][0])


if __name__ == '__main__':
    test_dev_then_test(); print('ok')
