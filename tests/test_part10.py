"""Part 10 tests: splits, nesting, rule algebra, hash coverage, freeze gate and the scorer's firewall (synthetic files).

  python tests/test_part10.py
"""
import ast
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from layout import locate as _loc  # noqa: E402
import part10_rules as PR       # noqa: E402
import part10_gate as GATE      # noqa: E402

FRACS = (0.0625, 0.125, 0.25, 0.5, 1.0)


def test_outer_splits_real_function():
    import run_alloc as RA
    rng = np.random.default_rng(0)

    class Fake:
        pass
    d = Fake()
    d.patient = np.repeat(np.arange(400), 3)
    d.split = np.where(rng.random(len(d.patient)) < 0.15, 1, 0)
    for p in range(400):                              # VAL / FIT by patient, as the hash does
        d.split[d.patient == p] = d.split[d.patient == p][0]
    te_pat = rng.choice(400, 60, replace=False)       # intra-patient TEST rows of training patients
    d.patient = np.concatenate([d.patient, np.repeat(te_pat, 2)])
    d.split = np.concatenate([d.split, np.full(120, 2)])
    d.idx = lambda w: np.flatnonzero(d.split == w)
    val_pat = set(d.patient[d.split == 1].tolist())
    seen_out = []
    for g in range(RA.G_OUT):
        fg, dg, og = RA.outer_splits(d, 'sprsound', g)
        assert not set(d.patient[fg]) & set(d.patient[og])
        assert not set(d.patient[dg]) & set(d.patient[og])
        assert not np.isin(og, d.idx(1)).any()
        assert not set(d.patient[og[d.split[og] == 2]]) & val_pat     # intra rows of VAL patients are not outcomes
        seen_out.append(og)
    allo = np.concatenate(seen_out)
    assert len(allo) == len(set(allo.tolist()))                      # each outcome row in exactly one fold
    assert set(allo.tolist()) == set(d.idx(0).tolist()) | {i for i in d.idx(2) if d.patient[i] not in val_pat}


def test_subsets_nest_and_respect_clusters():
    import run_alloc as RA
    cl = np.repeat(np.arange(60), 4)
    sub = RA.nested_subsets(cl, 7001 + 42)
    for a, b in zip(FRACS[:-1], FRACS[1:]):
        assert set(sub[a]) <= set(sub[b])
    assert len(sub[1.0]) == len(cl)
    for f in FRACS:
        kept = set(cl[sub[f]])
        assert all(np.all(np.isin(np.flatnonzero(cl == c), sub[f])) for c in kept)


def local_imports(path):
    """repo files imported by `path` (absolute imports from the repo root; relative imports inside pv3)."""
    tree = ast.parse(open(path, encoding='utf-8').read())
    pkg = os.path.dirname(os.path.relpath(path, HERE)).replace(os.sep, '/')
    out = set()

    def add(mod):
        if mod.split('.')[0] in ('data', 'models', 'configs', 'layout'):   # layout.py: folder lookup added after freezing
            return            # resolved in the original repository at run time; covered by the artifact fingerprint
        for cand in (mod.replace('.', '/') + '.py', mod.replace('.', '/') + '/__init__.py'):
            full = _loc(HERE, cand)
            if os.path.exists(full) and os.path.basename(os.path.realpath(full)) == os.path.basename(full):
                # exact-case check (Windows file systems are case-insensitive)
                if os.path.basename(full) in os.listdir(os.path.dirname(full)):
                    out.add(cand)
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                add(a.name)
                if '.' in a.name:
                    add(a.name.split('.')[0])
        elif isinstance(n, ast.ImportFrom):
            base = n.module or ''
            if n.level == 1:
                base = (pkg + '.' + base) if base else pkg
            if base:
                add(base)
                if '.' in base:
                    add(base.split('.')[0])
                for a in n.names:
                    add(base + '.' + a.name)
    return out


def test_hash_covers_import_closure():
    todo = ['run_alloc.py', 'run_triage.py', 'score_part10.py', 'make_part10_rehearsal.py', 'make_part10_tables.py',
            'make_fig_part10.py', 'build_spr_intra.py', 'freeze_part10.py']
    seen = set()
    while todo:
        f = todo.pop()
        if f in seen:
            continue
        seen.add(f)
        todo += sorted(local_imports(_loc(HERE, f)))
    missing = sorted(seen - set(GATE.HASHED))
    assert not missing, 'files in the Part-10 import closure but not hashed: %s' % missing


def test_common_copies_are_identical():
    """each function in part10_common.py is token-identical to its source."""
    def defs(path):
        tree = ast.parse(open(_loc(HERE, path), encoding='utf-8').read())
        return {n.name: ast.dump(n) for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    common = defs('part10_common.py')
    src = {'patient_folds': 'pv3/clf.py', 'unit_presence': 'run_compose.py', 'annotated_presence': 'run_compose.py',
           'Clip': 'run_transfer.py', 'train_clip': 'run_transfer.py', 'clip_loss': 'run_transfer.py'}
    for name, path in src.items():
        assert common[name] == defs(path)[name], 'part10_common.%s differs from %s' % (name, path)
    import part10_common as C
    import run_compose as RCo
    assert C.LR_C == RCo.LR_C and C.N_FOLDS == RCo.N_FOLDS
    rt = open(_loc(HERE, 'run_transfer.py'), encoding='utf-8').read()
    assert "CLIP = dict(d=256, lr=1e-3, wd=0.01, batch=32, max_epochs=40, p=0.2)" in rt


def synth(n=60, seed=0, C=4, K=3, G=4, h=''):
    rng = np.random.default_rng(seed)
    nS = len(FRACS)
    y = rng.integers(0, C, n); y[:2] = PR.IGN
    z = dict(y=y, patient=np.repeat(np.arange(n // 2), 2) + 1000 * seed, split=np.where(np.arange(n) < 10, 2, 0),
             fracs=np.array(FRACS), n_train_S=np.array([10, 20, 40, 80, 160]), n_train_L=np.array([10, 20, 40, 80, 160]),
             const=0, part10_hash=h)
    for k in ('00', '10', '01', '11'):
        z['v' + k] = rng.integers(0, C, (nS, nS, n))
        p = rng.random((nS, nS, n, C)); z['p' + k] = (p / p.sum(-1, keepdims=True)).astype(np.float32)
        z['o' + k] = z['v' + k].copy()
    z['seg_hits'] = rng.integers(0, 3, (nS, n)); z['seg_npred'] = z['seg_hits'] + 1; z['seg_nann'] = z['seg_hits'] + 2
    z['lab_valid'] = np.full((nS, n), 3); z['lab_correct'] = rng.integers(0, 4, (nS, n)).clip(max=3)
    z['find_gold'] = rng.integers(0, K, (n, G)); z['find_valid'] = rng.random((n, G)) < 0.7
    z['ann_match'] = np.where(rng.random((nS, n, G)) < 0.5, rng.integers(0, 3, (nS, n, G)), -1)
    z['lab_on_reached'] = np.where(z['ann_match'][:, None] >= 0, rng.integers(0, K, (nS, nS, n, G)), -1).astype(np.int8)
    z['lab_pred_ann'] = rng.integers(0, K, (nS, n, G))
    return z


def test_blame_difference_identity():
    z = synth()
    for cur in ('acc', 'brier'):
        ok = PR.scored(z)
        M = {k: PR.score(z, k, cur)[..., ok].mean(-1) for k in ('00', '10', '01', '11')}
        phi_s = ((M['10'] - M['00']) + (M['11'] - M['01'])) / 2
        phi_l = ((M['01'] - M['00']) + (M['11'] - M['10'])) / 2
        assert np.allclose(phi_s - phi_l, PR.blame_diff_per_record(z, cur)[..., ok].mean(-1))


def test_brier_matches_definition():
    z = synth()
    s = PR.score(z, '00', 'brier')
    i = 5
    oh = np.eye(z['p00'].shape[-1])[z['y'][i]]
    assert np.isclose(s[1, 2, i], -((z['p00'][1, 2, i] - oh) ** 2).sum())


def test_decisions_shape_and_values():
    z = synth()
    dec = PR.decisions(z, np.ones(len(z['y']), bool), 'acc', n_boot=20)
    assert len(dec) == 16
    for r in dec.values():
        for k in ('blame', 'L1', 'L2', 'L3', 'L4', 'DRG', 'ALab', 'ASeg', 'Unif'):
            assert r[k] in ('seg', 'lab')


def run(args, env):
    return subprocess.run([sys.executable, _loc(HERE, 'score_part10.py')] + args, capture_output=True, text=True, env=env)


def test_gate_and_firewall():
    h = GATE.part10_hash()
    with tempfile.TemporaryDirectory() as d:
        os.makedirs(os.path.join(d, 'alloc', 'cf'))
        seeds = [1, 2]
        for s in seeds:
            for g in range(5):
                np.savez_compressed(os.path.join(d, 'alloc', 'cf', 'alloc_cf_sprsound_s%d_g%d_dev.npz' % (s, g)), **synth(seed=s * 10 + g, h=h))
                np.savez_compressed(os.path.join(d, 'alloc', 'cf', 'alloc_cf_sprsound_s%d_g%d_out.npz' % (s, g)), **synth(seed=99 + s * 10 + g, h=h))
        const = os.path.join(d, 'c.json')
        json.dump({'sprsound': dict(enters=True, currency='acc', m=0.0, rstar='L1', kstar='ALab'), 'G_OUT': 5,
                   'run_seeds': {'cf_sprsound': seeds, 'cf_hflung': [], 'hftest': [], 'triage': []}}, open(const, 'w'))
        prereg = os.path.join(d, 'PREREGISTRATION.md')
        env = dict(os.environ, PV3_PREREG=prereg)
        out = os.path.join(d, 'out')
        open(prereg, 'w').write('# Part 9 ...\n')
        assert run(['decide', os.path.join(d, 'alloc'), const, out], env).returncode != 0          # not frozen
        open(prereg, 'w').write('# Part 10 (FROZEN 2026-10-01 00:00 -0400): x\nPart-10 hash: %s\nConstants sha256: %s\n'
                                % (h, '0' * 64))
        assert run(['decide', os.path.join(d, 'alloc'), const, out], env).returncode != 0          # wrong constants sha
        open(prereg, 'w').write('# Part 10 (FROZEN 2026-10-01 00:00 -0400): x\nPart-10 hash: %s\nConstants sha256: %s\n'
                                % (h, GATE.sha256(const)))
        r = run(['decide', os.path.join(d, 'alloc'), const, out], env)
        assert r.returncode == 0, r.stderr
        dsha = r.stdout.strip().split()[-1]
        args = ['score', os.path.join(d, 'alloc'), d, const, out]
        bad = run(args + [dsha], env)                                                              # sha not logged yet
        assert bad.returncode != 0 and 'not logged' in bad.stdout + bad.stderr
        assert not os.path.exists(os.path.join(d, 'alloc', 'cf', 'SCORED.marker'))
        open(prereg, 'a').write('Decisions sha256: %s\n' % dsha)
        assert run(args + ['0' * 64], env).returncode != 0
        ok = run(args + [dsha], env)
        assert ok.returncode == 0, ok.stderr
        again = run(args + [dsha], env)
        assert again.returncode != 0 and 'already scored' in again.stdout + again.stderr
        assert run(['decide', os.path.join(d, 'alloc'), const, out], env).returncode != 0          # decide refuses after scoring
        S = json.load(open(os.path.join(out, 'part10_summary.json')))
        assert 'P1' in S and 'S3' in S and S['alpha_split'] == {'P1': 1.0}


def test_runner_strings():
    src = open(_loc(HERE, 'run_alloc.py'), encoding='utf-8').read()
    assert "salt='part10outer'" in src and 'G_OUT = 5' in src and 'FRACS = (0.0625, 0.125, 0.25, 0.5, 1.0)' in src
    assert 'save_atomic(fo' in src and 'start_marker(' in src


if __name__ == '__main__':
    for k, v in list(globals().items()):
        if k.startswith('test_'):
            v(); print('ok', k)
