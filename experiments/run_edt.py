"""Heads trained for their own repair (Part 4; docs/METHOD_PLAN_STAGE2.md): training and evaluation.

  python run_edt.py train <dataset> <backbone> <seed> [<seed> ...]
      Trains the head variants det, edt, jit and grid on the FIT split for every seed: per variant the
      stopping epoch by clf.select_epoch's rule on the variant's mixture (5 patient folds inside FIT,
      seed 42; cached in out/estar_{ds}_{backbone}_{variant}.json with the matched jitter scale or the
      grid size), then one final per seed saved as out/{ds}_{backbone}_seed{s}_{variant}_final.pt.
      Finals are trained on FIT only, like the existing status-quo finals, so dev and test mode use
      the same heads. Idempotent: existing finals are kept. Touches no test split.

  python run_edt.py eval <dataset> <backbone> <seed> [<seed> ...]
      Development mode (default): Part-3 scorers on FIT, evaluation on VALIDATION.
      Test mode (PV3_TEST=1): scorers on FIT + VAL, evaluation on TEST; refused until Parts 3 and 4 of
      PREREGISTRATION.md read FROZEN, paper_out/edt_thresholds.json exists and no Part-3 test file
      predates the Part-4 freeze. Per seed the scorer cells are loaded from the file run_method.py saved
      (or trained once and saved) and shared by every head variant, sq included; every variant is
      written as dev|test/method_{ds}_{backbone}-{variant}_seed{s}.npz (the Part-3 files are never
      read or written). A side file edt_side_{ds}_{backbone}_seed{s}.json holds the geometry-only
      diagnosis floor and each head's accuracy on held-out cycle-set families.
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import glob
import json
import os
import re
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pv3.data import Data, ROOT, FIT, VAL, TEST, IGN                 # noqa: E402
from pv3 import edt as E                                             # noqa: E402
from pv3 import method as M                                          # noqa: E402
from pv3 import repair as R                                          # noqa: E402
import run_method as RM                                              # noqa: E402

FROZEN_MARK_P4 = '# Part 4 (FROZEN'


def out_path_for(out_dir, ds, backbone, seed, variant):
    return os.path.join(out_dir, f'method_{ds}_{backbone}-{variant}_seed{seed}.npz')


def side_path_for(out_dir, ds, backbone, seed):
    return os.path.join(out_dir, f'edt_side_{ds}_{backbone}_seed{seed}.json')


@torch.no_grad()
def detector_executed_accuracy(clf, data, idx, fixed_view=None):
    """Diagnosis accuracy of a head executed on the detector's cycles (or a fixed view)."""
    ok, n = 0, 0
    for i in range(0, len(idx), 64):
        it = torch.as_tensor(idx[i:i + 64], device=data.dev)
        s, e, m = fixed_view(data, it) if fixed_view else (data.seg_s[it], data.seg_e[it], data.seg_m[it])
        _, _, d, _, _, _ = R.execute(clf, data, it, s, e, m)
        diag = data.diag[it]
        has = diag != IGN
        ok += int(((d.argmax(-1) == diag) & has).sum()); n += int(has.sum())
    return ok / max(n, 1)


def variant_params(info):
    return {k: info[k] for k in ('sigma', 'K') if k in info}


def fixed_view_for(variant, info):
    if variant == 'grid':
        K = int(info['K'])
        return lambda data, it: E.grid_cells(data, it, K)
    return None


def train_main(ds, backbone, seeds):
    data = Data(ds, backbone)
    fit, val = data.idx(FIT), data.idx(VAL)
    os.makedirs(os.path.join(ROOT, 'out'), exist_ok=True)
    print('edt view weights: %s' % json.dumps({k: round(v, 3) for k, v in E.view_weights().items()}), flush=True)
    for variant in E.TRAIN_VARIANTS:
        t0 = time.time()
        ep = E.estar_path(ROOT, ds, backbone, variant)
        if os.path.exists(ep):
            info = json.load(open(ep))
        else:
            vp = {}
            if variant == 'jit':
                match = E.match_jitter_sigma(data, fit, seed=0)
                vp = {'sigma': match['sigma']}
                print('jit: sigma %.2f x mean duration; candidate agreement %.3f, achieved %.3f (%d FIT recordings with '
                      'detector cycles; valid finding label on %.0f%% of jittered cycles)'
                      % (match['sigma'], match['target'], match['achieved'], match['n_recordings'], 100 * match['valid_label_share']), flush=True)
            elif variant == 'grid':
                vp = {'K': E.grid_k(data, fit)}
                print('grid: K = %d cells (median annotated cycle count on FIT)' % vp['K'], flush=True)
            info = E.select_epoch_variant(data, variant, vp, seed=42)
            if variant == 'jit':
                info['jit_match'] = match
            json.dump(info, open(ep, 'w'), indent=1)
            print('%s: E* = %d by 5-fold CV inside FIT%s [%.0fs]' % (variant, info['e_star'], ' (E* = 30: schedule end)' if info['e_star'] == 30 else '', time.time() - t0), flush=True)
        for seed in seeds:
            fp = E.final_path(ROOT, ds, backbone, seed, variant)
            if os.path.exists(fp):
                print('%s seed %d: final exists, kept' % (variant, seed)); continue
            t1 = time.time()
            model, _ = E.train_variant(data, fit, seed, info['e_star'], variant, variant_params(info))
            torch.save(model.state_dict(), fp)
            acc = detector_executed_accuracy(model, data, val, fixed_view_for(variant, info))
            print('%s seed %d: saved %s | VALIDATION executed diagnosis %.3f [%.0fs]'
                  % (variant, seed, os.path.basename(fp), acc, time.time() - t1), flush=True)
    print('EDT_TRAIN_DONE', ds, backbone, flush=True)


def _find_prereg():
    cands = [os.environ.get('PV3_PREREG', ''), os.path.join(RM.HERE, 'docs', 'PREREGISTRATION.md'),
             os.path.join(RM.HERE, 'PREREGISTRATION.md'), os.path.join(ROOT, 'docs', 'PREREGISTRATION.md'),
             os.path.join(ROOT, 'PREREGISTRATION.md')]
    return next((p for p in cands if p and os.path.exists(p)), None)


def freeze_gate_p4(test_dir=None):
    """Test mode is refused until Part 4 reads FROZEN, the dev-run thresholds exist, and no Part-3 test
    file predates the Part-4 freeze (so that the test splits are read once for both parts)."""
    prereg = _find_prereg()
    if prereg is None:
        raise SystemExit('PV3_TEST=1 refused: PREREGISTRATION.md not found (set PV3_PREREG to its path).')
    text = open(prereg, encoding='utf-8').read()
    if FROZEN_MARK_P4 not in text:
        raise SystemExit('PV3_TEST=1 refused: Part 4 of %s is not marked "%s".' % (prereg, FROZEN_MARK_P4))
    thr = os.path.join(ROOT, 'paper_out', 'edt_thresholds.json')
    if not os.path.exists(thr):
        raise SystemExit('PV3_TEST=1 refused: %s is missing; run edt_dev.bat first.' % thr)
    m = re.search(r'# Part 4 \(FROZEN\s+(\d{4}-\d{2}-\d{2})(?:[ T](\d{2}:\d{2}))?(?:\s+([+-]\d{4}))?', text)
    if m is None:
        raise SystemExit('PV3_TEST=1 refused: the Part 4 freeze mark must read "# Part 4 (FROZEN YYYY-MM-DD HH:MM [+-hhmm]" so that '
                         'the single-read check can compare file ages; fix the header in %s.' % prereg)
    if m.group(3):                                  # explicit UTC offset: timezone-safe
        import datetime
        stamp = datetime.datetime.strptime('%s %s %s' % (m.group(1), m.group(2) or '00:00', m.group(3)),
                                           '%Y-%m-%d %H:%M %z').timestamp()
    else:
        stamp = time.mktime(time.strptime(m.group(1) + ' ' + (m.group(2) or '00:00'), '%Y-%m-%d %H:%M'))
    test_dir = test_dir or os.path.join(ROOT, 'test')
    old = [f for f in glob.glob(os.path.join(test_dir, 'method_*_seed*.npz')) if os.path.getmtime(f) < stamp]
    if old:
        raise SystemExit('PV3_TEST=1 refused: %d test/method files predate the Part-4 freeze (%s); the test split must be '
                         'read once for Parts 3 and 4 (test_p3p4.bat).' % (len(old), os.path.basename(old[0])))
    print('Part-4 freeze gate passed (%s)' % prereg, flush=True)


def eval_main(ds, backbone, seeds):
    test_mode = os.environ.get('PV3_TEST') == '1'
    if test_mode:
        RM.freeze_gate()
        freeze_gate_p4()
    data = Data(ds, backbone)
    if test_mode:
        train_idx = np.concatenate([data.idx(FIT), data.idx(VAL)]); eval_idx = data.idx(TEST)
        out_dir, label = os.path.join(ROOT, 'test'), 'TEST'
    else:
        train_idx, eval_idx = data.idx(FIT), data.idx(VAL)
        out_dir, label = os.path.join(ROOT, 'dev'), 'VALIDATION'
    os.makedirs(out_dir, exist_ok=True)
    const = RM.constant_label(data, train_idx)
    infos = {v: json.load(open(E.estar_path(ROOT, ds, backbone, v))) for v in E.TRAIN_VARIANTS}
    for seed in seeds:
        t0 = time.time()
        sp = os.path.join(ROOT, 'out', f'scorers_{ds}_{backbone}_{label.lower()}_seed{seed}.pt')
        if os.path.exists(sp):
            scorers = RM.load_scorers(sp, data)
            print('seed %d: scorer cells loaded from %s' % (seed, os.path.basename(sp)), flush=True)
        else:
            scorers = M.train_all_scorers(data, train_idx, seed)
            RM.save_scorers(scorers, sp)
            print('seed %d: %d scorer cells trained once and saved [%.0fs]' % (seed, len(scorers), time.time() - t0), flush=True)
        side = {'geometry_floor': E.geometry_floor(data, train_idx, eval_idx), 'heldout': {}}
        for variant in E.VARIANTS:
            clf = E.load_variant(data, ROOT, seed, variant)
            fv = fixed_view_for(variant, infos.get(variant, {}))
            z = RM.run_seed(data, seed, train_idx, eval_idx, out_path_for(out_dir, ds, backbone, seed, variant),
                            clf=clf, scorers=scorers, const_label=const, fixed_view=fv)
            side['heldout'][variant] = E.heldout_family_accuracy(clf, data, eval_idx)
            RM.summarize(data, z, '%s heads=%s' % (label, variant))
        json.dump(side, open(side_path_for(out_dir, ds, backbone, seed), 'w'), indent=1)
        print('seed %d: geometry floor gold %.3f / detector %.3f; held-out family accuracy %s'
              % (seed, side['geometry_floor']['acc_gold'], side['geometry_floor']['acc_det'],
                 json.dumps({k: round(v, 3) for k, v in side['heldout'].items()})), flush=True)
    print('EDT_EVAL_DONE', ds, backbone, label, flush=True)


def main():
    mode, ds, backbone = sys.argv[1], sys.argv[2], sys.argv[3]
    seeds = [int(s) for s in sys.argv[4:]] or [42]
    if mode == 'train':
        train_main(ds, backbone, seeds)
    elif mode == 'eval':
        eval_main(ds, backbone, seeds)
    else:
        raise SystemExit('mode must be train or eval')


if __name__ == '__main__':
    main()
