"""Part 16: is the pipeline worth having? An end-to-end model trained on the target's record labels only, against the
ported pipeline of Parts 12-13 on the same held-out recordings. Frozen with Part 16 of docs/PREREGISTRATION.md.

End-to-end model: Part 9's clip classifier (run_transfer.Clip: attention pooling over the frozen AST frames, trained
directly on record labels), unchanged, with its epochs chosen by 5-fold CV inside the dataset's FIT rows (seed 42;
run_transfer.clip_epochs, cached; ICBHI's computed in the rehearsal, before the freeze). Per (target, seed, outer group g)
of Parts 12-13 (the same splits, seeds and outcome rows): trained on FIT_g's record labels, read on OUT_g. Targets:
sprsound (Part 12 hf2spr), hflung (Part 12 spr2hf), icbhi_rec (Part 13 hf2icbhi and spr2icbhi).

  python run_e2e16.py <target> <seed> [...]                REHEARSAL: FIT -> VAL (and ICBHI's clip epochs)
  PV3_TEST=1 python run_e2e16.py cf <target> <seed> [...]  CROSS-FIT: {ROOT}/e2e16/cf/e2e16_<target>_s<seed>_g<g>.npz
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import hf_common as H                                     # noqa: E402
import run_alloc as RA                                    # noqa: E402
import run_mca as RM                                      # noqa: E402
import run_transfer as RT                                 # noqa: E402
from pv3.data import ROOT, FIT, VAL                       # noqa: E402
from pv3.clf import patient_folds                         # noqa: E402

TARGETS = ('sprsound', 'hflung', 'icbhi_rec')
OUT = os.path.join(ROOT, 'e2e16')


def load(t, mode):
    if t == 'sprsound':
        return RA.load('sprsound', 'cf' if mode == 'cf' else 'rehearsal')
    if t == 'hflung':
        return H.load('hflung')
    return RM.load_icbhi_rec()


def splits(data, t, g):
    return RM.icbhi_splits(data, g) if t == 'icbhi_rec' else RA.outer_splits(data, t, g)


def epochs_for(data, t, test_mode):
    """Part 9's cached epochs for sprsound and hflung (read, never rewritten: transfer/clip_epochs.json is a Part-9
    artifact); ICBHI's by Part 9's procedure (5-fold CV inside FIT, seed 42, the epoch of minimum mean held-out loss),
    cached in e2e16/clip_epochs_icbhi_rec.json."""
    if t != 'icbhi_rec':
        cache = json.load(open(os.path.join(RT.OUT, 'clip_epochs.json')))
        return int(cache[t]['e_star'])
    path = os.path.join(OUT, 'clip_epochs_icbhi_rec.json')
    if os.path.exists(path):
        return int(json.load(open(path))['e_star'])
    if test_mode:
        raise SystemExit('refused: ICBHI clip epochs missing in test mode')
    fit = data.idx(FIT); folds = patient_folds(data.patient[fit], 5, 42); curves = []
    for k in range(5):
        _, c = RT.train_clip(data, fit[folds != k], 420 + k, RT.CLIP['max_epochs'], eval_idx=fit[folds == k])
        curves.append(c)
    mean = np.mean(curves, 0)
    os.makedirs(OUT, exist_ok=True)
    json.dump(dict(e_star=int(mean.argmin()) + 1, curve=[float(x) for x in mean], settings=RT.CLIP), open(path, 'w'), indent=1)
    return int(mean.argmin()) + 1


def main():
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    args = sys.argv[1:]
    mode = 'cf' if args[0] == 'cf' else 'rehearsal'
    t = args[1] if mode == 'cf' else args[0]
    seeds = [int(a) for a in (args[2:] if mode == 'cf' else args[1:])]
    assert t in TARGETS
    if mode == 'rehearsal' and os.environ.get('PV3_TEST') == '1':
        raise SystemExit('rehearsal mode never reads outcome rows; unset PV3_TEST')
    if mode == 'cf':
        if os.environ.get('PV3_TEST') != '1':
            raise SystemExit('cf mode requires PV3_TEST=1 (and the Part-16 freeze)')
        import part16_gate as GATE
        CONST = GATE.freeze_gate()
        assert seeds == CONST['run_seeds'][t], 'seeds differ from the frozen list'
    data = load(t, mode)
    ep = epochs_for(data, t, mode == 'cf')
    if mode == 'rehearsal':
        od = os.path.join(OUT, 'rehearsal'); os.makedirs(od, exist_ok=True)
        fit, val = data.idx(FIT), data.idx(VAL)
        for seed in seeds:
            t0 = time.time()
            m, _ = RT.train_clip(data, fit, seed * 100 + 16, ep)
            pred = RT.clip_predict(m, data, val)
            y = data.diag.cpu().numpy()[val]; ok = y != -100
            np.savez_compressed(os.path.join(od, 'e2e16_%s_seed%d.npz' % (t, seed)), idx=val, y=y, e2e=pred, epochs=np.array(ep))
            print('%s seed %d [%.0fs] VALIDATION: clip epochs %d, accuracy %.3f, majority %.3f' % (
                t, seed, time.time() - t0, ep, (pred[ok] == y[ok]).mean(), (y[ok] == np.bincount(y[ok]).argmax()).mean()), flush=True)
        print('E2E16_DONE REHEARSAL', t, flush=True)
        return
    od = os.path.join(OUT, 'cf'); os.makedirs(od, exist_ok=True)
    if os.path.exists(os.path.join(od, 'SCORED.marker')):
        raise SystemExit('refused: outcomes were already scored')
    crashfix = os.environ.get('PV3_CRASHFIX') == '1'
    h = GATE.part16_hash()
    RA.start_marker(od, 'e2e16_' + t, seeds, crashfix)
    open(os.path.join(od, 'STARTED_e2e16_' + t), 'a').write('part16_hash %s\n' % h)
    for seed in seeds:
        for g in range(RA.G_OUT):
            fo = os.path.join(od, 'e2e16_%s_s%d_g%d.npz' % (t, seed, g))
            if os.path.exists(fo) and not crashfix:
                raise SystemExit('refused: %s exists' % fo)
            if os.path.exists(fo):
                continue
            t0 = time.time()
            fit, _, out_g = splits(data, t, g)
            m, _ = RT.train_clip(data, fit, seed * 100 + 16 + 1000 * g, ep)
            RA.save_atomic(fo, idx=out_g, y=data.diag.cpu().numpy()[out_g], e2e=RT.clip_predict(m, data, out_g), epochs=np.array(ep),
                           part16_hash=h)
            print('%s seed %d group %d done [%.0fs] (outcomes saved, not printed)' % (t, seed, g, time.time() - t0), flush=True)
    print('E2E16_DONE CF', t, flush=True)


if __name__ == '__main__':
    main()
