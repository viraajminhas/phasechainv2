"""Per-class logit-bias calibration for the v10 ICBHI ensemble.

Closes the AUROC/ICBHI gap by tuning a 4-parameter post-hoc transform
(b_0, b_1, b_2, b_3) added to the ensemble logits before argmax. The biases
are searched on a HELD-OUT VAL split (patient-disjoint 20% carve from train,
deterministic by hash(patient_id, val_seed)) and FROZEN before scoring on the
official ICBHI test set. Train, val, and test are mutually patient-disjoint.

This is standard logit recalibration -- the model architecture and weights
are unchanged. AUROC is invariant to per-class bias (rank-preserving), so
only argmax-derived metrics (ICBHI score, F1, recall) move.

Usage:
    python -m eval.calibrate_thresholds \\
        --val-ckpts checkpoints/icbhi_v10_seed42/last.ckpt \\
                    checkpoints/icbhi_v10_seed123/last.ckpt \\
                    checkpoints/icbhi_v10_seed456/last.ckpt \\
        --test-logits results/icbhi_v10_seed42_per_cycle_logits.npz \\
                      results/icbhi_v10_seed123_per_cycle_logits.npz \\
                      results/icbhi_v10_seed456_per_cycle_logits.npz \\
        --cyclic-pad \\
        --run-name icbhi_v10_calibrated
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm
from sklearn.metrics import f1_score

from training.train_per_cycle import PerCyclePipeline, build_cfg
from data.per_cycle import PerCycleDataModule, DEFAULT_CLIP_SEC
from eval.icbhi_score import icbhi_score
from eval.bootstrap import bootstrap_dict_metric, fmt_ci
from eval.eval_per_cycle import auroc_metrics, bootstrap_auroc, load_per_cycle


# ---------------------------------------------------------------------------
# Inference on the val split
# ---------------------------------------------------------------------------

@torch.no_grad()
def collect_val_logits(pipeline, val_loader, device='cuda', desc='val'):
    pipeline.to(device).eval()
    all_logits, all_targets = [], []
    for batch in tqdm(val_loader, desc=desc):
        audio = batch['audio'].to(device)
        logits = pipeline(audio).cpu()
        all_logits.append(logits)
        all_targets.append(batch['finding'])
    return torch.cat(all_logits).numpy(), torch.cat(all_targets).numpy()


def load_test_npz(path: str):
    data = np.load(path, allow_pickle=True)
    return data['logits'], data['targets'], data['recording_ids'], data['cycle_idxs']


# ---------------------------------------------------------------------------
# Calibration: coordinate-descent over per-class biases
# ---------------------------------------------------------------------------

def _icbhi_with_bias(logits: np.ndarray, targets: np.ndarray, biases: np.ndarray) -> float:
    preds = (logits + biases).argmax(axis=-1)
    return float(icbhi_score(preds, targets)['icbhi_score'])


def calibrate_biases(
    logits: np.ndarray,
    targets: np.ndarray,
    grid_step: float = 0.05,
    grid_range: tuple = (-2.5, 2.5),
    n_passes: int = 6,
) -> tuple:
    """Coordinate descent over (b_0, b_1, b_2, b_3) maximizing ICBHI on val.

    Returns (biases, history) where history is the val ICBHI per pass.
    """
    biases = np.zeros(4, dtype=np.float64)
    grid = np.arange(grid_range[0], grid_range[1] + grid_step / 2, grid_step)
    best_score = _icbhi_with_bias(logits, targets, biases)
    history = [(biases.copy(), best_score)]
    print(f'  initial val ICBHI (b=0): {best_score:.4f}')
    for it in range(n_passes):
        improved = False
        for c in range(4):
            best_b_c = biases[c]
            best_local = best_score
            for b in grid:
                trial = biases.copy()
                trial[c] = b
                s = _icbhi_with_bias(logits, targets, trial)
                if s > best_local + 1e-9:
                    best_local = s
                    best_b_c = b
            if best_b_c != biases[c]:
                biases[c] = best_b_c
                best_score = best_local
                improved = True
        history.append((biases.copy(), best_score))
        print(f'  pass {it+1}: val ICBHI = {best_score:.4f}, '
              f'biases = [{biases[0]:+.2f}, {biases[1]:+.2f}, '
              f'{biases[2]:+.2f}, {biases[3]:+.2f}]')
        if not improved:
            break
    return biases, history


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--val-ckpts', nargs='+', required=True,
                   help='v10 .ckpt files. Run val inference for each, then ensemble.')
    p.add_argument('--test-logits', nargs='+', required=True,
                   help='Pre-saved per-cycle test logits .npz files (from eval_per_cycle).')
    p.add_argument('--cyclic-pad', action='store_true',
                   help='REQUIRED for v10 (cyclic padding must match training).')
    p.add_argument('--run-name', default='icbhi_v10_calibrated')
    p.add_argument('--out', default=None)
    p.add_argument('--n-boot', type=int, default=1000)
    p.add_argument('--grid-step', type=float, default=0.05)
    p.add_argument('--grid-range', type=float, nargs=2, default=[-2.5, 2.5])
    args = p.parse_args()

    cfg = build_cfg('lung')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # ---- 1. Build val dataloader (patient-disjoint 20% from train) ----
    if not bool(getattr(cfg.training, 'use_val_split', False)):
        raise RuntimeError(
            'cfg.training.use_val_split must be True so val_dataloader returns the '
            'held-out val carve, not the test set. Check configs/lung.yaml.'
        )
    dm = PerCycleDataModule(
        dataset_name=cfg.dataset.name,
        batch_size=int(getattr(cfg.training, 'per_cycle_batch_size', 32)),
        num_workers=int(cfg.training.num_workers),
        clip_sec=float(getattr(cfg.training, 'per_cycle_clip_sec', DEFAULT_CLIP_SEC)),
        target_sr=int(cfg.audio.sample_rate),
        use_val_split=True,
        val_frac=float(getattr(cfg.training, 'val_frac', 0.20)),
        val_seed=int(getattr(cfg.training, 'val_seed', 42)),
        cyclic_pad=bool(args.cyclic_pad),
    )
    dm.setup()
    val_loader = dm.val_dataloader()
    print(f'Val cycles (patient-disjoint from train AND from test): {len(dm.val_ds)}')

    # ---- 2. Generate val logits per seed, then ensemble ----
    val_logits_per_seed: List[np.ndarray] = []
    val_targets_ref: np.ndarray = None
    for ckpt_path in args.val_ckpts:
        print(f'\nLoading {ckpt_path}')
        pipeline = load_per_cycle(cfg, ckpt_path)
        val_logits, val_targets = collect_val_logits(
            pipeline, val_loader, device=device,
            desc=f'val {Path(ckpt_path).parent.name}',
        )
        val_logits_per_seed.append(val_logits)
        if val_targets_ref is None:
            val_targets_ref = val_targets
        else:
            assert np.array_equal(val_targets, val_targets_ref), (
                'val targets differ between seeds -- dataloader ordering changed?'
            )
        del pipeline
        torch.cuda.empty_cache()

    val_ensemble_logits = np.stack(val_logits_per_seed, axis=0).mean(axis=0)

    # ---- 3. Load + ensemble test logits ----
    test_arrays = [load_test_npz(p) for p in args.test_logits]
    rids_ref = test_arrays[0][2]
    cidxs_ref = test_arrays[0][3]
    targets_test_ref = test_arrays[0][1]
    for i, (_, t, r, c) in enumerate(test_arrays[1:], start=1):
        assert np.array_equal(t, targets_test_ref), f'test targets differ for source {i}'
        assert np.array_equal(r, rids_ref), f'test recording_ids differ for source {i}'
        assert np.array_equal(c, cidxs_ref), f'test cycle_idxs differ for source {i}'
    test_ensemble_logits = np.stack([a[0] for a in test_arrays], axis=0).mean(axis=0)
    targets_test = targets_test_ref
    print(f'\nTest cycles in ensemble: {len(targets_test)}')

    # ---- 4. Search per-class biases on val ----
    print('\n----- Calibrating biases on val (coordinate descent) -----')
    biases, history = calibrate_biases(
        val_ensemble_logits, val_targets_ref,
        grid_step=args.grid_step, grid_range=tuple(args.grid_range),
    )
    final_val = _icbhi_with_bias(val_ensemble_logits, val_targets_ref, biases)
    raw_val = _icbhi_with_bias(val_ensemble_logits, val_targets_ref, np.zeros(4))
    print(f'\n  val ICBHI raw (b=0):       {raw_val:.4f}')
    print(f'  val ICBHI calibrated:      {final_val:.4f}    ({final_val - raw_val:+.4f})')
    print(f'  selected biases: {biases.tolist()}')

    # ---- 5. Apply biases to test, score ----
    test_calibrated = test_ensemble_logits + biases
    preds_calibrated = test_calibrated.argmax(axis=-1)
    preds_raw = test_ensemble_logits.argmax(axis=-1)

    # Bootstrap CIs on calibrated test
    sc_cal = icbhi_score(preds_calibrated, targets_test)
    sc_raw = icbhi_score(preds_raw, targets_test)
    icbhi_ci = bootstrap_dict_metric(
        icbhi_score, preds_calibrated, targets_test,
        keys=['icbhi_score', 'sensitivity', 'specificity'],
        n_boot=args.n_boot,
    )

    # AUROC is invariant to constant per-class bias added to logits, but
    # softmax probabilities change -- recompute on calibrated softmax for completeness.
    probs_cal = F.softmax(torch.from_numpy(test_calibrated), dim=-1).numpy()
    auroc_pt = auroc_metrics(probs_cal, targets_test)
    auroc_ci = bootstrap_auroc(probs_cal, targets_test, n_boot=args.n_boot)

    macro_f1_cal = float(f1_score(targets_test, preds_calibrated, average='macro', zero_division=0))
    macro_f1_raw = float(f1_score(targets_test, preds_raw, average='macro', zero_division=0))

    # ---- 6. Print ----
    print(f'\n========== ENSEMBLE TEST: BEFORE vs AFTER calibration ==========')
    print(f'  ICBHI raw       : {sc_raw["icbhi_score"]:.4f}    '
          f'(Sp {sc_raw["specificity"]:.3f} / Se {sc_raw["sensitivity"]:.3f})')
    print(f'  ICBHI calibrated: {fmt_ci(icbhi_ci["icbhi_score"])}    '
          f'(Sp {sc_cal["specificity"]:.3f} / Se {sc_cal["sensitivity"]:.3f})')
    print(f'  Per-class recall raw       : {[f"{v:.3f}" for v in sc_raw["per_class_recall"]]}')
    print(f'  Per-class recall calibrated: {[f"{v:.3f}" for v in sc_cal["per_class_recall"]]}')
    print(f'  Macro-F1 raw / calibrated  : {macro_f1_raw:.3f} / {macro_f1_cal:.3f}')
    print('\n----- AUROC (one-vs-rest, post-calibration) -----')
    print(f'  Macro AUROC:    {fmt_ci(auroc_ci["macro_auroc"])}')
    for i, name in enumerate(['normal', 'crackle', 'wheeze', 'both']):
        ci_i = auroc_ci.get(f'auroc_class_{i}')
        if ci_i is not None:
            print(f'  AUROC {name:<8}: {fmt_ci(ci_i)}')

    # ---- 7. Save ----
    out_path = args.out or f'results/{args.run_name}_eval.json'
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump({
            'run_name':            args.run_name,
            'val_ckpts':           args.val_ckpts,
            'test_logits_sources': args.test_logits,
            'n_val_cycles':        int(len(val_targets_ref)),
            'n_test_cycles':       int(len(targets_test)),
            'biases':              biases.tolist(),
            'val_icbhi_raw':       raw_val,
            'val_icbhi_calibrated': final_val,
            'icbhi_raw':           sc_raw,
            'icbhi_calibrated':    sc_cal,
            'icbhi_ci':            icbhi_ci,
            'macro_f1_raw':        macro_f1_raw,
            'macro_f1_calibrated': macro_f1_cal,
            'auroc':               auroc_pt,
            'auroc_ci':            auroc_ci,
            'history':             [
                {'pass': i, 'biases': bs.tolist(), 'val_icbhi': sc}
                for i, (bs, sc) in enumerate(history)
            ],
        }, f, indent=2)
    print(f'\nSaved: {out_path}')


if __name__ == '__main__':
    main()
