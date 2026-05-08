"""Recording-level abstention test — PRM's native granularity.

The cycle-level abstention test (eval/strengthen.py / eval/cycle_abstention.py)
showed that softmax-temperature-scaled confidence beats PRM at cycle ranking,
because softmax operates per-cycle while PRM operates per-recording. This
script runs the FAIR matchup: keep top-X% of RECORDINGS by each source's
recording-level confidence, compute ICBHI on the cycles in retained recordings.

Confidence sources tested:
  PRM_min         min over 4 PRM step scores (weakest-link interpretation)
  PRM_step3       just the per-cycle-finding step's PRM score
  PRM_product     product of all 4 step scores
  PRM_mean        mean of all 4 step scores
  Softmax_min     min cycle-level max-softmax across the recording's cycles
  Softmax_mean    mean cycle-level max-softmax across cycles
  SoftmaxTS_min   same with temperature scaling at T=0.70
  SoftmaxTS_mean  same

Output: results/icbhi_recording_abstention.json with all source curves +
the headline pairwise comparisons (best-PRM vs best-Softmax-TS).

Usage:
    python -m eval.recording_abstention lung \\
        --pipeline-ckpt 'checkpoints/icbhi_v7_seed42/<best>.ckpt' \\
        --prm-ckpt 'checkpoints/icbhi_prm/<best>.ckpt' \\
        --best-of-n 8 --n-perm 10000
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from tqdm.auto import tqdm

from training.train_classifier import build_cfg
from training.train_prm import load_pipeline as load_pipeline_state
from data.dataloaders import PhaseVerifyDataModule
from inference.reasoning_chain import run_chain
from inference.best_of_n import best_of_n
from training.perturbations import step_labels_for_chain
from eval.run_eval import load_prm
from eval.icbhi_score import icbhi_score


# ---------------------------------------------------------------------------
# Single inference pass: per-recording PRM + per-cycle softmax + GT
# ---------------------------------------------------------------------------

@torch.no_grad()
def collect(pipeline, prm, dataloader, n: int = 8, device: str = 'cuda'):
    pipeline.eval().to(device)
    prm.eval().to(device)

    rec_to_cycle_logits: Dict[str, np.ndarray] = {}    # rid -> [n_cycles, 4]
    rec_to_cycle_targets: Dict[str, np.ndarray] = {}   # rid -> [n_cycles]
    rec_to_prm: Dict[str, np.ndarray] = {}             # rid -> [4]

    for batch in tqdm(dataloader, desc='collect'):
        batch_dev = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
        det = run_chain(pipeline, batch_dev, sample=False)
        finding_logits = det['finding_logits'].cpu().numpy()      # [B, max_cycles, 4]
        cycle_findings = batch['cycle_findings'].numpy()
        cycle_mask = batch['cycle_mask'].bool().numpy()
        bon = best_of_n(pipeline, prm, batch_dev, n=n)
        prm_scores = bon['best_scores'].cpu().numpy()            # [B, 4]
        rids = batch['recording_id']
        for b in range(finding_logits.shape[0]):
            rid = rids[b]
            valid = cycle_mask[b] & (cycle_findings[b] != -100)
            if not valid.any():
                continue
            rec_to_cycle_logits[rid] = finding_logits[b][valid]
            rec_to_cycle_targets[rid] = cycle_findings[b][valid]
            rec_to_prm[rid] = prm_scores[b]
    return rec_to_cycle_logits, rec_to_cycle_targets, rec_to_prm


# ---------------------------------------------------------------------------
# Confidence sources (per recording)
# ---------------------------------------------------------------------------

def _max_softmax_per_cycle(logits: np.ndarray, T: float = 1.0) -> np.ndarray:
    s = logits / T
    p = np.exp(s - s.max(axis=-1, keepdims=True))
    p = p / p.sum(axis=-1, keepdims=True)
    return p.max(axis=-1)


def build_recording_confidences(rec_to_logits, rec_to_prm, T: float = 0.70) -> Dict[str, np.ndarray]:
    """Returns dict source_name -> [n_recordings] confidence array, plus the
    aligned recording_id list."""
    rids = sorted(rec_to_logits.keys())
    n = len(rids)
    # PRM-derived
    prm_min = np.array([rec_to_prm[r].min() for r in rids])
    prm_step3 = np.array([rec_to_prm[r][2] for r in rids])
    prm_prod = np.array([np.prod(rec_to_prm[r]) for r in rids])
    prm_mean = np.array([rec_to_prm[r].mean() for r in rids])
    # Softmax-derived (aggregate per-cycle max-softmax across the recording)
    cyc_max_sm = {r: _max_softmax_per_cycle(rec_to_logits[r], T=1.0) for r in rids}
    cyc_max_sm_ts = {r: _max_softmax_per_cycle(rec_to_logits[r], T=T) for r in rids}
    sm_min = np.array([cyc_max_sm[r].min() for r in rids])
    sm_mean = np.array([cyc_max_sm[r].mean() for r in rids])
    sm_ts_min = np.array([cyc_max_sm_ts[r].min() for r in rids])
    sm_ts_mean = np.array([cyc_max_sm_ts[r].mean() for r in rids])
    return rids, {
        'PRM_min':        prm_min,
        'PRM_step3':      prm_step3,
        'PRM_product':    prm_prod,
        'PRM_mean':       prm_mean,
        'Softmax_min':    sm_min,
        'Softmax_mean':   sm_mean,
        'SoftmaxTS_min':  sm_ts_min,
        'SoftmaxTS_mean': sm_ts_mean,
    }


# ---------------------------------------------------------------------------
# Recording-level abstention -> cycle-level ICBHI on retained set
# ---------------------------------------------------------------------------

def icbhi_at_coverage_records(rids_sorted: List, rec_to_logits, rec_to_targets,
                              confidence: np.ndarray, coverage: float) -> float:
    n_keep = max(1, int(round(coverage * len(rids_sorted))))
    keep_idx = np.argsort(-confidence)[:n_keep]
    keep_rids = [rids_sorted[i] for i in keep_idx]
    preds = np.concatenate([rec_to_logits[r].argmax(axis=-1) for r in keep_rids])
    tgts = np.concatenate([rec_to_targets[r] for r in keep_rids])
    return float(icbhi_score(preds, tgts)['icbhi_score'])


def random_distribution(rids_sorted: List, rec_to_logits, rec_to_targets,
                        coverage: float, n_perm: int = 10000, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = len(rids_sorted)
    n_keep = max(1, int(round(coverage * n)))
    out = np.empty(n_perm, dtype=np.float64)
    for i in range(n_perm):
        keep_idx = rng.choice(n, size=n_keep, replace=False)
        keep_rids = [rids_sorted[j] for j in keep_idx]
        preds = np.concatenate([rec_to_logits[r].argmax(axis=-1) for r in keep_rids])
        tgts = np.concatenate([rec_to_targets[r] for r in keep_rids])
        out[i] = icbhi_score(preds, tgts)['icbhi_score']
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument('dataset', choices=['lung', 'heart'])
    p.add_argument('--pipeline-ckpt', required=True)
    p.add_argument('--prm-ckpt', required=True)
    p.add_argument('--best-of-n', type=int, default=8)
    p.add_argument('--n-perm', type=int, default=10000)
    p.add_argument('--T', type=float, default=0.70)
    p.add_argument('--coverages', nargs='+', type=float, default=[0.9, 0.7, 0.5])
    p.add_argument('--out', default=None)
    args = p.parse_args()

    cfg = build_cfg(args.dataset)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Loading pipeline: {args.pipeline_ckpt}')
    pipeline = load_pipeline_state(cfg, args.pipeline_ckpt)
    print(f'Loading PRM:      {args.prm_ckpt}')
    prm = load_prm(cfg, args.prm_ckpt)
    dm = PhaseVerifyDataModule(
        dataset_name=cfg.dataset.name,
        batch_size=int(cfg.training.batch_size),
        num_workers=int(cfg.training.num_workers),
        max_cycles=int(cfg.cycle.max_cycles),
        n_phase_bins=int(cfg.cycle.n_phase_bins),
    )
    dm.setup()
    test_loader = dm.val_dataloader()
    print(f'Test set: {len(test_loader.dataset)} recordings')

    print('\nCollecting per-recording PRM + per-cycle softmax...')
    rec_to_logits, rec_to_targets, rec_to_prm = collect(
        pipeline, prm, test_loader, n=args.best_of_n, device=device,
    )
    rids, sources = build_recording_confidences(rec_to_logits, rec_to_prm, T=args.T)
    print(f'{len(rids)} recordings, {sum(len(t) for t in rec_to_targets.values())} cycles total')

    # Baseline ICBHI
    all_preds = np.concatenate([rec_to_logits[r].argmax(axis=-1) for r in rids])
    all_tgts = np.concatenate([rec_to_targets[r] for r in rids])
    baseline = icbhi_score(all_preds, all_tgts)
    print(f'\nBaseline ICBHI (cov=1.0): {baseline["icbhi_score"]:.4f} '
          f'(Sp {baseline["specificity"]:.3f} / Se {baseline["sensitivity"]:.3f})')

    results = {
        'baseline_icbhi':   baseline,
        'n_recordings':     len(rids),
        'n_cycles_total':   int(sum(len(t) for t in rec_to_targets.values())),
        'temperature_T':    args.T,
        'coverages':        {},
    }

    for cov in args.coverages:
        print(f'\n========== coverage = {cov:.2f} (recording-level) ==========')
        rand_dist = random_distribution(rids, rec_to_logits, rec_to_targets,
                                        cov, n_perm=args.n_perm)
        rand_mean = float(rand_dist.mean())
        rand_std = float(rand_dist.std())
        print(f'  Random retention: ICBHI = {rand_mean:.4f} ± {rand_std:.4f}')
        cov_results = {
            'coverage':         cov,
            'random_mean':      rand_mean,
            'random_std':       rand_std,
            'sources':          {},
        }
        for src_name, conf in sources.items():
            score = icbhi_at_coverage_records(rids, rec_to_logits, rec_to_targets,
                                              conf, cov)
            lift = score - rand_mean
            p_val = float((np.sum(rand_dist >= score - 1e-12) + 1) / (args.n_perm + 1))
            cov_results['sources'][src_name] = {
                'icbhi':    score,
                'lift':     lift,
                'p_value':  p_val,
            }
            print(f'  {src_name:<18}: ICBHI = {score:.4f}  '
                  f'lift = {lift:+.4f}  p = {p_val:.4f}')
        # Headline pairwise: best PRM source vs best Softmax-TS source
        prm_best = max(['PRM_min', 'PRM_step3', 'PRM_product', 'PRM_mean'],
                       key=lambda k: cov_results['sources'][k]['icbhi'])
        sm_best = max(['SoftmaxTS_min', 'SoftmaxTS_mean'],
                      key=lambda k: cov_results['sources'][k]['icbhi'])
        prm_score = cov_results['sources'][prm_best]['icbhi']
        sm_score = cov_results['sources'][sm_best]['icbhi']
        cov_results['headline'] = {
            'best_prm_source':       prm_best,
            'best_prm_icbhi':        prm_score,
            'best_softmax_ts_source': sm_best,
            'best_softmax_ts_icbhi': sm_score,
            'prm_minus_softmax_ts':  prm_score - sm_score,
        }
        print(f'  HEADLINE: best PRM ({prm_best}) {prm_score:.4f}  vs  '
              f'best Softmax-TS ({sm_best}) {sm_score:.4f}  '
              f'-> diff = {prm_score - sm_score:+.4f}')
        results['coverages'][f'coverage_{cov:.2f}'] = cov_results

    out_path = args.out or f'results/{cfg.dataset.name}_recording_abstention.json'
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f'\nSaved: {out_path}')


if __name__ == '__main__':
    main()
