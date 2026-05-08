"""Three paper-strengthening analyses bundled into one inference pass.

Output: results/icbhi_strengthen.json with sections:

  softmax_baselines : PRM vs softmax-confidence vs temp-scaled-softmax vs random
                      abstention at coverages {0.9, 0.7, 0.5} on the cycle-level
                      ICBHI score. Counters reviewer pushback "is PRM really
                      better than just using softmax confidence?"

  sensitivity_at_spec : Sensitivity (recall on abnormal classes) at fixed
                        specificity points {0.85, 0.90, 0.95}. The clinical
                        reporting convention; BIBM reviewers from biomedical
                        backgrounds expect this format.

  failure_examples : Top-10 test recordings where the chain failed AND the
                     PRM correctly attributed the failure to a wrong step.
                     Shows tangible cases where step-level PRM identifies
                     issues that recording-level confidence cannot.

Usage:
    python -m eval.strengthen lung \\
        --pipeline-ckpt checkpoints/icbhi_v7_seed42/<best>.ckpt \\
        --prm-ckpt checkpoints/icbhi_prm/<best>.ckpt \\
        --best-of-n 8
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from training.train_classifier import build_cfg
from training.train_prm import load_pipeline as load_pipeline_state
from data.dataloaders import PhaseVerifyDataModule
from inference.reasoning_chain import run_chain
from inference.best_of_n import best_of_n
from training.perturbations import step_labels_for_chain
from eval.run_eval import load_prm
from eval.icbhi_score import icbhi_score


STEP_NAMES = ['quality', 'segmentation', 'finding', 'diagnosis']


# ---------------------------------------------------------------------------
# Single inference pass: cycles + PRM scores + step labels in one go
# ---------------------------------------------------------------------------

@torch.no_grad()
def collect_everything(pipeline, prm, dataloader, n: int = 8, device: str = 'cuda'):
    pipeline.eval().to(device)
    prm.eval().to(device)

    all_finding_logits: List[np.ndarray] = []     # [N_cycles, 4]
    all_finding_targets: List[np.ndarray] = []    # [N_cycles]
    all_cycle_recording_ids: List[str] = []
    rec_to_prm_scores: Dict[str, np.ndarray] = {}        # rid -> [4]
    rec_to_step_labels: Dict[str, np.ndarray] = {}       # rid -> [4]

    for batch in tqdm(dataloader, desc='collect'):
        batch_dev = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}

        # Deterministic chain for cycle-level finding logits
        det_chain = run_chain(pipeline, batch_dev, sample=False)
        finding_logits = det_chain['finding_logits'].cpu().numpy()       # [B, max_cycles, 4]
        cycle_findings = batch['cycle_findings'].numpy()                  # [B, max_cycles]
        cycle_mask = batch['cycle_mask'].bool().numpy()

        # PRM step scores from best-of-N (one per recording, per step)
        bon = best_of_n(pipeline, prm, batch_dev, n=n)
        prm_scores = bon['best_scores'].cpu().numpy()                    # [B, 4]

        # Step labels (binary correct/wrong) from the deterministic chain
        step_labels = step_labels_for_chain(det_chain, batch_dev).cpu().numpy()  # [B, 4]

        rids = batch['recording_id']
        for b in range(finding_logits.shape[0]):
            rid = rids[b]
            rec_to_prm_scores[rid] = prm_scores[b]
            rec_to_step_labels[rid] = step_labels[b]
            valid = cycle_mask[b] & (cycle_findings[b] != -100)
            if not valid.any():
                continue
            all_finding_logits.append(finding_logits[b][valid])
            all_finding_targets.append(cycle_findings[b][valid])
            all_cycle_recording_ids.extend([rid] * int(valid.sum()))

    return {
        'finding_logits':   np.concatenate(all_finding_logits, axis=0),     # [N_cycles, 4]
        'finding_targets':  np.concatenate(all_finding_targets, axis=0),    # [N_cycles]
        'cycle_rids':       np.array(all_cycle_recording_ids, dtype=object),
        'rec_to_prm':       rec_to_prm_scores,
        'rec_to_step_labels': rec_to_step_labels,
    }


# ---------------------------------------------------------------------------
# Section A: softmax-confidence vs PRM ablation
# ---------------------------------------------------------------------------

def softmax_max_confidence(finding_logits: np.ndarray, T: float = 1.0) -> np.ndarray:
    """Per-cycle confidence = max softmax probability after temperature scaling."""
    scaled = finding_logits / T
    probs = np.exp(scaled - scaled.max(axis=-1, keepdims=True))
    probs = probs / probs.sum(axis=-1, keepdims=True)
    return probs.max(axis=-1)


def icbhi_at_coverage(preds: np.ndarray, targets: np.ndarray,
                      confidence: np.ndarray, coverage: float) -> float:
    n_keep = max(1, int(round(coverage * len(confidence))))
    keep = np.argsort(-confidence)[:n_keep]
    return float(icbhi_score(preds[keep], targets[keep])['icbhi_score'])


def random_icbhi_distribution(preds: np.ndarray, targets: np.ndarray,
                              coverage: float, n_perm: int = 10000,
                              seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = len(preds)
    n_keep = max(1, int(round(coverage * n)))
    out = np.empty(n_perm, dtype=np.float64)
    for i in range(n_perm):
        keep = rng.choice(n, size=n_keep, replace=False)
        out[i] = icbhi_score(preds[keep], targets[keep])['icbhi_score']
    return out


def softmax_baselines(data, n_perm: int = 10000, T_scale: float = 0.70,
                      coverages: Tuple[float, ...] = (0.9, 0.7, 0.5)) -> Dict:
    """Compares PRM-step3 vs raw-softmax vs ts-softmax vs random."""
    finding_logits = data['finding_logits']
    finding_targets = data['finding_targets']
    cycle_rids = data['cycle_rids']
    rec_to_prm = data['rec_to_prm']

    # Per-cycle predictions (deterministic argmax)
    finding_preds = finding_logits.argmax(axis=-1)

    # Per-cycle confidence sources
    conf_prm = np.array([float(rec_to_prm[rid][2]) for rid in cycle_rids])  # step3 score
    conf_softmax = softmax_max_confidence(finding_logits, T=1.0)
    conf_softmax_ts = softmax_max_confidence(finding_logits, T=T_scale)

    # Baseline ICBHI (no abstention)
    baseline = icbhi_score(finding_preds, finding_targets)

    out = {
        'temperature_scaling_T':       T_scale,
        'baseline_icbhi':              baseline,
        'n_test_cycles':               int(len(finding_preds)),
        'coverages':                   {},
    }

    for cov in coverages:
        # Compute each system's ICBHI at this coverage
        prm_icbhi = icbhi_at_coverage(finding_preds, finding_targets, conf_prm, cov)
        sm_icbhi = icbhi_at_coverage(finding_preds, finding_targets, conf_softmax, cov)
        sm_ts_icbhi = icbhi_at_coverage(finding_preds, finding_targets, conf_softmax_ts, cov)
        rand_dist = random_icbhi_distribution(
            finding_preds, finding_targets, cov, n_perm=n_perm,
        )
        rand_mean = float(rand_dist.mean())
        rand_std = float(rand_dist.std())
        # One-sided p-values vs random
        def _p(score):
            return float((np.sum(rand_dist >= score - 1e-12) + 1) / (n_perm + 1))
        out['coverages'][f'coverage_{cov:.2f}'] = {
            'coverage':       cov,
            'prm_icbhi':      prm_icbhi,
            'softmax_icbhi':  sm_icbhi,
            'softmax_ts_icbhi': sm_ts_icbhi,
            'random_mean':    rand_mean,
            'random_std':     rand_std,
            'lift_prm_vs_random':       prm_icbhi - rand_mean,
            'lift_softmax_vs_random':   sm_icbhi - rand_mean,
            'lift_softmax_ts_vs_random': sm_ts_icbhi - rand_mean,
            'p_prm_vs_random':          _p(prm_icbhi),
            'p_softmax_vs_random':      _p(sm_icbhi),
            'p_softmax_ts_vs_random':   _p(sm_ts_icbhi),
            'lift_prm_vs_softmax':      prm_icbhi - sm_icbhi,
            'lift_prm_vs_softmax_ts':   prm_icbhi - sm_ts_icbhi,
        }
    return out


# ---------------------------------------------------------------------------
# Section B: sensitivity at fixed specificity
# ---------------------------------------------------------------------------

def sensitivity_at_spec(data, sp_targets: Tuple[float, ...] = (0.85, 0.90, 0.95)) -> Dict:
    """Binary normal-vs-abnormal sweep on cycle-level finding logits.
    For each cycle: p_abnormal = 1 - softmax(class=normal). Sweep tau; if
    p_abnormal > tau predict the most likely abnormal class else predict normal.
    Report (Sp, Se) curve and Se at fixed Sp targets."""
    finding_logits = data['finding_logits']
    finding_targets = data['finding_targets']

    probs = np.exp(finding_logits - finding_logits.max(axis=-1, keepdims=True))
    probs = probs / probs.sum(axis=-1, keepdims=True)
    p_abnormal = 1.0 - probs[:, 0]                                # [N]
    abnormal_argmax = 1 + probs[:, 1:].argmax(axis=-1)            # most likely abnormal class

    normal_mask = (finding_targets == 0)
    abnormal_mask = (finding_targets > 0)

    taus = np.linspace(0.0, 1.0, 201)
    sp_curve, se_curve = [], []
    for tau in taus:
        preds = np.where(p_abnormal > tau, abnormal_argmax, 0)
        sp = float((preds[normal_mask] == 0).mean()) if normal_mask.any() else float('nan')
        # Sensitivity = mean recall over abnormal classes (ICBHI convention)
        se_per_class = []
        for c in (1, 2, 3):
            m = finding_targets == c
            if m.any():
                se_per_class.append(float((preds[m] == c).mean()))
        se = float(np.mean(se_per_class)) if se_per_class else float('nan')
        sp_curve.append(sp)
        se_curve.append(se)
    sp_arr = np.array(sp_curve)
    se_arr = np.array(se_curve)

    # For each target Sp, find Se at the threshold whose Sp >= target (highest Se among those)
    out = {'thresholds_n': len(taus), 'targets': {}, 'curve': []}
    for sp_t in sp_targets:
        valid = sp_arr >= sp_t
        if valid.any():
            best_idx = np.argmax(se_arr * valid)
            out['targets'][f'Sp_{sp_t:.2f}'] = {
                'tau':        float(taus[best_idx]),
                'specificity': float(sp_arr[best_idx]),
                'sensitivity': float(se_arr[best_idx]),
            }
        else:
            out['targets'][f'Sp_{sp_t:.2f}'] = None

    # Coarse sample of the curve for plotting
    idxs = np.linspace(0, len(taus) - 1, 21).astype(int)
    out['curve'] = [
        {'tau': float(taus[i]), 'sp': float(sp_arr[i]), 'se': float(se_arr[i])}
        for i in idxs
    ]
    return out


# ---------------------------------------------------------------------------
# Section C: failure-mode case studies
# ---------------------------------------------------------------------------

def failure_examples(data, top_k: int = 10) -> Dict:
    """Find recordings where the chain failed AND PRM correctly localized the failure.
    Returns the top-K by 'clarity' (how confident PRM is about the wrong step)."""
    rec_to_prm = data['rec_to_prm']
    rec_to_lbl = data['rec_to_step_labels']

    candidates = []
    for rid in rec_to_prm:
        prm_s = rec_to_prm[rid]
        labels = rec_to_lbl[rid]                             # [4] binary, 1 = correct
        wrong_steps = np.where(labels == 0)[0]
        if len(wrong_steps) == 0:
            continue                                          # chain succeeded -- skip
        argmin_step = int(prm_s.argmin())
        prm_correct = labels[argmin_step] == 0                # PRM blamed an actually-wrong step
        if not prm_correct:
            continue
        # Clarity = how much lower PRM's blamed step is than the next-lowest score
        sorted_scores = np.sort(prm_s)
        clarity = float(sorted_scores[1] - sorted_scores[0])   # gap between min and 2nd-min
        candidates.append({
            'recording_id':       str(rid),
            'prm_scores':         [float(s) for s in prm_s],
            'step_labels':        [int(l) for l in labels],
            'blamed_step':        STEP_NAMES[argmin_step],
            'blamed_step_idx':    argmin_step,
            'wrong_steps':        [STEP_NAMES[i] for i in wrong_steps],
            'min_prm_score':      float(prm_s[argmin_step]),
            'clarity':            clarity,
        })

    # Sort by clarity descending (most confident attributions first)
    candidates.sort(key=lambda c: -c['clarity'])
    return {
        'n_failed_chains':           sum(1 for rid in rec_to_lbl
                                          if (rec_to_lbl[rid] == 0).any()),
        'n_correct_attributions':    len(candidates),
        'attribution_accuracy':      len(candidates) / max(1, sum(1 for rid in rec_to_lbl
                                                                  if (rec_to_lbl[rid] == 0).any())),
        'top_examples':              candidates[:top_k],
    }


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
    p.add_argument('--T', type=float, default=0.70,
                   help='Temperature for temperature-scaling baseline (from existing eval)')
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

    print('\nRunning single inference pass (deterministic + best-of-N + step labels)...')
    data = collect_everything(pipeline, prm, test_loader,
                              n=args.best_of_n, device=device)
    print(f'Collected {len(data["finding_targets"])} cycles, '
          f'{len(data["rec_to_prm"])} recordings')

    # ---- A. softmax baselines ----
    print('\n========== A. SOFTMAX BASELINES (PRM vs softmax confidence) ==========')
    sba = softmax_baselines(data, n_perm=args.n_perm, T_scale=args.T)
    for cov_key, r in sba['coverages'].items():
        print(f'\n  {cov_key}:')
        print(f'    PRM        : ICBHI {r["prm_icbhi"]:.4f}  vs random {r["random_mean"]:.4f}  '
              f'lift {r["lift_prm_vs_random"]:+.4f}  p={r["p_prm_vs_random"]:.4f}')
        print(f'    Softmax    : ICBHI {r["softmax_icbhi"]:.4f}  vs random {r["random_mean"]:.4f}  '
              f'lift {r["lift_softmax_vs_random"]:+.4f}  p={r["p_softmax_vs_random"]:.4f}')
        print(f'    Softmax-TS : ICBHI {r["softmax_ts_icbhi"]:.4f}  vs random {r["random_mean"]:.4f}  '
              f'lift {r["lift_softmax_ts_vs_random"]:+.4f}  p={r["p_softmax_ts_vs_random"]:.4f}')
        print(f'    PRM minus Softmax-TS lift: {r["lift_prm_vs_softmax_ts"]:+.4f}')

    # ---- B. sensitivity at fixed specificity ----
    print('\n========== B. SENSITIVITY @ FIXED SPECIFICITY ==========')
    sas = sensitivity_at_spec(data)
    for k, v in sas['targets'].items():
        if v is None:
            print(f'  {k}: not achievable')
        else:
            print(f'  {k}: tau={v["tau"]:.3f}  Sp={v["specificity"]:.3f}  Se={v["sensitivity"]:.3f}')

    # ---- C. failure examples ----
    print('\n========== C. FAILURE-MODE CASE STUDIES ==========')
    fea = failure_examples(data, top_k=10)
    print(f'  Failed chains:        {fea["n_failed_chains"]}')
    print(f'  Correct attributions: {fea["n_correct_attributions"]}')
    print(f'  Attribution accuracy: {fea["attribution_accuracy"]:.3f}')
    print(f'\n  Top-5 cleanest attributions (highest clarity = score gap):')
    for ex in fea['top_examples'][:5]:
        print(f'    {ex["recording_id"]}: blamed {ex["blamed_step"]} '
              f'(score {ex["min_prm_score"]:.3f}, clarity {ex["clarity"]:.3f})  '
              f'actual wrong: {ex["wrong_steps"]}')

    # Save
    out_path = args.out or f'results/{cfg.dataset.name}_strengthen.json'
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump({
            'softmax_baselines':    sba,
            'sensitivity_at_spec':  sas,
            'failure_examples':     fea,
        }, f, indent=2, default=str)
    print(f'\nSaved: {out_path}')


if __name__ == '__main__':
    main()
