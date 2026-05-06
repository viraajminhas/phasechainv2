"""End-to-end evaluation pipeline for PhaseVerify.

Loads:
  - A trained pipeline checkpoint (from step 21/22)
  - Optionally a trained PRM checkpoint (from step 25/26)

Runs on the test split of ICBHI or CirCor. For each batch:
  1. Deterministic chain (baseline numbers)
  2. If PRM available: best-of-N stochastic chains, scored by PRM
  3. Collects predictions, scores, step labels

Produces:
  - results/{dataset}_eval.json    (all metrics + raw predictions)
  - Console summary                 (paper-ready numbers)

Metrics:
  - ICBHI: 4-class (Sp, Se, ICBHI score) + 8-class diagnosis accuracy
  - CirCor: weighted accuracy (PhysioNet 2022) + outcome cost
  - Calibration: ECE, Brier, post-hoc temperature scaling
  - PRM: per-step precision/recall + attribution confusion matrix
  - Abstention: coverage-accuracy curve

Usage:
    python -m eval.run_eval lung  --pipeline-ckpt checkpoints/icbhi_baseline_v1/last.ckpt
    python -m eval.run_eval lung  --pipeline-ckpt <ckpt> --prm-ckpt <prm_ckpt>
    python -m eval.run_eval heart --pipeline-ckpt <ckpt> --prm-ckpt <prm_ckpt> --best-of-n 8
"""

from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from training.train_classifier import PhaseVerifyPipeline, build_cfg
from training.train_prm import load_pipeline as load_pipeline_state
from models.prm import AuscultPRM
from data.dataloaders import PhaseVerifyDataModule
from inference.reasoning_chain import run_chain
from inference.best_of_n import best_of_n
from inference.abstention import (
    abstention_first_below, chain_confidence, coverage_accuracy_curve, per_step_abstention_breakdown,
)
from training.perturbations import step_labels_for_chain
from eval.icbhi_score import icbhi_score, diagnosis_accuracy
from eval.circor_score import circor_murmur_score, outcome_cost_simple
from eval.calibration import expected_calibration_error, brier_score, temperature_scale_search
from eval.per_step_error import (
    per_step_prm_metrics, attribution_confusion_matrix, attribution_summary,
)
from eval.bootstrap import bootstrap_dict_metric, fmt_ci


# -----------------------------------------------------------------------------
# Loading
# -----------------------------------------------------------------------------

def load_prm(cfg, ckpt_path: str) -> AuscultPRM:
    """Build AuscultPRM and load its weights from a Lightning PRMTrainerModule checkpoint."""
    prm = AuscultPRM(
        audio_dim=cfg.aggregator.d_model,
        n_findings=cfg.labels.n_findings,
        n_diagnoses=cfg.labels.n_diagnoses,
        hidden_dim=int(cfg.prm.step_dim),
        dropout=float(cfg.prm.dropout),
    )
    state = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    sd = state['state_dict'] if 'state_dict' in state else state
    # Strip 'prm.' prefix if present (PRMTrainerModule has self.prm = AuscultPRM(...))
    new_sd = {}
    for k, v in sd.items():
        if k.startswith('prm.'):
            new_sd[k[len('prm.'):]] = v
        elif not k.startswith('_pipeline.'):
            new_sd[k] = v
    prm.load_state_dict(new_sd, strict=False)
    prm.eval()
    return prm


# -----------------------------------------------------------------------------
# Eval loops
# -----------------------------------------------------------------------------

@torch.no_grad()
def collect_deterministic(pipeline, dataloader, device='cuda') -> Dict:
    """Single deterministic chain per recording. Returns predictions, probs, targets, step labels."""
    pipeline.eval().to(device)

    all_diag_probs = []
    all_diag_preds = []
    all_diag_targets = []
    all_finding_preds = []
    all_finding_targets = []
    all_quality_preds = []
    all_quality_targets = []
    all_step_labels = {'step1': [], 'step2': [], 'step3': [], 'step4': []}
    all_chain_outputs = []   # for later PRM scoring if requested

    for batch in tqdm(dataloader, desc='deterministic'):
        batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
        chain = run_chain(pipeline, batch, sample=False)

        diag_probs = F.softmax(chain['diagnosis_logits'], dim=-1)
        diag_preds = diag_probs.argmax(dim=-1)
        all_diag_probs.append(diag_probs.cpu())
        all_diag_preds.append(diag_preds.cpu())
        all_diag_targets.append(batch['diagnosis'].cpu())

        finding_pred = chain['finding_logits'].argmax(dim=-1)            # [B, N]
        valid = batch['cycle_findings'] != -100
        all_finding_preds.append(finding_pred[valid].cpu())
        all_finding_targets.append(batch['cycle_findings'][valid].cpu())

        all_quality_preds.append(chain['quality_logits'].argmax(dim=-1).cpu())
        all_quality_targets.append(batch['quality'].cpu())

        # Step labels for PRM evaluation
        step_lbls = step_labels_for_chain(chain, batch)                  # [B, 4]
        for i, k in enumerate(('step1', 'step2', 'step3', 'step4')):
            all_step_labels[k].append(step_lbls[:, i].cpu())

        all_chain_outputs.append({
            **{k: (v.cpu() if torch.is_tensor(v) else v) for k, v in chain.items()},
            'batch_diagnosis': batch['diagnosis'].cpu(),
            'batch_quality': batch['quality'].cpu(),
            'batch_cycle_findings': batch['cycle_findings'].cpu(),
        })

    return {
        'diag_probs':       torch.cat(all_diag_probs, dim=0),
        'diag_preds':       torch.cat(all_diag_preds, dim=0),
        'diag_targets':     torch.cat(all_diag_targets, dim=0),
        'finding_preds':    torch.cat(all_finding_preds, dim=0),
        'finding_targets':  torch.cat(all_finding_targets, dim=0),
        'quality_preds':    torch.cat(all_quality_preds, dim=0),
        'quality_targets':  torch.cat(all_quality_targets, dim=0),
        'step_labels':      {k: torch.cat(v, dim=0) for k, v in all_step_labels.items()},
        'chains':           all_chain_outputs,
    }


@torch.no_grad()
def collect_best_of_n(pipeline, prm, dataloader, n=8, device='cuda') -> Dict:
    """Best-of-N inference per recording. Returns predictions + PRM scores per element."""
    pipeline.eval().to(device)
    prm.eval().to(device)

    all_diag_probs = []
    all_diag_preds = []
    all_diag_targets = []
    all_prm_scores = []
    all_chain_confidence = []
    all_step_labels = {'step1': [], 'step2': [], 'step3': [], 'step4': []}

    for batch in tqdm(dataloader, desc=f'best-of-{n}'):
        batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
        bon = best_of_n(pipeline, prm, batch, n=n)

        best_chain = bon['best_chain']
        best_scores = bon['best_scores']                                 # [B, 4]

        diag_probs = F.softmax(best_chain['diagnosis_logits'], dim=-1)
        diag_preds = diag_probs.argmax(dim=-1)
        all_diag_probs.append(diag_probs.cpu())
        all_diag_preds.append(diag_preds.cpu())
        all_diag_targets.append(batch['diagnosis'].cpu())
        all_prm_scores.append(best_scores.cpu())
        all_chain_confidence.append(chain_confidence(best_scores).cpu())

        step_lbls = step_labels_for_chain(best_chain, batch)
        for i, k in enumerate(('step1', 'step2', 'step3', 'step4')):
            all_step_labels[k].append(step_lbls[:, i].cpu())

    return {
        'diag_probs':         torch.cat(all_diag_probs, dim=0),
        'diag_preds':         torch.cat(all_diag_preds, dim=0),
        'diag_targets':       torch.cat(all_diag_targets, dim=0),
        'prm_scores':         torch.cat(all_prm_scores, dim=0),
        'chain_confidence':   torch.cat(all_chain_confidence, dim=0),
        'step_labels':        {k: torch.cat(v, dim=0) for k, v in all_step_labels.items()},
    }


# -----------------------------------------------------------------------------
# Metric reporting
# -----------------------------------------------------------------------------

def report_metrics(dataset_name: str, det: Dict, bon: Optional[Dict] = None) -> Dict:
    """Compute and pretty-print all paper metrics. Returns a dict for JSON dumping."""
    results = {}

    print(f'\n========== {dataset_name.upper()} -- DETERMINISTIC ==========')

    # 4-class finding (ICBHI cycle task)
    if dataset_name == 'icbhi':
        sc = icbhi_score(det['finding_preds'].numpy(), det['finding_targets'].numpy())
        results['icbhi_finding'] = sc
        # Bootstrap CIs (95%) on the cycle-level metrics
        ci = bootstrap_dict_metric(
            icbhi_score, det['finding_preds'].numpy(), det['finding_targets'].numpy(),
            keys=['icbhi_score', 'sensitivity', 'specificity'],
        )
        results['icbhi_finding_ci'] = ci
        print(f'  ICBHI score:       {fmt_ci(ci["icbhi_score"])}')
        print(f'  Sensitivity:       {fmt_ci(ci["sensitivity"])}')
        print(f'  Specificity:       {fmt_ci(ci["specificity"])}')

        diag = diagnosis_accuracy(det['diag_preds'].numpy(), det['diag_targets'].numpy(), n_classes=8)
        results['icbhi_diagnosis'] = diag
        diag_ci = bootstrap_dict_metric(
            diagnosis_accuracy, det['diag_preds'].numpy(), det['diag_targets'].numpy(),
            keys=['accuracy', 'macro_recall'], n_classes=8,
        )
        results['icbhi_diagnosis_ci'] = diag_ci
        print(f'  Diagnosis acc:     {fmt_ci(diag_ci["accuracy"])}')
        print(f'  Diagnosis macro:   {fmt_ci(diag_ci["macro_recall"])}')

    elif dataset_name == 'circor':
        sc = circor_murmur_score(det['diag_preds'].numpy(), det['diag_targets'].numpy())
        results['circor_murmur'] = sc
        ci = bootstrap_dict_metric(
            circor_murmur_score, det['diag_preds'].numpy(), det['diag_targets'].numpy(),
            keys=['weighted_accuracy', 'accuracy', 'recall_absent', 'recall_present', 'recall_unknown'],
        )
        results['circor_murmur_ci'] = ci
        print(f'  Weighted acc:      {fmt_ci(ci["weighted_accuracy"])}')
        print(f'  Plain acc:         {fmt_ci(ci["accuracy"])}')
        print(f'  Recall (Absent):   {fmt_ci(ci["recall_absent"])}')
        print(f'  Recall (Present):  {fmt_ci(ci["recall_present"])}')
        print(f'  Recall (Unknown):  {fmt_ci(ci["recall_unknown"])}')

        cost = outcome_cost_simple(det['diag_preds'].numpy(), det['diag_targets'].numpy())
        results['circor_outcome_cost'] = cost
        print(f'  Outcome cost:      {cost:.4f}')

    # Calibration
    ece = expected_calibration_error(det['diag_probs'].numpy(), det['diag_targets'].numpy())
    bri = brier_score(det['diag_probs'].numpy(), det['diag_targets'].numpy())
    ts = temperature_scale_search(det['diag_probs'].numpy(), det['diag_targets'].numpy())
    results['calibration'] = {'ece': ece['ece'], 'brier': bri, 'temp_scaling': ts}
    print(f'  ECE:               {ece["ece"]:.4f}')
    print(f'  Brier:             {bri:.4f}')
    print(f'  Temp-scaled ECE:   {ts["ece"]:.4f}  (T={ts["temperature"]:.2f})')

    # PRM step labels (computed against GT for both deterministic and BoN chains)
    step_label_means = {k: float(v.float().mean().item()) for k, v in det['step_labels'].items()}
    results['det_step_label_means'] = step_label_means
    print(f'  Det step correctness rates: {step_label_means}')

    if bon is not None:
        print(f'\n========== {dataset_name.upper()} -- BEST-OF-N + PRM ==========')

        if dataset_name == 'icbhi':
            # NOTE: for ICBHI the "diagnosis" is recording-level disease. Most published
            # ICBHI numbers are on the cycle-level 4-class task; we don't report
            # cycle-level finding from BoN here because chain dropout doesn't change cycle GT.
            diag = diagnosis_accuracy(bon['diag_preds'].numpy(), bon['diag_targets'].numpy(), n_classes=8)
            results['bon_icbhi_diagnosis'] = diag
            print(f'  BoN diagnosis acc: {diag["accuracy"]:.4f}  macro_recall: {diag["macro_recall"]:.4f}')

        elif dataset_name == 'circor':
            sc = circor_murmur_score(bon['diag_preds'].numpy(), bon['diag_targets'].numpy())
            results['bon_circor_murmur'] = sc
            print(f'  BoN weighted acc:  {sc["weighted_accuracy"]:.4f}')

        # Calibration on BoN diagnosis probs
        ece_b = expected_calibration_error(bon['diag_probs'].numpy(), bon['diag_targets'].numpy())
        bri_b = brier_score(bon['diag_probs'].numpy(), bon['diag_targets'].numpy())
        results['bon_calibration'] = {'ece': ece_b['ece'], 'brier': bri_b}
        print(f'  BoN ECE:           {ece_b["ece"]:.4f}')
        print(f'  BoN Brier:         {bri_b:.4f}')

        # PRM evaluation against step labels
        step_metrics = per_step_prm_metrics(bon['prm_scores'], bon['step_labels'], tau=0.6)
        results['prm_step_metrics'] = step_metrics
        print('  PRM step metrics (tau=0.6):')
        for k, m in step_metrics.items():
            print(f'    {k}: acc={m["accuracy"]:.3f}  prec={m["precision"]:.3f}  rec={m["recall"]:.3f}')

        # Attribution confusion matrix
        cm = attribution_confusion_matrix(bon['prm_scores'], bon['step_labels'], tau=0.6)
        summary = attribution_summary(cm)
        results['attribution_cm'] = cm.tolist()
        results['attribution_summary'] = summary
        print(f'  Attribution accuracy on failures: {summary["attribution_accuracy_among_failures"]:.3f}')

        # Coverage-accuracy curve
        cov_curve = coverage_accuracy_curve(
            bon['prm_scores'], bon['diag_preds'], bon['diag_targets'],
        )
        results['coverage_accuracy_curve'] = cov_curve
        print('  Coverage-accuracy curve (tau, coverage, accuracy_of_kept):')
        for tau, cov, acc in cov_curve:
            if cov > 0:
                print(f'    tau={tau:.2f}  cov={cov:.3f}  acc={acc:.4f}')

        # Per-step abstention breakdown
        breakdown = per_step_abstention_breakdown(bon['prm_scores'], tau=0.6)
        results['abstention_breakdown'] = breakdown
        print(f'  Abstention rate (tau=0.6): {breakdown["abstain_rate"]:.3f}  '
              f'breakdown by step: {breakdown["abstain_at_step"]}')

    return results


# -----------------------------------------------------------------------------
# Entry point
# -----------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument('dataset', choices=['lung', 'heart'])
    p.add_argument('--pipeline-ckpt', required=True)
    p.add_argument('--prm-ckpt', default=None)
    p.add_argument('--best-of-n', type=int, default=8)
    p.add_argument('--out', default=None, help='Output JSON path; default results/{name}_eval.json')
    args = p.parse_args()

    cfg = build_cfg(args.dataset)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # Load pipeline
    pipeline = load_pipeline_state(cfg, args.pipeline_ckpt)

    # Data
    dm = PhaseVerifyDataModule(
        dataset_name=cfg.dataset.name,
        batch_size=int(cfg.training.batch_size),
        num_workers=int(cfg.training.num_workers),
        max_cycles=int(cfg.cycle.max_cycles),
        n_phase_bins=int(cfg.cycle.n_phase_bins),
    )
    dm.setup()
    test_loader = dm.val_dataloader()

    print(f'Test set size: {len(test_loader.dataset)}')

    # Deterministic eval
    det = collect_deterministic(pipeline, test_loader, device=device)

    # Optional PRM-guided best-of-N
    bon = None
    if args.prm_ckpt:
        prm = load_prm(cfg, args.prm_ckpt)
        bon = collect_best_of_n(pipeline, prm, test_loader, n=args.best_of_n, device=device)

    # Compute metrics
    results = report_metrics(cfg.dataset.name, det, bon)

    # Save
    out_path = args.out or f'results/{cfg.dataset.name}_eval.json'
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f'\nResults saved to: {out_path}')


if __name__ == '__main__':
    main()
