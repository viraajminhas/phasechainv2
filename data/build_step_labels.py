"""Build step labels and cache preprocessed audio for PhaseVerify.

For each record in a dataset (ICBHI or CirCor):
    1. Load + preprocess the audio.
    2. Cache the preprocessed audio to /content/audio_cache/{dataset}/{rid}.npy
       (fast SSD; survives the current Colab session).
    3. Compute step labels:
         - step1_quality:    SNR + cycle-count gate (programmatic)
         - step2_pred_iou:   IoU between detector cycles and GT cycles (programmatic)
         - step3_findings:   per-cycle finding labels (from dataset GT)
         - step4_diagnosis:  recording-level diagnosis (from dataset GT)
    4. Append step labels to step_labels/{dataset}_labels.jsonl (Drive, persistent).

After all records:
    5. Bundle cached audio into a single archive step_labels/{dataset}_audio.npz
       (Drive). Single-file copy is much faster than restoring 4000 small files.

Session-start rehydration (handled in data/dataloaders.py):
    np.load('step_labels/icbhi_audio.npz') -> expand to /content/audio_cache/icbhi/*.npy

Usage:
    python -m data.build_step_labels lung
    python -m data.build_step_labels heart
    python -m data.build_step_labels both
"""

from __future__ import annotations
import json
import os
import sys
from pathlib import Path
from typing import List

import numpy as np
from tqdm.auto import tqdm
from omegaconf import OmegaConf

from data.preprocess import preprocess_modality
from data.cycle_segment import detect_cycles, boundary_iou


def _content_cache_dir(dataset_name: str) -> Path:
    """Return /content/audio_cache/{dataset} (creating if needed)."""
    p = Path('/content/audio_cache') / dataset_name
    p.mkdir(parents=True, exist_ok=True)
    return p


def build_one_dataset(dataset: str, max_records: int = -1, save_npz_bundle: bool = True):
    """Build labels and cache for one dataset name in {'lung', 'heart'}."""
    if dataset not in ('lung', 'heart'):
        raise ValueError(f'dataset must be lung|heart, got {dataset!r}')

    base = OmegaConf.load('configs/base.yaml')
    spec = OmegaConf.load(f'configs/{dataset}.yaml')
    cfg = OmegaConf.merge(base, spec)

    name = cfg.dataset.name              # 'icbhi' | 'circor'
    modality = cfg.dataset.modality      # 'lung' | 'heart'
    print(f'\n=== Building cache for {name} ({modality}) ===')

    if name == 'icbhi':
        from data.icbhi import build_icbhi_records
        records = build_icbhi_records(cfg.dataset.raw_dir, cfg.dataset.splits_file)
    elif name == 'circor':
        from data.circor import build_circor_records
        records = build_circor_records(cfg.dataset.raw_dir, cfg.dataset.splits_file)
    else:
        raise ValueError(f'Unknown dataset name in config: {name!r}')

    if max_records > 0:
        records = records[:max_records]
    print(f'Records to process: {len(records)}')

    audio_cache = _content_cache_dir(name)
    labels_path = Path(cfg.paths.step_labels) / f'{name}_labels.jsonl'
    labels_path.parent.mkdir(parents=True, exist_ok=True)

    audio_dict: dict = {}
    n_processed = 0
    n_skipped = 0
    skip_reasons: List[str] = []

    with open(labels_path, 'w') as f:
        for rec in tqdm(records, desc=f'{name}'):
            try:
                p = preprocess_modality(
                    rec.wav_path,
                    modality=modality,
                    target_sr=cfg.audio.sample_rate,
                    target_length_sec=cfg.audio.window_sec,
                )
            except Exception as e:
                n_skipped += 1
                skip_reasons.append(f'{rec.recording_id}: preprocess fail: {e}')
                continue

            # Cache audio (float16 to halve disk usage; converted back to fp32 in dataloader)
            audio_f16 = p.audio.astype(np.float16)
            np.save(audio_cache / f'{rec.recording_id}.npy', audio_f16)
            audio_dict[rec.recording_id] = audio_f16

            # GT cycles + per-cycle findings (modality-specific)
            if name == 'icbhi':
                gt_cycles = [(s, e) for s, e, _, _ in rec.cycles]
                cycle_findings = list(rec.cycle_findings)
            else:  # circor
                gt_cycles = list(rec.cycles)
                # Patient-level finding repeated per cycle (degenerate but consistent;
                # IGNORE_INDEX for Murmur=Unknown)
                cycle_findings = [int(rec.finding_id)] * len(rec.cycles)

            # Predicted cycles + IoU vs GT (programmatic step-2 signal)
            pred_cycles = detect_cycles(p.audio, p.sr, modality=modality)
            iou = boundary_iou(pred_cycles, gt_cycles) if pred_cycles else 0.0

            # Step-1 quality gate: SNR threshold + minimum cycle count
            step1_quality = int(
                p.snr_db > cfg.quality_gate.min_snr_db
                and len(rec.cycles) >= cfg.quality_gate.min_cycles_detected
            )

            label = {
                'recording_id':   rec.recording_id,
                'patient_id':     int(rec.patient_id),
                'split':          rec.split,
                'snr_db':         float(p.snr_db),
                'n_cycles_gt':    len(rec.cycles),
                'n_cycles_pred':  len(pred_cycles),
                'step1_quality':  step1_quality,
                'step2_pred_iou': float(iou),
                'step3_findings': cycle_findings,
                'step4_diagnosis': int(rec.diagnosis_id),
                'gt_cycles':      [(float(s), float(e)) for s, e in gt_cycles],
                'pred_cycles':    [(float(s), float(e)) for s, e in pred_cycles],
            }
            f.write(json.dumps(label) + '\n')
            n_processed += 1

    print(f'\nProcessed: {n_processed}  Skipped: {n_skipped}')
    if skip_reasons:
        print(f'First 5 skip reasons:')
        for r in skip_reasons[:5]:
            print(f'  {r}')
    print(f'Labels file:  {labels_path}  ({labels_path.stat().st_size / 1e6:.1f} MB)')
    print(f'Audio cache:  {audio_cache}/  ({len(list(audio_cache.glob("*.npy")))} files)')

    # Bundle audio for fast Drive->Colab transfer at next session start
    if save_npz_bundle and audio_dict:
        bundle_path = Path(cfg.paths.step_labels) / f'{name}_audio.npz'
        print(f'\nBundling {len(audio_dict)} audio arrays to {bundle_path} ...')
        np.savez_compressed(bundle_path, **audio_dict)
        print(f'Bundle size: {bundle_path.stat().st_size / 1e9:.2f} GB  (Drive, persistent)')


def rebuild_labels_only(dataset: str):
    """Regenerate step_labels/{name}_labels.jsonl from records + cached audio.

    Use this when the JSONL got truncated (e.g., by a smoke-test run with
    max_records) but the .npy audio cache + .npz bundle are still good.
    Skips preprocessing entirely -- reads cached audio for SNR/IoU only.

    Takes ~1-2 min for ICBHI, ~5-7 min for CirCor.
    """
    if dataset not in ('lung', 'heart'):
        raise ValueError(f'dataset must be lung|heart, got {dataset!r}')

    base = OmegaConf.load('configs/base.yaml')
    spec = OmegaConf.load(f'configs/{dataset}.yaml')
    cfg = OmegaConf.merge(base, spec)
    name = cfg.dataset.name
    modality = cfg.dataset.modality

    print(f'\n=== Rebuilding labels-only for {name} ({modality}) ===')

    if name == 'icbhi':
        from data.icbhi import build_icbhi_records
        records = build_icbhi_records(cfg.dataset.raw_dir, cfg.dataset.splits_file)
    elif name == 'circor':
        from data.circor import build_circor_records
        records = build_circor_records(cfg.dataset.raw_dir, cfg.dataset.splits_file)
    else:
        raise ValueError(f'Unknown dataset name: {name!r}')

    audio_cache = _content_cache_dir(name)
    labels_path = Path(cfg.paths.step_labels) / f'{name}_labels.jsonl'
    labels_path.parent.mkdir(parents=True, exist_ok=True)

    n_processed = 0
    n_skipped = 0
    with open(labels_path, 'w') as f:
        for rec in tqdm(records, desc=name):
            cache_path = audio_cache / f'{rec.recording_id}.npy'
            if not cache_path.exists():
                n_skipped += 1
                continue
            try:
                audio = np.load(cache_path).astype(np.float32)
            except Exception:
                n_skipped += 1
                continue

            from data.preprocess import estimate_snr_db
            snr_db = estimate_snr_db(audio, sr=cfg.audio.sample_rate)

            if name == 'icbhi':
                gt_cycles = [(s, e) for s, e, _, _ in rec.cycles]
                cycle_findings = list(rec.cycle_findings)
            else:
                gt_cycles = list(rec.cycles)
                cycle_findings = [int(rec.finding_id)] * len(rec.cycles)

            pred_cycles = detect_cycles(audio, cfg.audio.sample_rate, modality=modality)
            iou = boundary_iou(pred_cycles, gt_cycles) if pred_cycles else 0.0

            step1_quality = int(
                snr_db > cfg.quality_gate.min_snr_db
                and len(rec.cycles) >= cfg.quality_gate.min_cycles_detected
            )

            label = {
                'recording_id':   rec.recording_id,
                'patient_id':     int(rec.patient_id),
                'split':          rec.split,
                'snr_db':         float(snr_db),
                'n_cycles_gt':    len(rec.cycles),
                'n_cycles_pred':  len(pred_cycles),
                'step1_quality':  step1_quality,
                'step2_pred_iou': float(iou),
                'step3_findings': cycle_findings,
                'step4_diagnosis': int(rec.diagnosis_id),
                'gt_cycles':      [(float(s), float(e)) for s, e in gt_cycles],
                'pred_cycles':    [(float(s), float(e)) for s, e in pred_cycles],
            }
            f.write(json.dumps(label) + '\n')
            n_processed += 1

    print(f'\nProcessed: {n_processed}  Skipped: {n_skipped}')
    print(f'Labels file: {labels_path}  ({labels_path.stat().st_size / 1e6:.1f} MB)')


def rehydrate_audio_cache(dataset_name: str, step_labels_dir: str = 'step_labels'):
    """Expand step_labels/{name}_audio.npz -> /content/audio_cache/{name}/*.npy.

    Called at session start to restore the audio cache from Drive without
    re-running preprocessing. Single .npz transfer >> many small file copies.
    """
    bundle_path = Path(step_labels_dir) / f'{dataset_name}_audio.npz'
    if not bundle_path.exists():
        raise FileNotFoundError(f'Bundle not found: {bundle_path}. Run build_step_labels first.')

    audio_cache = _content_cache_dir(dataset_name)
    print(f'Rehydrating from {bundle_path} -> {audio_cache}/')
    data = np.load(bundle_path)
    for rid in tqdm(data.files, desc=f'rehydrate {dataset_name}'):
        np.save(audio_cache / f'{rid}.npy', data[rid])
    print(f'Restored {len(data.files)} audio files to {audio_cache}/')


if __name__ == '__main__':
    if len(sys.argv) < 2 or sys.argv[1] not in ('lung', 'heart', 'both'):
        print('Usage: python -m data.build_step_labels {lung|heart|both}')
        sys.exit(1)
    target = sys.argv[1]
    if target in ('lung', 'both'):
        build_one_dataset('lung')
    if target in ('heart', 'both'):
        build_one_dataset('heart')
