"""Patient-level CirCor dataset for multimodal 4-location fusion (Step 31).

PhysioNet 2022 evaluates at the *patient* level. Each patient has 1-4
recordings at different auscultation locations (AV, PV, TV, MV). This
dataset yields one item per patient, stacking up to `max_locations` of the
patient's recordings into a single tensor.

Returns dict shape:
    audios            : [max_locations, T_samples]  (zero-padded for missing locations)
    cycle_starts_sec  : [max_locations, max_cycles]
    cycle_ends_sec    : [max_locations, max_cycles]
    cycle_findings    : [max_locations, max_cycles]
    cycle_mask        : [max_locations, max_cycles]
    phase_ids         : [max_locations, max_cycles]
    location_mask     : [max_locations]               True for valid locations
    diagnosis         : long scalar (one label per patient)
    quality           : long scalar (any-good across the patient's recordings)
    patient_id        : int

After collation by collate_patient, the leading batch dim is added: [B, L, ...].
"""

from __future__ import annotations
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

IGNORE_INDEX = -100
LOCATION_ORDER = ['AV', 'PV', 'TV', 'MV', 'Phc']        # canonical sort order


def _quantize_phase(cycle_idx: int, n_cycles: int, n_bins: int) -> int:
    if n_cycles <= 1:
        return 0
    return min(int(cycle_idx * n_bins / n_cycles), n_bins - 1)


def _location_key(location_str: str) -> tuple:
    """Sort key: canonical location order, then numeric suffix (AV_1 before AV_2)."""
    base = location_str.split('_')[0]
    suffix = location_str.split('_')[1] if '_' in location_str else ''
    base_idx = LOCATION_ORDER.index(base) if base in LOCATION_ORDER else len(LOCATION_ORDER)
    return (base_idx, suffix)


class CirCorPatientDataset(Dataset):
    """Yields one patient per __getitem__, stacking up to max_locations recordings."""

    def __init__(
        self,
        split: str = 'train',
        audio_cache_root: str = '/content/audio_cache',
        labels_jsonl: Optional[str] = None,
        max_cycles: int = 60,
        max_locations: int = 4,
        n_phase_bins: int = 4,
    ):
        super().__init__()
        if split not in ('train', 'test', 'all'):
            raise ValueError(f'split must be train|test|all, got {split!r}')

        self.audio_cache_dir = Path(audio_cache_root) / 'circor'
        if labels_jsonl is None:
            labels_jsonl = 'step_labels/circor_labels.jsonl'
        self.labels_jsonl = Path(labels_jsonl)
        self.max_cycles = max_cycles
        self.max_locations = max_locations
        self.n_phase_bins = n_phase_bins

        if not self.labels_jsonl.exists():
            raise FileNotFoundError(f'Labels JSONL missing: {self.labels_jsonl}')

        # Group records by patient_id, filtering to split + cached audio
        by_patient: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
        with open(self.labels_jsonl) as f:
            for line in f:
                rec = json.loads(line.strip())
                if split != 'all' and rec.get('split') != split:
                    continue
                rid = rec['recording_id']
                if not (self.audio_cache_dir / f'{rid}.npy').exists():
                    continue
                # Extract location from recording_id (e.g., '13918_AV' -> 'AV')
                rec['_location'] = '_'.join(rid.split('_')[1:])
                by_patient[int(rec['patient_id'])].append(rec)

        # Sort locations within each patient and cap at max_locations
        self.patients: List[Dict[str, Any]] = []
        for pid, recs in by_patient.items():
            recs.sort(key=lambda r: _location_key(r['_location']))
            if len(recs) > max_locations:
                recs = recs[:max_locations]
            # Patient-level diagnosis: should be identical across recordings of same patient
            diagnosis = recs[0]['step4_diagnosis']
            quality = max(int(r['step1_quality']) for r in recs)
            self.patients.append({
                'patient_id': pid,
                'records':    recs,
                'diagnosis':  int(diagnosis),
                'quality':    int(quality),
            })

    def __len__(self) -> int:
        return len(self.patients)

    def _empty_audio(self, n_samples: int) -> torch.Tensor:
        return torch.zeros(n_samples, dtype=torch.float32)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        p = self.patients[idx]
        recs = p['records']
        L = self.max_locations

        # Probe one audio to get T_samples
        sample_path = self.audio_cache_dir / f'{recs[0]["recording_id"]}.npy'
        sample_audio = np.load(sample_path)
        T = len(sample_audio)

        audios = torch.zeros(L, T, dtype=torch.float32)
        cycle_starts = torch.full((L, self.max_cycles), -1.0, dtype=torch.float32)
        cycle_ends = torch.full((L, self.max_cycles), -1.0, dtype=torch.float32)
        cycle_findings = torch.full((L, self.max_cycles), IGNORE_INDEX, dtype=torch.long)
        cycle_mask = torch.zeros(L, self.max_cycles, dtype=torch.bool)
        phase_ids = torch.zeros(L, self.max_cycles, dtype=torch.long)
        pred_iou = torch.zeros(L, dtype=torch.float32)
        location_mask = torch.zeros(L, dtype=torch.bool)
        location_strs: List[str] = []

        for li, rec in enumerate(recs):
            rid = rec['recording_id']
            audio_path = self.audio_cache_dir / f'{rid}.npy'
            audio = np.load(audio_path).astype(np.float32)
            audios[li] = torch.from_numpy(audio)

            gt_cycles = rec['gt_cycles']
            findings = rec['step3_findings']
            n = len(gt_cycles)
            n_keep = min(n, self.max_cycles)
            for i in range(n_keep):
                s, e = gt_cycles[i]
                cycle_starts[li, i] = float(s)
                cycle_ends[li, i] = float(e)
                cycle_findings[li, i] = int(findings[i])
                cycle_mask[li, i] = True
                phase_ids[li, i] = _quantize_phase(i, n, self.n_phase_bins)

            pred_iou[li] = float(rec['step2_pred_iou'])
            location_mask[li] = True
            location_strs.append(rec['_location'])

        return {
            'audios':           audios,                 # [L, T]
            'cycle_starts_sec': cycle_starts,           # [L, N]
            'cycle_ends_sec':   cycle_ends,
            'cycle_findings':   cycle_findings,
            'cycle_mask':       cycle_mask,
            'phase_ids':        phase_ids,
            'pred_iou':         pred_iou,               # [L]
            'location_mask':    location_mask,          # [L] True = valid
            'n_locations':      int(location_mask.sum().item()),
            'diagnosis':        torch.tensor(p['diagnosis'], dtype=torch.long),
            'quality':          torch.tensor(p['quality'], dtype=torch.long),
            'patient_id':       int(p['patient_id']),
            'locations':        location_strs,
        }


def collate_patient(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Stack tensor fields with leading batch dim; lists for non-tensors."""
    out: Dict[str, Any] = {}
    for k in batch[0].keys():
        vals = [b[k] for b in batch]
        v0 = vals[0]
        if torch.is_tensor(v0):
            out[k] = torch.stack(vals)
        elif isinstance(v0, (int, float)) and not isinstance(v0, bool):
            out[k] = torch.tensor(vals)
        else:
            out[k] = vals
    return out


if __name__ == '__main__':
    """Smoke test."""
    ds = CirCorPatientDataset(split='train')
    print(f'Train patients: {len(ds)}')
    item = ds[0]
    print(f'First patient: id={item["patient_id"]}, locations={item["locations"]}')
    print(f'  audios shape:        {tuple(item["audios"].shape)}')
    print(f'  cycle_starts shape:  {tuple(item["cycle_starts_sec"].shape)}')
    print(f'  location_mask:       {item["location_mask"].tolist()}')
    print(f'  diagnosis:           {item["diagnosis"].item()}')

    from torch.utils.data import DataLoader
    dl = DataLoader(ds, batch_size=4, shuffle=False, num_workers=0, collate_fn=collate_patient)
    batch = next(iter(dl))
    print(f'\nBatch shapes:')
    for k, v in batch.items():
        if torch.is_tensor(v):
            print(f'  {k}: {tuple(v.shape)}  {v.dtype}')
