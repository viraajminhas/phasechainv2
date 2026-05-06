"""CirCor DigiScope (PhysioNet/CinC 2022) parser + PyTorch Dataset for PhaseVerify.

CirCor v1.0.3 (public training subset) ships:
  - 3163 .wav heart-sound recordings @ 4 kHz
  - 3163 matching .tsv segmentation files
        Format per row: <start_sec> <end_sec> <state_id>
        state_id legend: 0=unannotated, 1=S1, 2=systole, 3=S2, 4=diastole
  - training_data.csv : 942-row patient-level metadata + labels

Filename convention:
  <patient_id>_<location>[_<idx>].wav
  e.g.  13918_AV.wav,  13918_TV_1.wav   (locations: AV, PV, TV, MV, Phc)

Quirks vs ICBHI:
  - Labels live at the *patient* level (one Murmur + Outcome per patient), but
    each patient has multiple recordings (one per auscultation location).
  - We assign the patient's labels to each of their recordings.
  - PhysioNet 2022 only released the training subset; no canonical val/test
    split. We make a deterministic patient-level 80/20 split based on a hash
    of `patient_id`.
  - 'Murmur=Unknown' is a real class (model must predict it). For per-cycle
    finding, Unknown -> IGNORE_INDEX (we can't supervise per-cycle for those).
"""

from __future__ import annotations
import os
import hashlib
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from data.preprocess import preprocess_modality


# Canonical orderings, must match configs/heart.yaml
CIRCOR_DIAGNOSIS_CLASSES: List[str] = ['Absent', 'Present', 'Unknown']
CIRCOR_DIAGNOSIS_TO_ID = {c: i for i, c in enumerate(CIRCOR_DIAGNOSIS_CLASSES)}

CIRCOR_FINDING_CLASSES: List[str] = [
    'none',
    'early_systolic', 'mid_systolic', 'late_systolic', 'holosystolic',
    'early_diastolic', 'mid_diastolic', 'late_diastolic', 'holodiastolic',
]
CIRCOR_FINDING_TO_ID = {c: i for i, c in enumerate(CIRCOR_FINDING_CLASSES)}

# How PhysioNet 2022 spells timing values in the CSV
SYSTOLIC_TIMING_TO_FINDING = {
    'Early-systolic':  'early_systolic',
    'Mid-systolic':    'mid_systolic',
    'Late-systolic':   'late_systolic',
    'Holosystolic':    'holosystolic',
}
DIASTOLIC_TIMING_TO_FINDING = {
    'Early-diastolic': 'early_diastolic',
    'Mid-diastolic':   'mid_diastolic',
    'Late-diastolic':  'late_diastolic',
    'Holodiastolic':   'holodiastolic',
}

IGNORE_INDEX = -100


def _patient_split(patient_id: int, train_frac: float = 0.8, seed: int = 42) -> str:
    """Deterministic hash-based patient-level split into 'train' / 'test'."""
    h = int(hashlib.md5(f'{seed}_{patient_id}'.encode()).hexdigest(), 16)
    return 'train' if (h % 1000) / 1000.0 < train_frac else 'test'


def _parse_filename(fname: str) -> Tuple[int, str]:
    """Parse 'NNNNN_LOC[_idx].wav' -> (patient_id, location_string)."""
    base = fname.rsplit('.', 1)[0]
    parts = base.split('_')
    patient_id = int(parts[0])
    location = '_'.join(parts[1:]) if len(parts) > 1 else 'unknown'
    return patient_id, location


def _murmur_to_finding_id(murmur: str, sys_timing, dia_timing) -> int:
    """Patient-level murmur+timing -> per-cycle finding id (0..8 or IGNORE_INDEX).

    Returns IGNORE_INDEX when Murmur=Unknown so per-cycle loss skips these.
    For Murmur=Present without parseable timing, falls back to 'none'.
    """
    if murmur == 'Absent':
        return CIRCOR_FINDING_TO_ID['none']
    if murmur == 'Unknown':
        return IGNORE_INDEX
    # Murmur == 'Present'
    sys_str = str(sys_timing) if sys_timing is not None else 'nan'
    dia_str = str(dia_timing) if dia_timing is not None else 'nan'
    if sys_str in SYSTOLIC_TIMING_TO_FINDING:
        return CIRCOR_FINDING_TO_ID[SYSTOLIC_TIMING_TO_FINDING[sys_str]]
    if dia_str in DIASTOLIC_TIMING_TO_FINDING:
        return CIRCOR_FINDING_TO_ID[DIASTOLIC_TIMING_TO_FINDING[dia_str]]
    return CIRCOR_FINDING_TO_ID['none']  # Murmur present but timing unspecified


def _parse_tsv_to_cycles(tsv_path: str) -> List[Tuple[float, float]]:
    """Parse a CirCor segmentation .tsv -> list of (start_sec, end_sec) cardiac cycles.

    A cycle is defined as the interval between consecutive S1 onsets (state 1).
    Robust to leading/trailing unannotated regions.
    """
    s1_onsets: List[float] = []
    with open(tsv_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 3:
                continue
            try:
                start, _end, state = float(parts[0]), float(parts[1]), int(parts[2])
            except ValueError:
                continue
            if state == 1:
                s1_onsets.append(start)
    if len(s1_onsets) < 2:
        return []
    return [(s1_onsets[i], s1_onsets[i + 1]) for i in range(len(s1_onsets) - 1)]


@dataclass
class CirCorRecord:
    recording_id: str               # e.g. '13918_AV'
    patient_id: int
    location: str                   # 'AV', 'PV', 'TV', 'MV', 'Phc', possibly with _<idx>
    wav_path: str
    tsv_path: str
    murmur_str: str                 # 'Absent' | 'Present' | 'Unknown'
    diagnosis_id: int               # 0/1/2
    outcome_str: str                # 'Normal' | 'Abnormal'
    finding_id: int                 # 0..8 or IGNORE_INDEX (per-cycle label)
    split: str                      # 'train' | 'test'
    cycles: List[Tuple[float, float]] = field(default_factory=list)


def build_circor_records(
    raw_dir: str,
    csv_path: str,
    train_frac: float = 0.8,
    split_seed: int = 42,
) -> List[CirCorRecord]:
    """Scan CirCor data_raw, join filenames against training_data.csv, return one record per .wav."""
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f'training_data.csv not found at {csv_path}')

    df = pd.read_csv(csv_path)
    df = df.set_index('Patient ID')

    # Walk CirCor dir for .wav/.tsv pairs
    wav_files: List[str] = []
    for root, _, files in os.walk(raw_dir):
        for fname in files:
            if fname.endswith('.wav'):
                wav_files.append(os.path.join(root, fname))
    wav_files.sort()

    records: List[CirCorRecord] = []
    skipped = []
    for wav_path in wav_files:
        fname = os.path.basename(wav_path)
        try:
            patient_id, location = _parse_filename(fname)
        except (ValueError, IndexError):
            skipped.append((fname, 'bad filename'))
            continue

        if patient_id not in df.index:
            skipped.append((fname, f'patient {patient_id} not in CSV'))
            continue
        row = df.loc[patient_id]

        tsv_path = wav_path[:-4] + '.tsv'
        if not os.path.isfile(tsv_path):
            skipped.append((fname, 'missing .tsv'))
            continue

        murmur = str(row['Murmur'])
        if murmur not in CIRCOR_DIAGNOSIS_TO_ID:
            skipped.append((fname, f'unknown Murmur value {murmur!r}'))
            continue
        diagnosis_id = CIRCOR_DIAGNOSIS_TO_ID[murmur]

        outcome = str(row.get('Outcome', 'Normal'))
        sys_t = row.get('Systolic murmur timing')
        dia_t = row.get('Diastolic murmur timing')
        finding_id = _murmur_to_finding_id(murmur, sys_t, dia_t)

        cycles = _parse_tsv_to_cycles(tsv_path)
        if not cycles:
            skipped.append((fname, 'no S1-derived cycles parsed'))
            continue

        records.append(CirCorRecord(
            recording_id=fname[:-4],
            patient_id=patient_id,
            location=location,
            wav_path=wav_path,
            tsv_path=tsv_path,
            murmur_str=murmur,
            diagnosis_id=diagnosis_id,
            outcome_str=outcome,
            finding_id=finding_id,
            split=_patient_split(patient_id, train_frac=train_frac, seed=split_seed),
            cycles=cycles,
        ))

    if skipped:
        print(f'[CirCor] skipped {len(skipped)} recordings; first 5: {skipped[:5]}')
    return records


def _quantize_phase(cycle_idx: int, n_cycles: int, n_bins: int) -> int:
    if n_cycles <= 1:
        return 0
    return min(int(cycle_idx * n_bins / n_cycles), n_bins - 1)


class CirCorDataset(Dataset):
    """PhaseVerify-ready CirCor Dataset.

    Each item is a dict with the same shape as ICBHIDataset items so the same
    training pipeline works for both:
        audio              : float32 tensor [target_sr * target_length_sec]
        cycle_starts_sec   : float32 tensor [max_cycles] (-1.0 padding)
        cycle_ends_sec     : float32 tensor [max_cycles] (-1.0 padding)
        cycle_findings     : long tensor   [max_cycles] (IGNORE_INDEX padding)
        cycle_mask         : bool tensor   [max_cycles] (True where valid)
        phase_ids          : long tensor   [max_cycles]
        n_cycles           : int
        diagnosis          : long scalar (0..2: Absent/Present/Unknown)
        quality            : long scalar (0/1, coarse)
        snr_db             : float scalar
        recording_id       : str (e.g. '13918_AV')
        patient_id         : int
        location           : str
    """

    DIAGNOSIS_CLASSES = CIRCOR_DIAGNOSIS_CLASSES
    FINDING_CLASSES = CIRCOR_FINDING_CLASSES

    def __init__(
        self,
        raw_dir: str,
        csv_path: str,
        split: str = 'train',
        target_sr: int = 16000,
        target_length_sec: float = 30.0,
        max_cycles: int = 60,
        n_phase_bins: int = 4,
        min_snr_db: float = 5.0,
        min_cycles_for_quality: int = 5,
        train_frac: float = 0.8,
        split_seed: int = 42,
        records: Optional[List[CirCorRecord]] = None,
    ):
        super().__init__()
        if records is None:
            records = build_circor_records(raw_dir, csv_path, train_frac=train_frac, split_seed=split_seed)
        if split not in ('train', 'test', 'all'):
            raise ValueError(f'split must be train|test|all, got {split!r}')
        if split == 'all':
            self.records = records
        else:
            self.records = [r for r in records if r.split == split]

        self.target_sr = int(target_sr)
        self.target_length_sec = float(target_length_sec)
        self.max_cycles = int(max_cycles)
        self.n_phase_bins = int(n_phase_bins)
        self.min_snr_db = float(min_snr_db)
        self.min_cycles_for_quality = int(min_cycles_for_quality)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        rec = self.records[idx]

        prep = preprocess_modality(
            rec.wav_path,
            modality='heart',
            target_sr=self.target_sr,
            target_length_sec=self.target_length_sec,
        )

        n = len(rec.cycles)
        n_keep = min(n, self.max_cycles)

        cycle_starts = torch.full((self.max_cycles,), -1.0, dtype=torch.float32)
        cycle_ends = torch.full((self.max_cycles,), -1.0, dtype=torch.float32)
        cycle_findings = torch.full((self.max_cycles,), IGNORE_INDEX, dtype=torch.long)
        cycle_mask = torch.zeros(self.max_cycles, dtype=torch.bool)
        phase_ids = torch.zeros(self.max_cycles, dtype=torch.long)

        for i in range(n_keep):
            s, e = rec.cycles[i]
            cycle_starts[i] = float(s)
            cycle_ends[i] = float(e)
            cycle_findings[i] = int(rec.finding_id)  # patient-level label, repeated per cycle
            cycle_mask[i] = True
            phase_ids[i] = _quantize_phase(i, n, self.n_phase_bins)

        quality = int(prep.snr_db > self.min_snr_db and n >= self.min_cycles_for_quality)

        return {
            'audio':            torch.from_numpy(prep.audio),
            'sr':               int(prep.sr),
            'snr_db':           float(prep.snr_db),
            'cycle_starts_sec': cycle_starts,
            'cycle_ends_sec':   cycle_ends,
            'cycle_findings':   cycle_findings,
            'cycle_mask':       cycle_mask,
            'phase_ids':        phase_ids,
            'n_cycles':         int(n),
            'diagnosis':        torch.tensor(rec.diagnosis_id, dtype=torch.long),
            'quality':          torch.tensor(quality, dtype=torch.long),
            'recording_id':     rec.recording_id,
            'patient_id':       int(rec.patient_id),
            'location':         rec.location,
        }


if __name__ == '__main__':
    """Smoke test: build records, print summary, load one item."""
    import sys
    if len(sys.argv) < 3:
        print('Usage: python -m data.circor <raw_dir> <csv_path>')
        sys.exit(1)
    raw_dir = sys.argv[1]
    csv_path = sys.argv[2]

    records = build_circor_records(raw_dir, csv_path)
    print(f'Total records:  {len(records)}')

    from collections import Counter
    diag_counts = Counter(r.murmur_str for r in records)
    print(f'\nDiagnosis (Murmur) distribution:')
    for k, v in sorted(diag_counts.items(), key=lambda x: -x[1]):
        print(f'  {k:18s} {v}')

    out_counts = Counter(r.outcome_str for r in records)
    print(f'\nOutcome distribution: {dict(out_counts)}')

    split_counts = Counter(r.split for r in records)
    print(f'Split distribution: {dict(split_counts)}')

    loc_counts = Counter(r.location for r in records)
    print(f'Location distribution: {dict(loc_counts.most_common())}')

    cycle_counts = [len(r.cycles) for r in records]
    print(f'\nCycles per recording: min={min(cycle_counts)} max={max(cycle_counts)} mean={np.mean(cycle_counts):.1f}')

    finding_counts = Counter()
    for r in records:
        if r.finding_id == IGNORE_INDEX:
            finding_counts['IGNORE'] += 1
        else:
            finding_counts[CIRCOR_FINDING_CLASSES[r.finding_id]] += 1
    print(f'\nPer-recording finding labels:')
    for k, v in sorted(finding_counts.items(), key=lambda x: -x[1]):
        print(f'  {k:18s} {v}')

    print('\n--- Loading one item end-to-end ---')
    ds = CirCorDataset(raw_dir, csv_path, split='train', records=records)
    print(f'len(train): {len(ds)}')
    item = ds[0]
    print(f'Recording: {item["recording_id"]}  patient={item["patient_id"]}  loc={item["location"]}')
    print(f'  audio shape:  {tuple(item["audio"].shape)}, dtype={item["audio"].dtype}')
    print(f'  SNR:          {item["snr_db"]:.1f} dB')
    print(f'  n_cycles:     {item["n_cycles"]}')
    print(f'  diagnosis:    {item["diagnosis"].item()} ({CIRCOR_DIAGNOSIS_CLASSES[item["diagnosis"].item()]})')
    print(f'  quality:      {item["quality"].item()}')
    print(f'  findings[:8]: {item["cycle_findings"][:8].tolist()}')
    print(f'  phase ids[:8]: {item["phase_ids"][:8].tolist()}')
