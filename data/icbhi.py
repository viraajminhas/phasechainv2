"""ICBHI 2017 dataset parser + PyTorch Dataset for PhaseVerify.

ICBHI ships:
  - 920 .wav recordings (variable native sample rate, 4-44 kHz)
  - 920 matching .txt cycle-annotation files
      Format per line: <start_sec> <end_sec> <crackle:0|1> <wheeze:0|1>
  - ICBHI_Challenge_diagnosis.txt           : patient_id <tab> diagnosis_str
  - ICBHI_challenge_train_test.txt          : recording_id <tab> {train|test}
  - filename_format.txt, etc.

Filename convention:
  <patient_id>_<recording_idx>_<chest_location>_<acquisition_mode>_<equipment>.wav
  e.g., 101_1b1_Al_sc_Meditron.wav

We expose an ICBHIDataset returning per-recording dicts ready for the
PhaseChain pipeline (audio, cycle boundaries, per-cycle findings, diagnosis,
quality label, phase positional ids, cycle mask).
"""

from __future__ import annotations
import os
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from data.preprocess import preprocess_modality


# Canonical ordering must match configs/lung.yaml `diagnosis_classes`
ICBHI_DIAGNOSIS_CLASSES: List[str] = [
    'Healthy', 'URTI', 'COPD', 'Bronchiectasis',
    'Bronchiolitis', 'Pneumonia', 'LRTI', 'Asthma',
]
ICBHI_DIAGNOSIS_TO_ID = {c: i for i, c in enumerate(ICBHI_DIAGNOSIS_CLASSES)}

# Cycle-level 4-class finding (official ICBHI cycle task)
ICBHI_FINDING_CLASSES: List[str] = ['normal', 'crackle', 'wheeze', 'both']

IGNORE_INDEX = -100  # standard PyTorch ignore_index for cross_entropy


def _crackle_wheeze_to_finding(crackle: int, wheeze: int) -> int:
    """(c, w) -> 0=normal, 1=crackle, 2=wheeze, 3=both."""
    if crackle == 0 and wheeze == 0:
        return 0
    if crackle == 1 and wheeze == 0:
        return 1
    if crackle == 0 and wheeze == 1:
        return 2
    return 3


@dataclass
class ICBHIRecord:
    recording_id: str               # e.g. '101_1b1_Al_sc_Meditron'
    patient_id: int                 # e.g. 101
    wav_path: str
    txt_path: str
    diagnosis_str: str
    diagnosis_id: int
    split: str                      # 'train' or 'test'
    cycles: List[Tuple[float, float, int, int]] = field(default_factory=list)
    cycle_findings: List[int] = field(default_factory=list)


def _parse_cycle_file(txt_path: str) -> List[Tuple[float, float, int, int]]:
    """Parse one cycle .txt -> list of (start_sec, end_sec, crackle, wheeze)."""
    cycles = []
    with open(txt_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 4:
                continue
            try:
                s, e = float(parts[0]), float(parts[1])
                c, w = int(parts[2]), int(parts[3])
            except ValueError:
                continue
            if e <= s:
                continue
            cycles.append((s, e, c, w))
    return cycles


def _parse_diagnosis_file(path: str) -> dict:
    """Patient-id -> diagnosis string (matching ICBHI_DIAGNOSIS_CLASSES capitalization)."""
    out = {}
    with open(path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 2:
                continue
            try:
                pid = int(parts[0])
            except ValueError:
                continue
            out[pid] = parts[1]
    return out


def _parse_split_file(path: str) -> dict:
    """Recording-id -> 'train' | 'test'."""
    out = {}
    with open(path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 2:
                continue
            out[parts[0]] = parts[1].lower()
    return out


def build_icbhi_records(raw_dir: str, splits_file: str) -> List[ICBHIRecord]:
    """Scan the ICBHI directory and assemble one ICBHIRecord per .wav file."""
    diag_path = os.path.join(raw_dir, 'ICBHI_Challenge_diagnosis.txt')
    if not os.path.isfile(diag_path):
        raise FileNotFoundError(f'ICBHI_Challenge_diagnosis.txt not found at {diag_path}')

    pid_to_diag = _parse_diagnosis_file(diag_path)
    rec_to_split = _parse_split_file(splits_file)

    records: List[ICBHIRecord] = []
    skipped = []
    for fname in sorted(os.listdir(raw_dir)):
        if not fname.endswith('.wav'):
            continue
        rec_id = fname[:-4]
        wav_path = os.path.join(raw_dir, fname)
        txt_path = os.path.join(raw_dir, rec_id + '.txt')
        if not os.path.isfile(txt_path):
            skipped.append((rec_id, 'missing .txt'))
            continue

        try:
            patient_id = int(rec_id.split('_')[0])
        except ValueError:
            skipped.append((rec_id, 'bad patient id'))
            continue

        diag_str = pid_to_diag.get(patient_id)
        if diag_str is None or diag_str not in ICBHI_DIAGNOSIS_TO_ID:
            skipped.append((rec_id, f'unknown diagnosis {diag_str!r}'))
            continue
        diag_id = ICBHI_DIAGNOSIS_TO_ID[diag_str]

        split = rec_to_split.get(rec_id, 'train')   # default to train if not in split file

        cycles = _parse_cycle_file(txt_path)
        if not cycles:
            skipped.append((rec_id, 'no cycles parsed'))
            continue
        cycle_findings = [_crackle_wheeze_to_finding(c, w) for _, _, c, w in cycles]

        records.append(ICBHIRecord(
            recording_id=rec_id,
            patient_id=patient_id,
            wav_path=wav_path,
            txt_path=txt_path,
            diagnosis_str=diag_str,
            diagnosis_id=diag_id,
            split=split,
            cycles=cycles,
            cycle_findings=cycle_findings,
        ))

    if skipped:
        print(f'[ICBHI] skipped {len(skipped)} recordings; first 5: {skipped[:5]}')
    return records


def _quantize_phase(cycle_idx: int, n_cycles: int, n_bins: int) -> int:
    """Quantize cycle position-in-recording to [0, n_bins-1]."""
    if n_cycles <= 1:
        return 0
    return min(int(cycle_idx * n_bins / n_cycles), n_bins - 1)


class ICBHIDataset(Dataset):
    """PhaseVerify-ready ICBHI Dataset.

    Each item is a dict with:
      audio              : float32 tensor [target_sr * target_length_sec]
      cycle_starts_sec   : float32 tensor [max_cycles] (-1.0 padding)
      cycle_ends_sec     : float32 tensor [max_cycles] (-1.0 padding)
      cycle_findings     : long  tensor [max_cycles] (IGNORE_INDEX padding)
      cycle_mask         : bool  tensor [max_cycles] (True where valid)
      phase_ids          : long  tensor [max_cycles] (cycle position quantized)
      n_cycles           : int   (actual number of cycles, before truncation)
      diagnosis          : long  scalar (0..7)
      quality            : long  scalar (0=poor, 1=good)  -- coarse, refined in step 12
      snr_db             : float scalar
      recording_id       : str
      patient_id         : int
    """

    DIAGNOSIS_CLASSES = ICBHI_DIAGNOSIS_CLASSES
    FINDING_CLASSES = ICBHI_FINDING_CLASSES

    def __init__(
        self,
        raw_dir: str,
        splits_file: str,
        split: str = 'train',
        target_sr: int = 16000,
        target_length_sec: float = 20.0,
        max_cycles: int = 24,
        n_phase_bins: int = 8,
        min_snr_db: float = 6.0,
        min_cycles_for_quality: int = 3,
        records: Optional[List[ICBHIRecord]] = None,
    ):
        super().__init__()
        if records is None:
            records = build_icbhi_records(raw_dir, splits_file)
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
            modality='lung',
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
            s, e, _, _ = rec.cycles[i]
            cycle_starts[i] = float(s)
            cycle_ends[i] = float(e)
            cycle_findings[i] = int(rec.cycle_findings[i])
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
        }


if __name__ == '__main__':
    """Smoke test: build records, print summary, load one item end-to-end."""
    import sys
    if len(sys.argv) < 3:
        print('Usage: python -m data.icbhi <raw_dir> <splits_file>')
        sys.exit(1)
    raw_dir = sys.argv[1]
    splits_file = sys.argv[2]

    records = build_icbhi_records(raw_dir, splits_file)
    print(f'Total records:  {len(records)}')

    from collections import Counter
    diag_counts = Counter(r.diagnosis_str for r in records)
    print(f'\nDiagnosis distribution:')
    for k, v in sorted(diag_counts.items(), key=lambda x: -x[1]):
        print(f'  {k:18s} {v}')

    split_counts = Counter(r.split for r in records)
    print(f'\nSplit distribution: {dict(split_counts)}')

    cycle_counts = [len(r.cycles) for r in records]
    print(f'\nCycles per recording: min={min(cycle_counts)} max={max(cycle_counts)} mean={np.mean(cycle_counts):.1f}')

    finding_counts = Counter()
    for r in records:
        for f in r.cycle_findings:
            finding_counts[ICBHI_FINDING_CLASSES[f]] += 1
    print(f'\nCycle-level findings:')
    for k, v in sorted(finding_counts.items(), key=lambda x: -x[1]):
        print(f'  {k:10s} {v}')

    print('\n--- Loading one item end-to-end ---')
    ds = ICBHIDataset(raw_dir, splits_file, split='train', records=records)
    print(f'len(train): {len(ds)}')
    item = ds[0]
    print(f'Recording: {item["recording_id"]}  patient={item["patient_id"]}')
    print(f'  audio shape:        {tuple(item["audio"].shape)}, dtype={item["audio"].dtype}')
    print(f'  SNR:                {item["snr_db"]:.1f} dB')
    print(f'  n_cycles:           {item["n_cycles"]}')
    print(f'  cycle_findings[:8]: {item["cycle_findings"][:8].tolist()}')
    print(f'  cycle_mask[:8]:     {item["cycle_mask"][:8].tolist()}')
    print(f'  phase_ids[:8]:      {item["phase_ids"][:8].tolist()}')
    print(f'  diagnosis:          {item["diagnosis"].item()} ({ICBHI_DIAGNOSIS_CLASSES[item["diagnosis"].item()]})')
    print(f'  quality:            {item["quality"].item()}')
