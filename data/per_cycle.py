"""Per-cycle ICBHI dataset for SAM-style training (Atakanisik et al. 2025).

Replicates the input distribution that the ICBHI-AST-SAM checkpoint was trained
on: each respiratory cycle is its own input clip, padded/truncated to a fixed
length. The model predicts the 4-class finding directly from the AST CLS
embedding, without any cycle aggregator.

This trades away our cycle-aware methodological contribution but gets us close
to the SAM paper's 0.68 ICBHI score. We use it as the "raw accuracy" track of
the paper; the recording-level + PRM pipeline remains the methodological
contribution track.
"""

from __future__ import annotations
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

import lightning as L


IGNORE_INDEX = -100
DEFAULT_CLIP_SEC = 8.0      # SAM/Patch-Mix/LungAdapter all use 5-8s; 8s is safer for AST


class PerCycleICBHIDataset(Dataset):
    """One item per RESPIRATORY CYCLE (not per recording).

    Each item:
        audio        : [target_sr * clip_sec] float32, the cycle audio
                       padded with zeros (right) or truncated to clip_sec.
        finding      : long scalar in {0, 1, 2, 3} = {normal, crackle, wheeze, both}
        recording_id : str
        cycle_idx    : int
        patient_id   : int
    """

    def __init__(
        self,
        dataset_name: str = 'icbhi',
        split: str = 'train',
        audio_cache_root: str = '/content/audio_cache',
        labels_jsonl: Optional[str] = None,
        clip_sec: float = DEFAULT_CLIP_SEC,
        target_sr: int = 16000,
        use_val_split: bool = False,
        val_frac: float = 0.20,
        val_seed: int = 42,
        cyclic_pad: bool = False,                # NEW: SAM-paper-style cyclic repeat instead of zero-pad
    ):
        super().__init__()
        if split not in ('train', 'val', 'test', 'all'):
            raise ValueError(f'split must be train|val|test|all, got {split!r}')

        self.audio_cache_dir = Path(audio_cache_root) / dataset_name
        if labels_jsonl is None:
            labels_jsonl = f'step_labels/{dataset_name}_labels.jsonl'
        self.labels_jsonl = Path(labels_jsonl)
        self.clip_sec = float(clip_sec)
        self.target_sr = int(target_sr)
        self.clip_samples = int(self.clip_sec * self.target_sr)
        self.cyclic_pad = bool(cyclic_pad)

        if not self.labels_jsonl.exists():
            raise FileNotFoundError(f'Labels JSONL not found: {self.labels_jsonl}')

        # Load labels and apply the same val-split logic CachedDataset uses
        from data.dataloaders import _patient_in_held_out_val
        rec_list: List[Dict[str, Any]] = []
        with open(self.labels_jsonl) as f:
            for line in f:
                rec = json.loads(line.strip())
                if use_val_split:
                    rec_split = rec.get('split')
                    if rec_split == 'train':
                        in_val = _patient_in_held_out_val(int(rec['patient_id']), val_frac, val_seed)
                        derived = 'val' if in_val else 'train'
                    else:
                        derived = rec_split
                else:
                    derived = rec.get('split')
                if split == 'all' or derived == split:
                    rec_list.append(rec)

        # Expand each record into cycle-level items
        self.items: List[Dict[str, Any]] = []
        skipped_no_audio = 0
        skipped_no_findings = 0
        for rec in rec_list:
            rid = rec['recording_id']
            audio_path = self.audio_cache_dir / f'{rid}.npy'
            if not audio_path.exists():
                skipped_no_audio += 1
                continue
            cycles = rec.get('gt_cycles', [])
            findings = rec.get('step3_findings', [])
            if len(cycles) != len(findings):
                skipped_no_findings += 1
                continue
            for i, ((start_sec, end_sec), finding) in enumerate(zip(cycles, findings)):
                if finding == IGNORE_INDEX or finding < 0:
                    continue
                self.items.append({
                    'audio_path':   str(audio_path),
                    'start_sec':    float(start_sec),
                    'end_sec':      float(end_sec),
                    'finding':      int(finding),
                    'recording_id': rid,
                    'cycle_idx':    i,
                    'patient_id':   int(rec['patient_id']),
                })
        if skipped_no_audio or skipped_no_findings:
            print(f'[PerCycleICBHIDataset/{split}] skipped {skipped_no_audio} (no audio), '
                  f'{skipped_no_findings} (cycles/findings length mismatch)')

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = self.items[idx]
        # Load full preprocessed audio (float16) and extract this cycle
        audio_full = np.load(item['audio_path']).astype(np.float32)
        start_sample = int(item['start_sec'] * self.target_sr)
        end_sample = int(item['end_sec'] * self.target_sr)
        end_sample = min(end_sample, len(audio_full))
        start_sample = max(0, min(start_sample, end_sample - 1))

        cycle_audio = audio_full[start_sample:end_sample]
        n = len(cycle_audio)
        if n == 0:
            cycle_audio = np.zeros(self.clip_samples, dtype=np.float32)
        elif n < self.clip_samples:
            if self.cyclic_pad:
                # Repeat the cycle audio to fill the clip (SAM paper recipe)
                n_repeats = self.clip_samples // n + 1
                cycle_audio = np.tile(cycle_audio, n_repeats)[:self.clip_samples]
            else:
                pad = np.zeros(self.clip_samples - n, dtype=np.float32)
                cycle_audio = np.concatenate([cycle_audio, pad])
        else:
            cycle_audio = cycle_audio[:self.clip_samples]

        return {
            'audio':        torch.from_numpy(cycle_audio),
            'finding':      torch.tensor(item['finding'], dtype=torch.long),
            'recording_id': item['recording_id'],
            'cycle_idx':    item['cycle_idx'],
            'patient_id':   item['patient_id'],
        }


def collate_per_cycle(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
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


class PerCycleDataModule(L.LightningDataModule):
    def __init__(
        self,
        dataset_name: str = 'icbhi',
        batch_size: int = 32,
        num_workers: int = 2,
        clip_sec: float = DEFAULT_CLIP_SEC,
        target_sr: int = 16000,
        use_val_split: bool = False,
        val_frac: float = 0.20,
        val_seed: int = 42,
        pin_memory: bool = True,
        oversample: bool = False,                  # class-balanced sampling
        cyclic_pad: bool = False,                  # SAM-paper-style cyclic repeat instead of zero-pad
    ):
        super().__init__()
        self.kwargs = dict(
            dataset_name=dataset_name,
            clip_sec=clip_sec,
            target_sr=target_sr,
            use_val_split=use_val_split,
            val_frac=val_frac,
            val_seed=val_seed,
            cyclic_pad=cyclic_pad,
        )
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.use_val_split = use_val_split
        self.oversample = bool(oversample)
        self.train_ds = self.val_ds = self.test_ds = None

    def setup(self, stage=None):
        if self.train_ds is None:
            self.train_ds = PerCycleICBHIDataset(split='train', **self.kwargs)
        if self.val_ds is None:
            self.val_ds = PerCycleICBHIDataset(
                split=('val' if self.use_val_split else 'test'), **self.kwargs,
            )
        if self.test_ds is None:
            self.test_ds = PerCycleICBHIDataset(split='test', **self.kwargs)

    def get_class_counts(self):
        """Per-class cycle counts in the train set (for LDAM)."""
        from collections import Counter
        c = Counter(item['finding'] for item in self.train_ds.items)
        n_classes = max(c.keys()) + 1 if c else 4
        return [c.get(i, 0) for i in range(n_classes)]

    def train_dataloader(self):
        if self.oversample:
            from collections import Counter
            from torch.utils.data import WeightedRandomSampler
            counts = Counter(item['finding'] for item in self.train_ds.items)
            # Per-item weight = 1 / count_of_its_class -> uniform sampling across classes
            weights = [1.0 / counts[item['finding']] for item in self.train_ds.items]
            sampler = WeightedRandomSampler(
                weights=weights,
                num_samples=len(self.train_ds),     # one epoch = same count, but sampled by weight
                replacement=True,
            )
            return DataLoader(
                self.train_ds, batch_size=self.batch_size, sampler=sampler,
                num_workers=self.num_workers, pin_memory=self.pin_memory,
                collate_fn=collate_per_cycle, persistent_workers=self.num_workers > 0,
            )
        return DataLoader(
            self.train_ds, batch_size=self.batch_size, shuffle=True,
            num_workers=self.num_workers, pin_memory=self.pin_memory,
            collate_fn=collate_per_cycle, persistent_workers=self.num_workers > 0,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_ds, batch_size=self.batch_size, shuffle=False,
            num_workers=self.num_workers, pin_memory=self.pin_memory,
            collate_fn=collate_per_cycle, persistent_workers=self.num_workers > 0,
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_ds, batch_size=self.batch_size, shuffle=False,
            num_workers=self.num_workers, pin_memory=self.pin_memory,
            collate_fn=collate_per_cycle, persistent_workers=self.num_workers > 0,
        )


if __name__ == '__main__':
    """Smoke test: verify dataset assembles and yields right shape."""
    from collections import Counter
    ds = PerCycleICBHIDataset(split='train')
    print(f'Train cycles: {len(ds)}')
    print(f'Class distribution: {Counter(item["finding"] for item in ds.items)}')
    item = ds[0]
    print(f'First item: rid={item["recording_id"]}  cycle_idx={item["cycle_idx"]}  '
          f'finding={item["finding"].item()}')
    print(f'  audio shape={tuple(item["audio"].shape)} dtype={item["audio"].dtype}')

    test_ds = PerCycleICBHIDataset(split='test')
    print(f'Test cycles: {len(test_ds)}')
