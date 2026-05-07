"""DataLoaders + Lightning DataModule for PhaseVerify.

Reads from the cache built by data/build_step_labels.py:
    /content/audio_cache/{dataset}/{rid}.npy  : preprocessed audio (float16)
    step_labels/{dataset}_labels.jsonl        : pre-computed step labels

Each batch is a dict with the same keys an ICBHIDataset/CirCorDataset item has,
so the model code is agnostic to where the data came from. The advantage of
this Cached path is that no preprocessing happens inside __getitem__ -- it's
just a single np.load + tensor conversion (~5 ms per item from /content/).

If the audio cache is missing, we raise a clear error pointing at the rehydrate
helper rather than silently falling back to slow on-the-fly preprocessing.

Split protocol (use_val_split=True, BIBM-rigorous mode):
    train     = official train, MINUS held-out val patients (~80% of train)
    val       = held-out val patients carved from train (~20% of train)
    test      = official test split (UNSEEN during training/selection)
The held-out val patients are chosen deterministically by hash(patient_id, seed).

Legacy mode (use_val_split=False, default for backwards compat with v1-v5):
    train     = full official train set
    val       = full official test set (used for checkpoint selection too -- noisy)
    test      = full official test set
"""

from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

import lightning as L


IGNORE_INDEX = -100


def _quantize_phase(cycle_idx: int, n_cycles: int, n_bins: int) -> int:
    if n_cycles <= 1:
        return 0
    return min(int(cycle_idx * n_bins / n_cycles), n_bins - 1)


def _patient_in_held_out_val(patient_id: int, val_frac: float, seed: int) -> bool:
    """Deterministic per-patient hash to assign train patients to a held-out val."""
    h = int(hashlib.md5(f'val_split_{seed}_{patient_id}'.encode()).hexdigest(), 16)
    return (h % 1000) / 1000.0 < val_frac


class CachedDataset(Dataset):
    """Reads pre-cached audio + step labels from the JSONL written by build_step_labels.

    Args
    ----
    dataset_name      : 'icbhi' | 'circor'
    split             : 'train' | 'test' | 'all'
    audio_cache_root  : where /{dataset_name}/{rid}.npy lives (default /content/audio_cache)
    labels_jsonl      : path to step labels file
    max_cycles        : pad/truncate to this many cycles
    n_phase_bins      : phase quantization for CycleAggregator
    """

    def __init__(
        self,
        dataset_name: str,
        split: str = 'train',
        audio_cache_root: str = '/content/audio_cache',
        labels_jsonl: Optional[str] = None,
        max_cycles: int = 24,
        n_phase_bins: int = 8,
        use_val_split: bool = False,
        val_frac: float = 0.20,
        val_seed: int = 42,
    ):
        super().__init__()
        if split not in ('train', 'val', 'test', 'all'):
            raise ValueError(f'split must be train|val|test|all, got {split!r}')
        self.dataset_name = dataset_name
        self.split = split
        self.audio_cache_dir = Path(audio_cache_root) / dataset_name
        if labels_jsonl is None:
            labels_jsonl = f'step_labels/{dataset_name}_labels.jsonl'
        self.labels_jsonl = Path(labels_jsonl)
        self.max_cycles = max_cycles
        self.n_phase_bins = n_phase_bins
        self.use_val_split = bool(use_val_split)
        self.val_frac = float(val_frac)
        self.val_seed = int(val_seed)

        if not self.labels_jsonl.exists():
            raise FileNotFoundError(
                f'Labels JSONL not found: {self.labels_jsonl}\n'
                f'Run: python -m data.build_step_labels {"lung" if dataset_name == "icbhi" else "heart"}'
            )

        # Load and filter labels
        all_labels: List[Dict[str, Any]] = []
        with open(self.labels_jsonl) as f:
            for line in f:
                rec = json.loads(line.strip())
                # If use_val_split, derive train/val from the official 'train' label
                if self.use_val_split:
                    rec_split = rec.get('split')
                    if rec_split == 'train':
                        # Reassign to train_real or val based on patient hash
                        in_val = _patient_in_held_out_val(
                            int(rec['patient_id']), self.val_frac, self.val_seed,
                        )
                        derived_split = 'val' if in_val else 'train'
                    else:
                        derived_split = rec_split    # 'test' stays 'test'
                else:
                    derived_split = rec.get('split')
                # Filter
                if split == 'all':
                    all_labels.append(rec)
                elif derived_split == split:
                    all_labels.append(rec)

        # Skip records whose audio cache is missing (clearer error than np.load failing)
        labels = []
        missing = []
        for rec in all_labels:
            p = self.audio_cache_dir / f'{rec["recording_id"]}.npy'
            if p.exists():
                labels.append(rec)
            else:
                missing.append(rec['recording_id'])

        if missing:
            print(f'[{dataset_name}/{split}] missing audio cache for {len(missing)} '
                  f'records; first 3: {missing[:3]}')
            if not labels:
                raise RuntimeError(
                    f'No cached audio found at {self.audio_cache_dir}/. Rehydrate with:\n'
                    f"  import data.build_step_labels as bsl\n"
                    f"  bsl.rehydrate_audio_cache('{dataset_name}')"
                )

        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.labels[idx]
        rid = rec['recording_id']

        # Fast: load .npy from /content/ (~5 ms)
        audio_f16 = np.load(self.audio_cache_dir / f'{rid}.npy')
        audio = torch.from_numpy(audio_f16.astype(np.float32))

        # Pad cycles
        gt_cycles = rec['gt_cycles']
        findings = rec['step3_findings']
        n = len(gt_cycles)
        n_keep = min(n, self.max_cycles)

        cycle_starts = torch.full((self.max_cycles,), -1.0, dtype=torch.float32)
        cycle_ends = torch.full((self.max_cycles,), -1.0, dtype=torch.float32)
        cycle_findings = torch.full((self.max_cycles,), IGNORE_INDEX, dtype=torch.long)
        cycle_mask = torch.zeros(self.max_cycles, dtype=torch.bool)
        phase_ids = torch.zeros(self.max_cycles, dtype=torch.long)

        for i in range(n_keep):
            s, e = gt_cycles[i]
            cycle_starts[i] = float(s)
            cycle_ends[i] = float(e)
            cycle_findings[i] = int(findings[i])
            cycle_mask[i] = True
            phase_ids[i] = _quantize_phase(i, n, self.n_phase_bins)

        return {
            'audio':            audio,
            'cycle_starts_sec': cycle_starts,
            'cycle_ends_sec':   cycle_ends,
            'cycle_findings':   cycle_findings,
            'cycle_mask':       cycle_mask,
            'phase_ids':        phase_ids,
            'n_cycles':         int(n),
            'diagnosis':        torch.tensor(int(rec['step4_diagnosis']), dtype=torch.long),
            'quality':          torch.tensor(int(rec['step1_quality']), dtype=torch.long),
            'pred_iou':         torch.tensor(float(rec['step2_pred_iou']), dtype=torch.float32),
            'snr_db':           float(rec['snr_db']),
            'recording_id':     rid,
            'patient_id':       int(rec['patient_id']),
        }


def collate_phaseverify(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Stack tensor fields, lists for strings, tensors for scalars."""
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


class PhaseVerifyDataModule(L.LightningDataModule):
    """Lightning DataModule wrapping CachedDataset for ICBHI or CirCor.

    Uses the official train/test split for both training and validation/test.
    (No separate val split -- we report metrics on the official test set
    matching what published baselines report.)
    """

    def __init__(
        self,
        dataset_name: str,
        batch_size: int = 16,
        num_workers: int = 2,
        max_cycles: int = 24,
        n_phase_bins: int = 8,
        audio_cache_root: str = '/content/audio_cache',
        labels_jsonl: Optional[str] = None,
        pin_memory: bool = True,
        use_val_split: bool = False,
        val_frac: float = 0.20,
        val_seed: int = 42,
    ):
        super().__init__()
        self.dataset_name = dataset_name
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.max_cycles = max_cycles
        self.n_phase_bins = n_phase_bins
        self.audio_cache_root = audio_cache_root
        self.labels_jsonl = labels_jsonl
        self.pin_memory = pin_memory
        self.use_val_split = bool(use_val_split)
        self.val_frac = float(val_frac)
        self.val_seed = int(val_seed)

        self.train_ds: Optional[CachedDataset] = None
        self.val_ds: Optional[CachedDataset] = None
        self.test_ds: Optional[CachedDataset] = None

    def setup(self, stage: Optional[str] = None):
        common = dict(
            dataset_name=self.dataset_name,
            audio_cache_root=self.audio_cache_root,
            labels_jsonl=self.labels_jsonl,
            max_cycles=self.max_cycles,
            n_phase_bins=self.n_phase_bins,
            use_val_split=self.use_val_split,
            val_frac=self.val_frac,
            val_seed=self.val_seed,
        )
        if self.train_ds is None:
            self.train_ds = CachedDataset(split='train', **common)
        if self.val_ds is None:
            # When use_val_split=False, val_ds == test_ds (legacy behavior)
            val_split_name = 'val' if self.use_val_split else 'test'
            self.val_ds = CachedDataset(split=val_split_name, **common)
        if self.test_ds is None:
            self.test_ds = CachedDataset(split='test', **common)

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_ds, batch_size=self.batch_size, shuffle=True,
            num_workers=self.num_workers, pin_memory=self.pin_memory,
            collate_fn=collate_phaseverify, persistent_workers=self.num_workers > 0,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_ds, batch_size=self.batch_size, shuffle=False,
            num_workers=self.num_workers, pin_memory=self.pin_memory,
            collate_fn=collate_phaseverify, persistent_workers=self.num_workers > 0,
        )

    def test_dataloader(self) -> DataLoader:
        return DataLoader(
            self.test_ds, batch_size=self.batch_size, shuffle=False,
            num_workers=self.num_workers, pin_memory=self.pin_memory,
            collate_fn=collate_phaseverify, persistent_workers=self.num_workers > 0,
        )


if __name__ == '__main__':
    """Smoke test: build a CachedDataset, fetch one item, run a small DataLoader."""
    import sys
    if len(sys.argv) < 2 or sys.argv[1] not in ('icbhi', 'circor'):
        print('Usage: python -m data.dataloaders {icbhi|circor}')
        sys.exit(1)
    name = sys.argv[1]

    ds = CachedDataset(name, split='train')
    print(f'{name}/train: {len(ds)} records')
    item = ds[0]
    print(f'First item: {item["recording_id"]}  patient={item["patient_id"]}')
    print(f'  audio: {tuple(item["audio"].shape)} dtype={item["audio"].dtype}')
    print(f'  diagnosis={item["diagnosis"].item()}  quality={item["quality"].item()}')
    print(f'  n_cycles={item["n_cycles"]}  pred_iou={item["pred_iou"].item():.3f}')

    import time
    dl = DataLoader(ds, batch_size=8, shuffle=False, num_workers=0,
                    collate_fn=collate_phaseverify)
    t0 = time.time()
    batch = next(iter(dl))
    print(f'\nBatch (1 batch of 8) loaded in {time.time()-t0:.2f}s')
    for k, v in batch.items():
        if torch.is_tensor(v):
            print(f'  {k:18s} {tuple(v.shape)} {v.dtype}')
        else:
            print(f'  {k:18s} (list) len={len(v)}')
