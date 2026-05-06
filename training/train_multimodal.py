"""Train CirCor 4-location multimodal fusion (Step 31).

Loads a per-recording CirCor pipeline (from step 22), wraps it with
MultimodalPhaseVerify, and trains only the new fusion module + patient
diagnosis head against patient-level CirCor murmur labels.

Default freezes the base pipeline (we already trained it). Optionally
unfreeze for joint fine-tuning.

Usage:
    python -m training.train_multimodal --pipeline-ckpt checkpoints/circor_baseline_v1/last.ckpt
"""

from __future__ import annotations
import argparse
import os
import sys
from typing import Any, Dict

import torch
import torch.nn.functional as F
import lightning as L
from torch.utils.data import DataLoader
from omegaconf import OmegaConf, DictConfig

from data.circor_patient import CirCorPatientDataset, collate_patient
from models.multimodal_fusion import MultimodalPhaseVerify
from training.train_classifier import PhaseVerifyPipeline, build_cfg
from training.train_prm import load_pipeline as load_pipeline_state


class MultimodalTrainerModule(L.LightningModule):
    def __init__(self, cfg: DictConfig, base_pipeline: PhaseVerifyPipeline, freeze_base: bool = True):
        super().__init__()
        self.save_hyperparameters(OmegaConf.to_container(cfg, resolve=True))
        self.cfg = cfg
        self.model = MultimodalPhaseVerify(
            base_pipeline=base_pipeline,
            d_model=int(cfg.aggregator.d_model),
            n_diagnoses=int(cfg.labels.n_diagnoses),
            max_locations=int(cfg.multimodal.get('max_locations', 4)) if 'multimodal' in cfg else 4,
            freeze_base=freeze_base,
            n_heads=int(cfg.aggregator.n_heads),
            dropout=float(cfg.aggregator.dropout),
        )

    def training_step(self, batch, batch_idx):
        out = self.model(batch)
        loss = F.cross_entropy(out['patient_diagnosis'], batch['diagnosis'])
        bsz = batch['audios'].shape[0]
        self.log('train/mm_loss', loss, on_step=True, on_epoch=True, prog_bar=True, batch_size=bsz)
        acc = (out['patient_diagnosis'].argmax(dim=-1) == batch['diagnosis']).float().mean()
        self.log('train/mm_acc', acc, on_epoch=True, batch_size=bsz)
        return loss

    def validation_step(self, batch, batch_idx):
        out = self.model(batch)
        loss = F.cross_entropy(out['patient_diagnosis'], batch['diagnosis'])
        acc = (out['patient_diagnosis'].argmax(dim=-1) == batch['diagnosis']).float().mean()
        bsz = batch['audios'].shape[0]
        self.log('val/mm_loss', loss, on_epoch=True, prog_bar=True, batch_size=bsz)
        self.log('val/mm_acc', acc, on_epoch=True, prog_bar=True, batch_size=bsz)

    def configure_optimizers(self):
        params = [p for p in self.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            params,
            lr=float(self.cfg.training.lr),
            weight_decay=float(self.cfg.training.weight_decay),
        )
        total_steps = max(int(self.trainer.estimated_stepping_batches), 1)
        warmup_steps = max(int(0.05 * total_steps), 1)
        warmup = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.01, end_factor=1.0, total_iters=warmup_steps,
        )
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(total_steps - warmup_steps, 1),
        )
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=[warmup, cosine], milestones=[warmup_steps],
        )
        return {
            'optimizer': optimizer,
            'lr_scheduler': {'scheduler': scheduler, 'interval': 'step'},
        }


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--pipeline-ckpt', required=True, help='CirCor per-recording checkpoint from step 22')
    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--num-workers', type=int, default=2)
    p.add_argument('--unfreeze-base', action='store_true', help='Joint fine-tune base + fusion')
    args = p.parse_args()

    cfg = build_cfg('heart')
    L.seed_everything(int(cfg.seed), workers=True)
    torch.set_float32_matmul_precision('high')

    print(f'Loading per-recording pipeline: {args.pipeline_ckpt}')
    base_pipeline = load_pipeline_state(cfg, args.pipeline_ckpt)

    # Override training overrides with CLI flags where provided
    cfg.training.epochs = args.epochs
    cfg.training.batch_size = args.batch_size
    cfg.training.num_workers = args.num_workers

    train_ds = CirCorPatientDataset(
        split='train',
        max_cycles=int(cfg.cycle.max_cycles),
        max_locations=4,
        n_phase_bins=int(cfg.cycle.n_phase_bins),
    )
    val_ds = CirCorPatientDataset(
        split='test',
        max_cycles=int(cfg.cycle.max_cycles),
        max_locations=4,
        n_phase_bins=int(cfg.cycle.n_phase_bins),
    )
    print(f'Train patients: {len(train_ds)}, val patients: {len(val_ds)}')

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, collate_fn=collate_patient,
        persistent_workers=args.num_workers > 0,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, collate_fn=collate_patient,
        persistent_workers=args.num_workers > 0,
    )

    module = MultimodalTrainerModule(cfg, base_pipeline, freeze_base=not args.unfreeze_base)
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    print(f'Multimodal trainable params: {trainable/1e6:.2f} M')

    from lightning.pytorch.callbacks import ModelCheckpoint, LearningRateMonitor
    from lightning.pytorch.loggers import CSVLogger

    run_name = 'circor_multimodal'
    ckpt_cb = ModelCheckpoint(
        dirpath=os.path.join(cfg.paths.checkpoints, run_name),
        filename='epoch={epoch:02d}-mm_acc={val/mm_acc:.3f}',
        monitor='val/mm_acc',
        mode='max',
        save_top_k=2,
        save_last=True,
        auto_insert_metric_name=False,
    )
    lr_cb = LearningRateMonitor(logging_interval='step')
    logger = CSVLogger(save_dir=cfg.paths.logs, name=run_name)

    trainer = L.Trainer(
        max_epochs=args.epochs,
        precision=cfg.training.precision,
        gradient_clip_val=float(cfg.training.grad_clip),
        log_every_n_steps=10,
        callbacks=[ckpt_cb, lr_cb],
        logger=logger,
        enable_progress_bar=True,
    )
    trainer.fit(module, train_dataloaders=train_loader, val_dataloaders=val_loader)

    print('\nFinal val metrics:')
    for k in ('val/mm_loss', 'val/mm_acc'):
        if k in trainer.callback_metrics:
            print(f'  {k}: {trainer.callback_metrics[k].item():.4f}')


if __name__ == '__main__':
    main()
