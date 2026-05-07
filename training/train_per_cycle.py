"""SAM-style per-cycle ICBHI training.

Direct AST encoder + linear classifier on each cycle. No cycle aggregator,
no recording-level structure. Replicates the input distribution of the
ICBHI-AST-SAM (Atakanisik et al. 2025) checkpoint -- which was trained on
per-cycle clips -- so we get full benefit of their pretrained backbone.

Loss: weighted cross-entropy on 4-class finding labels.
Metrics: ICBHI score = (Sp + Se) / 2 on the cycle-level 4-class task.

Usage:
    python -m training.train_per_cycle --seed 42 --run-name icbhi_pc_seed42

    # v10: full Atakanisik recipe + RepAugment
    python -m training.train_per_cycle --seed 42 --run-name icbhi_v10_seed42 \\
        --finetune --sam --repaugment --cyclic-pad --oversample
"""

from __future__ import annotations
import argparse
import os
import sys
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import lightning as L
from omegaconf import OmegaConf, DictConfig

from models.encoder import ASTEncoder
from models.ldam_loss import LDAMLoss
from models.sam_optimizer import SAM
from models.repaugment import RepAugment
from data.per_cycle import PerCycleDataModule, DEFAULT_CLIP_SEC
from training.train_classifier import build_cfg


class PerCyclePipeline(L.LightningModule):
    def __init__(self, cfg: DictConfig):
        super().__init__()
        self.save_hyperparameters(OmegaConf.to_container(cfg, resolve=True))
        self.cfg = cfg
        self.n_findings = int(cfg.labels.n_findings)

        backbone_pth = getattr(cfg.encoder, 'backbone_pth', None)
        if backbone_pth in ('', 'null', None):
            backbone_pth = None
        self.encoder = ASTEncoder(
            hf_id=cfg.encoder.hf_id,
            cache_dir=cfg.encoder.cache_dir,
            freeze=bool(cfg.encoder.freeze),
            lora_r=int(getattr(cfg.encoder, 'lora_r', 0)),
            lora_alpha=int(getattr(cfg.encoder, 'lora_alpha', 16)),
            lora_dropout=float(getattr(cfg.encoder, 'lora_dropout', 0.05)),
            use_spec_augment=bool(getattr(cfg.encoder, 'use_spec_augment', False)),
            backbone_pth=backbone_pth,
        )
        # Enable gradient checkpointing on AST when fine-tuning -- saves activation memory
        if not bool(cfg.encoder.freeze):
            try:
                self.encoder.model.gradient_checkpointing_enable()
                print('[PerCyclePipeline] enabled AST gradient_checkpointing for fine-tune')
            except Exception as e:
                print(f'[PerCyclePipeline] gradient_checkpointing not available: {e}')
        self.dropout = nn.Dropout(0.1)
        self.head = nn.Linear(self.encoder.d_model, self.n_findings)

        # Class weights
        weights = getattr(cfg.labels, 'finding_weights', None)
        if weights is not None:
            w = torch.tensor(list(weights), dtype=torch.float32)
            self.register_buffer('finding_class_weights', w)
        else:
            self.finding_class_weights = None

        self.label_smoothing = float(getattr(cfg.training, 'label_smoothing', 0.0))
        self.use_focal = bool(getattr(cfg.training, 'use_focal', False))
        self.focal_gamma = float(getattr(cfg.training, 'focal_gamma', 2.0))
        # LDAM gets initialized in setup() once we have class counts from datamodule
        self.use_ldam = bool(getattr(cfg.training, 'use_ldam', False))
        self.ldam_loss = None       # set later
        self.ldam_max_m = float(getattr(cfg.training, 'ldam_max_m', 0.5))
        self.ldam_scale = float(getattr(cfg.training, 'ldam_scale', 30.0))

        # SAM optimizer (manual optimization)
        self.use_sam = bool(getattr(cfg.training, 'use_sam', False))
        self.sam_rho = float(getattr(cfg.training, 'sam_rho', 0.05))
        if self.use_sam:
            # Lightning needs manual optimization for SAM's two-step procedure
            self.automatic_optimization = False

        # RepAugment (Kim EMBC 2024) -- representation-level masking + minority noise
        self.use_repaugment = bool(getattr(cfg.training, 'use_repaugment', False))
        if self.use_repaugment:
            minority = list(getattr(cfg.training, 'repaug_minority_classes', [2, 3]))
            self.repaugment = RepAugment(
                n_mask_bands=int(getattr(cfg.training, 'repaug_mask_bands', 2)),
                mask_band_len=int(getattr(cfg.training, 'repaug_mask_len', 96)),
                mask_p=float(getattr(cfg.training, 'repaug_mask_p', 0.5)),
                minority_classes=minority,
                gen_sigma=float(getattr(cfg.training, 'repaug_gen_sigma', 1.0)),
                gen_p=float(getattr(cfg.training, 'repaug_gen_p', 0.5)),
            )
        else:
            self.repaugment = None

    def forward(self, audio: torch.Tensor,
                labels: Optional[torch.Tensor] = None,
                apply_repaug: bool = False) -> torch.Tensor:
        # Use the encoder's CLS extraction
        _, cls = self.encoder.forward_with_cls(audio)         # [B, d_model]
        if apply_repaug and self.repaugment is not None:
            cls = self.repaugment(cls, labels)
        return self.head(self.dropout(cls))                   # [B, n_findings]

    def _focal_loss(self, logits, targets, weight=None, gamma=2.0):
        """Multi-class focal loss with optional class weights."""
        ce = F.cross_entropy(logits, targets, weight=weight, reduction='none')
        p_t = torch.exp(-ce)
        focal = ((1.0 - p_t) ** gamma) * ce
        return focal.mean()

    def _compute_loss(self, logits, targets):
        if self.use_ldam and self.ldam_loss is not None:
            return self.ldam_loss(logits, targets)
        if self.use_focal:
            return self._focal_loss(
                logits, targets,
                weight=self.finding_class_weights,
                gamma=self.focal_gamma,
            )
        return F.cross_entropy(
            logits, targets,
            weight=self.finding_class_weights,
            label_smoothing=self.label_smoothing,
        )

    def _step(self, batch, stage: str, apply_repaug: bool = False):
        logits = self(batch['audio'], labels=batch['finding'], apply_repaug=apply_repaug)
        loss = self._compute_loss(logits, batch['finding'])
        acc = (logits.argmax(dim=-1) == batch['finding']).float().mean()
        bsz = batch['audio'].shape[0]
        self.log(f'{stage}/loss', loss, on_epoch=True, prog_bar=(stage == 'train'), batch_size=bsz)
        self.log(f'{stage}/finding_acc', acc, on_epoch=True, prog_bar=(stage == 'val'), batch_size=bsz)

        if stage == 'val':
            # Per-class accuracy for ICBHI score-style monitoring
            with torch.no_grad():
                preds = logits.argmax(dim=-1)
                tgt = batch['finding']
                # Compute per-step ICBHI-style: Sp = recall(0); Se = recall(1,2,3)
                normal_mask = tgt == 0
                abnormal_mask = tgt > 0
                if normal_mask.any():
                    sp = (preds[normal_mask] == 0).float().mean()
                    self.log('val/specificity_batch', sp, on_epoch=True, batch_size=bsz)
                if abnormal_mask.any():
                    se = (preds[abnormal_mask] == tgt[abnormal_mask]).float().mean()
                    self.log('val/sensitivity_batch', se, on_epoch=True, batch_size=bsz)
        return loss, logits

    def training_step(self, batch, batch_idx):
        if not self.use_sam:
            loss, _ = self._step(batch, 'train', apply_repaug=self.use_repaugment)
            return loss

        # Manual optimization: SAM two-step
        opt = self.optimizers()
        # Unwrap LightningOptimizer to reach SAM's custom first_step/second_step
        sam = opt.optimizer if hasattr(opt, 'optimizer') else opt
        sch = self.lr_schedulers()
        grad_clip = float(self.cfg.training.grad_clip)
        # Lightning's self.clip_gradients() refuses when Trainer(gradient_clip_val=0),
        # so bypass it and clip directly with torch.nn.utils.clip_grad_norm_.
        trainable = [p for p in self.parameters() if p.requires_grad]

        # Step 1: forward+backward at current weights, log here
        loss1, _ = self._step(batch, 'train', apply_repaug=self.use_repaugment)
        self.manual_backward(loss1)
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(trainable, max_norm=grad_clip)
        sam.first_step(zero_grad=True)

        # Step 2: forward+backward at perturbed weights, descend from there
        logits2 = self(batch['audio'], labels=batch['finding'],
                       apply_repaug=self.use_repaugment)
        loss2 = self._compute_loss(logits2, batch['finding'])
        self.manual_backward(loss2)
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(trainable, max_norm=grad_clip)
        sam.second_step(zero_grad=True)

        if sch is not None:
            sch.step()
        return loss1

    def validation_step(self, batch, batch_idx):
        self._step(batch, 'val', apply_repaug=False)

    def configure_optimizers(self):
        params = [p for p in self.parameters() if p.requires_grad]
        if self.use_sam:
            optimizer = SAM(
                params,
                base_optimizer_cls=torch.optim.AdamW,
                rho=self.sam_rho,
                lr=float(self.cfg.training.lr),
                weight_decay=float(self.cfg.training.weight_decay),
            )
        else:
            optimizer = torch.optim.AdamW(
                params,
                lr=float(self.cfg.training.lr),
                weight_decay=float(self.cfg.training.weight_decay),
            )
        total_steps = max(int(self.trainer.estimated_stepping_batches), 1)
        warmup_epochs = int(getattr(self.cfg.training, 'warmup_epochs', 2))
        warmup_steps = max(int(warmup_epochs * total_steps / max(self.cfg.training.epochs, 1)), 1)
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


def build_per_cycle_trainer(cfg: DictConfig, run_name: str) -> L.Trainer:
    from lightning.pytorch.callbacks import ModelCheckpoint, LearningRateMonitor
    from lightning.pytorch.loggers import CSVLogger

    # Slash-free filename (val/finding_acc with the slash in the format placeholder
    # has been flaky on some Lightning versions) + explicit val-driven checkpointing
    # so manual-opt mode (used by SAM in v10) doesn't silently skip top-k saves.
    # The val accuracy is still the monitor; the value lives in the metrics CSV.
    ckpt_cb = ModelCheckpoint(
        dirpath=os.path.join(cfg.paths.checkpoints, run_name),
        filename='best-epoch{epoch:02d}',
        monitor='val/finding_acc',
        mode='max',
        save_top_k=2,
        save_last=True,
        auto_insert_metric_name=False,
        every_n_epochs=1,
        save_on_train_epoch_end=False,   # checkpoint AFTER validation, not after train
    )
    lr_cb = LearningRateMonitor(logging_interval='step')
    logger = CSVLogger(save_dir=cfg.paths.logs, name=run_name)
    # In manual optimization mode, gradient_clip_val must be 0 (we clip manually)
    use_sam = bool(getattr(cfg.training, 'use_sam', False))
    grad_clip_trainer = 0 if use_sam else float(cfg.training.grad_clip)
    return L.Trainer(
        max_epochs=int(cfg.training.epochs),
        precision=cfg.training.precision,
        gradient_clip_val=grad_clip_trainer,
        log_every_n_steps=10,
        callbacks=[ckpt_cb, lr_cb],
        logger=logger,
        enable_progress_bar=True,
    )


def main(seed_override=None, run_name_override=None,
         finetune=False, use_focal=False, strong_weights=False,
         oversample=False, use_ldam=False,
         use_sam=False, use_repaugment=False, cyclic_pad=False):
    cfg = build_cfg('lung')
    seed = int(seed_override) if seed_override is not None else int(getattr(cfg.training, 'seed', 42))
    L.seed_everything(seed, workers=True)
    torch.set_float32_matmul_precision('high')

    # Apply CLI overrides for v8b experiments
    if finetune:
        cfg.encoder.freeze = False
        cfg.training.lr = 2.0e-5            # very low for full fine-tune
        cfg.training.weight_decay = 0.01
        cfg.training.per_cycle_batch_size = 16  # halve due to memory
        cfg.training.epochs = 20            # fewer epochs to limit overfit
        cfg.training.warmup_epochs = 2
        cfg.training.label_smoothing = 0.1
    if use_focal:
        cfg.training.use_focal = True
        cfg.training.focal_gamma = 2.0
    if strong_weights:
        cfg.labels.finding_weights = [0.4, 0.7, 1.5, 2.4]   # more aggressive than [0.7, 0.85, 1.1, 1.35]
    if use_ldam:
        cfg.training.use_ldam = True
        cfg.training.ldam_max_m = 0.5
        cfg.training.ldam_scale = 30.0
        # LDAM works best WITHOUT additional class weights (margin already handles imbalance)
        cfg.labels.finding_weights = None
        # Disable focal when LDAM is on
        cfg.training.use_focal = False

    # v10: SAM-paper recipe (Atakanisik 2025) + RepAugment
    if use_sam:
        cfg.training.use_sam = True
        cfg.training.sam_rho = 0.05
        # SAM doubles per-step compute -> halve batch size for memory headroom,
        # lower LR slightly since perturbed gradients can be larger.
        if finetune:
            cfg.training.lr = 1.0e-5
            cfg.training.per_cycle_batch_size = 8
    if use_repaugment:
        cfg.training.use_repaugment = True
        cfg.training.repaug_mask_bands = 2
        cfg.training.repaug_mask_len = 96      # ~1/8 of d_model=768
        cfg.training.repaug_mask_p = 0.5
        cfg.training.repaug_minority_classes = [2, 3]   # wheeze + both
        cfg.training.repaug_gen_sigma = 1.0
        cfg.training.repaug_gen_p = 0.5

    dm = PerCycleDataModule(
        dataset_name=cfg.dataset.name,
        batch_size=int(getattr(cfg.training, 'per_cycle_batch_size', 32)),
        num_workers=int(cfg.training.num_workers),
        clip_sec=float(getattr(cfg.training, 'per_cycle_clip_sec', DEFAULT_CLIP_SEC)),
        target_sr=int(cfg.audio.sample_rate),
        use_val_split=bool(getattr(cfg.training, 'use_val_split', False)),
        val_frac=float(getattr(cfg.training, 'val_frac', 0.20)),
        val_seed=int(getattr(cfg.training, 'val_seed', 42)),
        oversample=bool(oversample),
        cyclic_pad=bool(cyclic_pad),
    )
    # LDAM needs class counts from training set
    dm.setup()

    pipeline = PerCyclePipeline(cfg)
    if pipeline.use_ldam:
        cls_counts = dm.get_class_counts()
        pipeline.ldam_loss = LDAMLoss(
            cls_counts,
            max_m=pipeline.ldam_max_m,
            scale=pipeline.ldam_scale,
        )
        print(f'[LDAM] class counts: {cls_counts}')
        print(f'[LDAM] margins: {pipeline.ldam_loss.m_list.tolist()}')
    trainable = sum(p.numel() for p in pipeline.parameters() if p.requires_grad)
    total = sum(p.numel() for p in pipeline.parameters())
    print(f'PerCycle: trainable / total params: {trainable/1e6:.2f}M / {total/1e6:.2f}M')
    print(f'Seed: {seed}')
    if pipeline.use_sam:
        print(f'[v10] SAM optimizer enabled (rho={pipeline.sam_rho}) -- 2x per-step compute')
    if pipeline.use_repaugment:
        print(f'[v10] RepAugment enabled (minority={pipeline.repaugment.minority_classes})')
    if cyclic_pad:
        print('[v10] cyclic padding enabled (audio repeat instead of zero-pad)')

    run_name = run_name_override or f'{cfg.dataset.name}_per_cycle'
    trainer = build_per_cycle_trainer(cfg, run_name)
    trainer.fit(pipeline, datamodule=dm)
    print('\nFinal val:')
    for k in ('val/loss', 'val/finding_acc', 'val/sensitivity_batch', 'val/specificity_batch'):
        if k in trainer.callback_metrics:
            print(f'  {k}: {trainer.callback_metrics[k].item():.4f}')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, default=None)
    p.add_argument('--run-name', default=None)
    p.add_argument('--finetune', action='store_true',
                   help='Full fine-tune of encoder (Path B) -- override freeze=False, lr=2e-5')
    p.add_argument('--focal', action='store_true',
                   help='Use focal loss (Path C component)')
    p.add_argument('--strong-weights', action='store_true',
                   help='Use stronger class weights [0.4, 0.7, 1.5, 2.4] (Path C component)')
    p.add_argument('--oversample', action='store_true',
                   help='Class-balanced WeightedRandomSampler')
    p.add_argument('--ldam', action='store_true',
                   help='Use LDAM loss (overrides focal/class-weights)')
    p.add_argument('--sam', action='store_true',
                   help='SAM optimizer (v10) -- Sharpness-Aware Minimization, 2x per-step cost')
    p.add_argument('--repaugment', action='store_true',
                   help='RepAugment (v10) -- representation masking + minority Gaussian noise')
    p.add_argument('--cyclic-pad', action='store_true',
                   help='Cyclic padding (v10) -- repeat audio to fill clip instead of zero-pad')
    args = p.parse_args()
    main(seed_override=args.seed, run_name_override=args.run_name,
         finetune=args.finetune, use_focal=args.focal,
         strong_weights=args.strong_weights,
         oversample=args.oversample, use_ldam=args.ldam,
         use_sam=args.sam, use_repaugment=args.repaugment,
         cyclic_pad=args.cyclic_pad)
