"""PyTorch Lightning training module for the PhaseVerify pipeline.

Composes:
    audio --> ASTEncoder (frozen) --> frame_features
            --> pool_frames_to_cycles --> cycle_features
            --> CycleAggregator --> recording_emb, per_cycle_emb
            --> PhaseVerifyHeads --> quality, finding, diagnosis logits

Loss:
    L = w_q * CE(quality)         # step 1
      + w_f * CE(finding | mask)  # step 3 (per-cycle, ignore_index for padding)
      + w_d * CE(diagnosis)       # step 4
(Step 2 supervision lives in PRM training; here we just use GT cycle bounds.)

Logged metrics:
    train/loss, train/loss_{q,f,d}, train/lr
    val/loss, val/loss_{q,f,d}, val/diag_acc, val/finding_acc, val/quality_acc

Detailed eval (ICBHI score, calibration, ECE) is computed in eval/ modules
called separately, not inside this Lightning module.

Usage:
    python -m training.train_classifier lung    # uses configs/lung.yaml
    python -m training.train_classifier heart   # uses configs/heart.yaml
"""

from __future__ import annotations
import os
import sys
from typing import Any, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
import lightning as L
from omegaconf import OmegaConf, DictConfig

from models.encoder import ASTEncoder, pool_frames_to_cycles
from models.cycle_aggregator import CycleAggregator
from models.heads import PhaseVerifyHeads
from models.supcon_loss import SupConLoss
from models.patch_mix import PatchMixContrastiveHead, t_patch_mix, sample_mix_ratio
from data.dataloaders import PhaseVerifyDataModule


IGNORE_INDEX = -100


class PhaseVerifyPipeline(L.LightningModule):
    def __init__(self, cfg: DictConfig):
        super().__init__()
        # Save flat dict so checkpoint loads cleanly
        self.save_hyperparameters(OmegaConf.to_container(cfg, resolve=True))
        self.cfg = cfg

        # Adapter / SpecAugment options (LungAdapter takes precedence over LoRA)
        lora_r = int(getattr(cfg.encoder, 'lora_r', 0))
        use_lung_adapter = bool(getattr(cfg.encoder, 'use_lung_adapter', False))
        use_spec_aug = bool(getattr(cfg.encoder, 'use_spec_augment', False))
        backbone_pth = getattr(cfg.encoder, 'backbone_pth', None)
        if backbone_pth in ('', 'null', None):
            backbone_pth = None
        self.encoder = ASTEncoder(
            hf_id=cfg.encoder.hf_id,
            cache_dir=cfg.encoder.cache_dir,
            freeze=cfg.encoder.freeze,
            lora_r=lora_r,
            lora_alpha=int(getattr(cfg.encoder, 'lora_alpha', 16)),
            lora_dropout=float(getattr(cfg.encoder, 'lora_dropout', 0.05)),
            use_spec_augment=use_spec_aug,
            use_lung_adapter=use_lung_adapter,
            lung_adapter_dim=int(getattr(cfg.encoder, 'lung_adapter_dim', 16)),
            lung_res_ratio=float(getattr(cfg.encoder, 'lung_res_ratio', 0.15)),
            backbone_pth=backbone_pth,
        )
        # num_layers may be absent in older base.yaml -- default to 1
        n_layers = int(cfg.aggregator.get('num_layers', 1)) if hasattr(cfg.aggregator, 'get') else int(getattr(cfg.aggregator, 'num_layers', 1))
        self.aggregator = CycleAggregator(
            d_model=cfg.aggregator.d_model,
            n_heads=cfg.aggregator.n_heads,
            n_phase_bins=cfg.cycle.n_phase_bins,
            max_cycles=cfg.cycle.max_cycles,
            ffn_mult=cfg.aggregator.ffn_mult,
            dropout=cfg.aggregator.dropout,
            num_layers=n_layers,
        )
        self.heads = PhaseVerifyHeads(
            d_model=cfg.aggregator.d_model,
            n_findings=cfg.labels.n_findings,
            n_diagnoses=cfg.labels.n_diagnoses,
            dropout=cfg.aggregator.dropout,
        )

        self.lw = cfg.training.loss_weights

        # Class-weighted finding loss (rare classes up-weighted)
        finding_weights = getattr(cfg.labels, 'finding_weights', None)
        if finding_weights is not None:
            w = torch.tensor(list(finding_weights), dtype=torch.float32)
            self.register_buffer('finding_class_weights', w)
        else:
            self.finding_class_weights = None

        # SupCon auxiliary loss on per-cycle embeddings (zero by default)
        self.supcon_weight = float(getattr(cfg.training.loss_weights, 'supcon', 0.0))
        if self.supcon_weight > 0.0:
            self.supcon = SupConLoss(
                temperature=float(getattr(cfg.training, 'supcon_temperature', 0.1)),
            )
        else:
            self.supcon = None

        # Patch-Mix Contrastive (zero by default; enables Wave 3 when > 0)
        self.patchmix_weight = float(getattr(cfg.training.loss_weights, 'patchmix', 0.0))
        if self.patchmix_weight > 0.0:
            self.patchmix_head = PatchMixContrastiveHead(
                d_model=int(cfg.aggregator.d_model),
                projection_dim=int(getattr(cfg.training, 'patchmix_proj_dim', 128)),
                temperature=float(getattr(cfg.training, 'patchmix_temperature', 0.06)),
            )
            self.patchmix_alpha = float(getattr(cfg.training, 'patchmix_alpha', 0.5))
        else:
            self.patchmix_head = None
            self.patchmix_alpha = 0.0

    # ---------------------------------------------------------------------
    # Forward
    # ---------------------------------------------------------------------

    def forward(self, batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        frame_features = self.encoder(batch['audio'])
        cycle_features = pool_frames_to_cycles(
            frame_features,
            batch['cycle_starts_sec'],
            batch['cycle_ends_sec'],
            batch['cycle_mask'],
            self.encoder.frames_per_sec,
        )
        rec_emb, per_cyc_emb = self.aggregator(
            cycle_features,
            batch['phase_ids'],
            batch['cycle_mask'],
        )
        out = self.heads(rec_emb, per_cyc_emb)
        out['recording_emb'] = rec_emb
        out['per_cycle_emb'] = per_cyc_emb
        return out

    # ---------------------------------------------------------------------
    # Loss
    # ---------------------------------------------------------------------

    def _focal_loss(self, logits, targets, weight=None, gamma=2.0, ignore_index=IGNORE_INDEX):
        """Multi-class focal loss with optional class weights and ignore_index.

        FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
        """
        ce = F.cross_entropy(logits, targets, weight=weight, ignore_index=ignore_index, reduction='none')
        # p_t = exp(-ce)
        p_t = torch.exp(-ce)
        focal = ((1.0 - p_t) ** gamma) * ce
        valid = targets != ignore_index
        if not valid.any():
            return focal.mean() * 0.0   # no valid items
        return focal[valid].mean()

    def _losses(self, out, batch):
        ls = float(getattr(self.cfg.training, 'label_smoothing', 0.0))
        loss_q = F.cross_entropy(out['quality'], batch['quality'], label_smoothing=ls)
        n_find = out['finding'].shape[-1]
        use_focal = bool(getattr(self.cfg.training, 'use_focal', False))
        finding_logits = out['finding'].reshape(-1, n_find)
        finding_targets = batch['cycle_findings'].reshape(-1)
        weight = self.finding_class_weights if self.finding_class_weights is not None else None
        if use_focal:
            gamma = float(getattr(self.cfg.training, 'focal_gamma', 2.0))
            loss_f = self._focal_loss(finding_logits, finding_targets, weight=weight, gamma=gamma)
        else:
            loss_f = F.cross_entropy(
                finding_logits, finding_targets,
                ignore_index=IGNORE_INDEX, weight=weight, label_smoothing=ls,
            )
        loss_d = F.cross_entropy(out['diagnosis'], batch['diagnosis'], label_smoothing=ls)
        return loss_q, loss_f, loss_d

    def _accuracies(self, out, batch):
        diag_acc = (out['diagnosis'].argmax(dim=-1) == batch['diagnosis']).float().mean()
        quality_acc = (out['quality'].argmax(dim=-1) == batch['quality']).float().mean()
        # Per-cycle finding accuracy (only on valid cycles)
        valid = batch['cycle_findings'] != IGNORE_INDEX
        finding_pred = out['finding'].argmax(dim=-1)
        finding_correct = (finding_pred == batch['cycle_findings']) & valid
        denom = valid.sum().clamp(min=1).float()
        finding_acc = finding_correct.sum().float() / denom
        return diag_acc, finding_acc, quality_acc

    # ---------------------------------------------------------------------
    # Patch-Mix Contrastive (Wave 3)
    # ---------------------------------------------------------------------

    def _patch_mix_contrastive(self, batch) -> torch.Tensor:
        """Pair-up batch, T-Patch-Mix at AST input level, InfoNCE on CLS embeddings.

        Memory-efficient: A and B encoder forwards run under no_grad (we only
        need their CLS embeddings as targets for the InfoNCE positive pairs).
        Only the MIXED forward retains gradient -- that's what propagates
        contrastive signal back to LoRA + aggregator + heads.
        """
        audio = batch['audio']
        B = audio.shape[0]
        if B < 2:
            return audio.sum() * 0.0

        # No-grad reference forwards for source CLS embeddings + input_values
        with torch.no_grad():
            _, cls_a, input_values_a = self.encoder.forward_with_cls(audio, return_input_values=True)
            perm = torch.randperm(B, device=audio.device)
            audio_b = audio[perm]
            _, cls_b, input_values_b = self.encoder.forward_with_cls(audio_b, return_input_values=True)

        # Patch-mix the mel inputs (no grad needed -- they're constants)
        iv_a_first = input_values_a[:, 0, :, :]
        iv_b_first = input_values_b[:, 0, :, :]
        mix_ratio = sample_mix_ratio(self.patchmix_alpha)
        mixed_first, _, _, _ = t_patch_mix(iv_a_first, iv_b_first, 1.0 - mix_ratio)
        mixed_iv = input_values_a.clone()
        mixed_iv[:, 0, :, :] = mixed_first

        # Only the MIXED encoder forward retains gradient
        _, cls_mixed = self.encoder.encode_input_values(mixed_iv)

        # cls_a and cls_b are detached (already no_grad) so the contrastive loss
        # propagates only through cls_mixed -> encoder LoRA + projection head
        return self.patchmix_head(cls_mixed, cls_a.detach(), cls_b.detach())

    # ---------------------------------------------------------------------
    # Training / validation steps
    # ---------------------------------------------------------------------

    def training_step(self, batch, batch_idx):
        # Optional MixUp on cycle embeddings for regularization (manual form: we
        # need to forward twice -- once on the original batch, once on the
        # permuted batch -- and mix the per-cycle embeddings before the heads).
        # For simplicity here we mix at the *audio* level when alpha > 0; the
        # cycle bounds stay aligned because we only mix the audio signal.
        mixup_alpha = float(getattr(self.cfg.training, 'mixup_alpha', 0.0))
        if mixup_alpha > 0.0 and self.training:
            B = batch['audio'].shape[0]
            lam = torch.distributions.Beta(mixup_alpha, mixup_alpha).sample().item()
            lam = max(lam, 1.0 - lam)   # use larger half so labels aren't badly disrupted
            perm = torch.randperm(B, device=batch['audio'].device)
            mixed_batch = {**batch}
            mixed_batch['audio'] = lam * batch['audio'] + (1 - lam) * batch['audio'][perm]
            out = self(mixed_batch)
            loss_q1, loss_f1, loss_d1 = self._losses(out, batch)
            # Permuted-target component
            perm_batch = {k: (v[perm] if torch.is_tensor(v) else v) for k, v in batch.items()}
            loss_q2, loss_f2, loss_d2 = self._losses(out, perm_batch)
            loss_q = lam * loss_q1 + (1 - lam) * loss_q2
            loss_f = lam * loss_f1 + (1 - lam) * loss_f2
            loss_d = lam * loss_d1 + (1 - lam) * loss_d2
        else:
            out = self(batch)
            loss_q, loss_f, loss_d = self._losses(out, batch)

        loss_sc = torch.zeros((), device=loss_f.device)
        if self.supcon is not None:
            # per_cycle_emb: [B, N, D]; flatten to [B*N, D] and label-flatten
            B, N, D = out['per_cycle_emb'].shape
            feats = out['per_cycle_emb'].reshape(B * N, D)
            labels = batch['cycle_findings'].reshape(B * N)
            mask = (batch['cycle_mask'] & (batch['cycle_findings'] != IGNORE_INDEX)).reshape(B * N)
            loss_sc = self.supcon(feats, labels, mask)

        # Patch-Mix Contrastive Learning auxiliary (Wave 3)
        loss_pm = torch.zeros((), device=loss_f.device)
        if self.patchmix_head is not None and self.training:
            loss_pm = self._patch_mix_contrastive(batch)

        loss = (self.lw.quality   * loss_q
                + self.lw.finding   * loss_f
                + self.lw.diagnosis * loss_d
                + self.supcon_weight * loss_sc
                + self.patchmix_weight * loss_pm)

        bsz = batch['audio'].shape[0]
        self.log('train/loss',   loss,   on_step=True, on_epoch=True, prog_bar=True, batch_size=bsz)
        if self.patchmix_head is not None:
            self.log('train/loss_pm', loss_pm, on_step=False, on_epoch=True, batch_size=bsz)
        self.log('train/loss_q', loss_q, on_step=False, on_epoch=True, batch_size=bsz)
        self.log('train/loss_f', loss_f, on_step=False, on_epoch=True, batch_size=bsz)
        self.log('train/loss_d', loss_d, on_step=False, on_epoch=True, batch_size=bsz)
        if self.supcon is not None:
            self.log('train/loss_sc', loss_sc, on_step=False, on_epoch=True, batch_size=bsz)

        diag_acc, finding_acc, _ = self._accuracies(out, batch)
        self.log('train/diag_acc',    diag_acc,    on_step=False, on_epoch=True, batch_size=bsz)
        self.log('train/finding_acc', finding_acc, on_step=False, on_epoch=True, batch_size=bsz)
        return loss

    def validation_step(self, batch, batch_idx):
        out = self(batch)
        loss_q, loss_f, loss_d = self._losses(out, batch)
        loss = (self.lw.quality   * loss_q
                + self.lw.finding   * loss_f
                + self.lw.diagnosis * loss_d)
        diag_acc, finding_acc, quality_acc = self._accuracies(out, batch)

        bsz = batch['audio'].shape[0]
        self.log('val/loss',        loss,        on_epoch=True, prog_bar=True, batch_size=bsz)
        self.log('val/loss_q',      loss_q,      on_epoch=True, batch_size=bsz)
        self.log('val/loss_f',      loss_f,      on_epoch=True, batch_size=bsz)
        self.log('val/loss_d',      loss_d,      on_epoch=True, batch_size=bsz)
        self.log('val/diag_acc',    diag_acc,    on_epoch=True, batch_size=bsz)
        self.log('val/finding_acc', finding_acc, on_epoch=True, prog_bar=True, batch_size=bsz)
        self.log('val/quality_acc', quality_acc, on_epoch=True, batch_size=bsz)

    # ---------------------------------------------------------------------
    # Optimizer + scheduler (linear warmup -> cosine decay, step-based)
    # ---------------------------------------------------------------------

    def configure_optimizers(self):
        params = [p for p in self.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            params,
            lr=float(self.cfg.training.lr),
            weight_decay=float(self.cfg.training.weight_decay),
        )

        # Lightning resolves estimated_stepping_batches lazily once the trainer is attached.
        total_steps = max(int(self.trainer.estimated_stepping_batches), 1)
        warmup_steps = max(
            int(self.cfg.training.warmup_epochs * total_steps / max(self.cfg.training.epochs, 1)),
            1,
        )
        cosine_steps = max(total_steps - warmup_steps, 1)

        warmup = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.01, end_factor=1.0, total_iters=warmup_steps,
        )
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cosine_steps,
        )
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=[warmup, cosine], milestones=[warmup_steps],
        )
        return {
            'optimizer': optimizer,
            'lr_scheduler': {'scheduler': scheduler, 'interval': 'step'},
        }


# -----------------------------------------------------------------------------
# Convenience: build pipeline + datamodule + trainer from a config name
# -----------------------------------------------------------------------------

def build_cfg(dataset: str) -> DictConfig:
    if dataset not in ('lung', 'heart'):
        raise ValueError(f'dataset must be lung|heart, got {dataset!r}')
    base = OmegaConf.load('configs/base.yaml')
    spec = OmegaConf.load(f'configs/{dataset}.yaml')
    return OmegaConf.merge(base, spec)


def build_trainer(cfg: DictConfig, run_name: str) -> L.Trainer:
    from lightning.pytorch.callbacks import ModelCheckpoint, LearningRateMonitor
    from lightning.pytorch.loggers import CSVLogger

    monitor = str(getattr(cfg.training, 'monitor_metric', 'val/diag_acc'))
    # Slash-free filename + explicit val-driven checkpointing -- the same fix
    # we applied to train_per_cycle. Some Lightning versions silently skip
    # top-k saves when the filename placeholder contains a slash AND val is
    # driven from a non-trivial loop, leaving only last.ckpt. Avoid this by
    # not embedding the metric value in the filename.
    ckpt_cb = ModelCheckpoint(
        dirpath=os.path.join(cfg.paths.checkpoints, run_name),
        filename='best-epoch{epoch:02d}',
        monitor=monitor,
        mode='max',
        save_top_k=2,
        save_last=True,
        auto_insert_metric_name=False,
        every_n_epochs=1,
        save_on_train_epoch_end=False,
    )
    lr_cb = LearningRateMonitor(logging_interval='step')
    logger = CSVLogger(save_dir=cfg.paths.logs, name=run_name)

    return L.Trainer(
        max_epochs=int(cfg.training.epochs),
        precision=cfg.training.precision,
        gradient_clip_val=float(cfg.training.grad_clip),
        log_every_n_steps=int(cfg.wandb.log_every_n_steps),
        callbacks=[ckpt_cb, lr_cb],
        logger=logger,
        enable_progress_bar=True,
        deterministic=False,
    )


def main(dataset: str, run_name_suffix: str = '', seed_override: int = None, run_name_override: str = None):
    cfg = build_cfg(dataset)
    seed = int(seed_override) if seed_override is not None else int(getattr(cfg.training, 'seed', cfg.seed))
    L.seed_everything(seed, workers=True)
    # A100 / Ampere+ tensor-core acceleration; harmless on older GPUs
    torch.set_float32_matmul_precision('high')

    dm = PhaseVerifyDataModule(
        dataset_name=cfg.dataset.name,
        batch_size=int(cfg.training.batch_size),
        num_workers=int(cfg.training.num_workers),
        max_cycles=int(cfg.cycle.max_cycles),
        n_phase_bins=int(cfg.cycle.n_phase_bins),
        use_val_split=bool(getattr(cfg.training, 'use_val_split', False)),
        val_frac=float(getattr(cfg.training, 'val_frac', 0.20)),
        val_seed=int(getattr(cfg.training, 'val_seed', 42)),
    )
    pipeline = PhaseVerifyPipeline(cfg)

    trainable_params = sum(p.numel() for p in pipeline.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in pipeline.parameters())
    print(f'Trainable / total params: {trainable_params/1e6:.2f}M / {total_params/1e6:.2f}M')
    print(f'Seed: {seed}, use_val_split: {bool(getattr(cfg.training, "use_val_split", False))}')

    if run_name_override is not None:
        run_name = run_name_override
    else:
        run_name = f'{cfg.dataset.name}_baseline{run_name_suffix}'
    trainer = build_trainer(cfg, run_name)

    trainer.fit(pipeline, datamodule=dm)
    print('\nFinal val metrics:')
    metrics = trainer.callback_metrics
    for k in ('val/loss', 'val/diag_acc', 'val/finding_acc', 'val/quality_acc'):
        if k in metrics:
            print(f'  {k}: {metrics[k].item():.4f}')


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('dataset', choices=['lung', 'heart'])
    p.add_argument('--seed', type=int, default=None, help='Override training.seed (for multi-seed runs)')
    p.add_argument('--run-name', default=None, help='Override default run_name')
    args = p.parse_args()
    main(args.dataset, seed_override=args.seed, run_name_override=args.run_name)
