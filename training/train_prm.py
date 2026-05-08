"""PyTorch Lightning trainer for AuscultPRM.

Pipeline (assumed already trained from step 21/22) is loaded frozen and used
only to produce the audio-context embedding `recording_emb` for each batch.

For each batch we:
    1. Run the frozen pipeline once -> recording_emb [B, D] (no grad)
    2. Generate K perturbed chains via training/perturbations.make_training_chains
    3. Score each chain with the trainable AuscultPRM
    4. BCE loss on per-step labels [B, 4]

K chains share the same recording_emb (the audio doesn't change across
perturbations); only the step outputs vary. This matches what we use at
inference time when stochastic dropout in aggregator/heads varies the chain
output but encoder output is shared.

Usage:
    python -m training.train_prm lung  --pipeline-ckpt checkpoints/icbhi_baseline_v1/last.ckpt
    python -m training.train_prm heart --pipeline-ckpt checkpoints/circor_baseline_v1/last.ckpt
"""

from __future__ import annotations
import os
import sys
from typing import Any, Dict, Optional

import torch
import torch.nn.functional as F
import lightning as L
from omegaconf import OmegaConf, DictConfig

from models.prm import AuscultPRM
from training.train_classifier import PhaseVerifyPipeline, build_cfg
from training.perturbations import make_training_chains, make_mixed_training_chains
from data.dataloaders import PhaseVerifyDataModule


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

def load_pipeline(cfg: DictConfig, ckpt_path: str) -> PhaseVerifyPipeline:
    """Build PhaseVerifyPipeline and load state dict from a Lightning checkpoint.

    Uses the architecture hyperparameters saved IN THE CHECKPOINT (encoder,
    aggregator, cycle, labels) so the model shape matches the saved weights
    even if the current configs/lung.yaml has been edited since training.
    Training/PRM hyperparameters keep coming from the passed `cfg`.
    """
    state = torch.load(ckpt_path, map_location='cpu', weights_only=False)

    # Architecture-relevant fields must match the checkpoint, not the current cfg
    arch_keys = ('encoder', 'aggregator', 'cycle', 'labels')
    if 'hyper_parameters' in state:
        saved = OmegaConf.create(state['hyper_parameters'])
        cfg_dict = OmegaConf.to_container(cfg, resolve=True)
        for k in arch_keys:
            if k in saved:
                cfg_dict[k] = OmegaConf.to_container(saved[k], resolve=True)
        cfg = OmegaConf.create(cfg_dict)
        print(f'[load_pipeline] using checkpoint architecture: '
              f'lora_r={cfg.encoder.get("lora_r", 0)}, '
              f'num_layers={cfg.aggregator.get("num_layers", 1)}')

    pipeline = PhaseVerifyPipeline(cfg)
    sd = state['state_dict'] if 'state_dict' in state else state
    pipeline.load_state_dict(sd, strict=True)
    pipeline.eval()
    for p in pipeline.parameters():
        p.requires_grad = False
    return pipeline


# -----------------------------------------------------------------------------
# Lightning module
# -----------------------------------------------------------------------------

class PRMTrainerModule(L.LightningModule):
    def __init__(self, cfg: DictConfig, pipeline: PhaseVerifyPipeline):
        super().__init__()
        # Don't include the pipeline weights in our hparams (huge)
        self.save_hyperparameters(OmegaConf.to_container(cfg, resolve=True))
        self.cfg = cfg

        # Frozen pipeline -- not a submodule we train
        self._pipeline = pipeline                  # underscore so Lightning doesn't treat as trainable param
        self.prm = AuscultPRM(
            audio_dim=cfg.aggregator.d_model,
            n_findings=cfg.labels.n_findings,
            n_diagnoses=cfg.labels.n_diagnoses,
            hidden_dim=int(cfg.prm.step_dim),
            dropout=float(cfg.prm.dropout),
        )

        self.n_chains = int(cfg.prm_training.n_perturbed_chains)
        self.n_findings = int(cfg.labels.n_findings)
        self.n_diagnoses = int(cfg.labels.n_diagnoses)

    # The frozen pipeline lives outside the module's trainable params
    def setup(self, stage: Optional[str] = None):
        self._pipeline.to(self.device)
        self._pipeline.eval()

    @torch.no_grad()
    def _audio_context(self, batch):
        """Run frozen pipeline once to get recording_emb (audio context)."""
        out = self._pipeline(batch)
        return out['recording_emb'].detach()

    def _score_chains_and_loss(self, batch):
        """Generate K chains, score each with PRM, return mean BCE loss + per-step diagnostics.

        Uses BCEWithLogitsLoss (autocast-safe) on raw logits; sigmoid is applied
        only for the diagnostic 'all_scores' tensor returned for metric logging.

        Uses MIXED chains: half from the trained pipeline (MC-dropout, realistic
        failure distribution) and half synthesized at mid-to-high severity (hard
        negatives). Prevents the train/test distribution mismatch we saw on the
        first PRM training run.
        """
        recording_emb = self._audio_context(batch)
        chains_with_labels = make_mixed_training_chains(
            pipeline=self._pipeline,
            batch=batch,
            n_findings=self.n_findings,
            n_diagnoses=self.n_diagnoses,
            n_chains=self.n_chains,
        )

        total_loss = 0.0
        all_scores = []
        all_labels = []
        for chain, labels in chains_with_labels:
            step_emb = self.prm.encode_step_outputs(
                quality_logits=chain['quality_logits'],
                cycle_starts=chain['cycle_starts_sec'],
                cycle_ends=chain['cycle_ends_sec'],
                cycle_mask=chain['cycle_mask'],
                pred_iou=chain['pred_iou'],
                finding_logits=chain['finding_logits'],
                diagnosis_logits=chain['diagnosis_logits'],
            )
            logits = self.prm.forward_logits(recording_emb, step_emb)   # [B, 4]
            # Per-step pos_weight balances skewed step-label distributions
            # (step1 ~96% positives, step3 ~37%). Without this, PRM converges to
            # "always say correct" for the high-positive steps.
            pos_freq = labels.float().mean(dim=0).clamp(0.05, 0.95)
            pos_weight = (1.0 - pos_freq) / pos_freq                    # [4]
            loss = F.binary_cross_entropy_with_logits(
                logits, labels.float(), pos_weight=pos_weight,
            )
            total_loss = total_loss + loss

            all_scores.append(torch.sigmoid(logits).detach())
            all_labels.append(labels.detach())

        return total_loss / len(chains_with_labels), torch.cat(all_scores, dim=0), torch.cat(all_labels, dim=0)

    def training_step(self, batch, batch_idx):
        loss, _, _ = self._score_chains_and_loss(batch)
        bsz = batch['audio'].shape[0]
        self.log('train/prm_loss', loss, on_step=True, on_epoch=True, prog_bar=True, batch_size=bsz)
        return loss

    def validation_step(self, batch, batch_idx):
        loss, scores, labels = self._score_chains_and_loss(batch)
        bsz = batch['audio'].shape[0]

        self.log('val/prm_loss', loss, on_epoch=True, prog_bar=True, batch_size=bsz)

        preds = (scores >= 0.5).long()
        for i in range(4):
            acc = (preds[:, i] == labels[:, i]).float().mean()
            self.log(f'val/prm_step{i+1}_acc', acc, on_epoch=True, batch_size=bsz)

    def configure_optimizers(self):
        params = [p for p in self.prm.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            params,
            lr=float(self.cfg.prm_training.lr),
            weight_decay=float(self.cfg.prm_training.weight_decay),
        )
        total_steps = max(int(self.trainer.estimated_stepping_batches), 1)
        warmup_epochs = int(self.cfg.prm_training.warmup_epochs)
        warmup_steps = max(int(warmup_epochs * total_steps / max(self.cfg.prm_training.epochs, 1)), 1)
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
# Main
# -----------------------------------------------------------------------------

def build_prm_trainer(cfg: DictConfig, run_name: str) -> L.Trainer:
    from lightning.pytorch.callbacks import ModelCheckpoint, LearningRateMonitor
    from lightning.pytorch.loggers import CSVLogger

    ckpt_cb = ModelCheckpoint(
        dirpath=os.path.join(cfg.paths.checkpoints, run_name),
        filename='epoch={epoch:02d}-prm_loss={val/prm_loss:.3f}',
        monitor='val/prm_loss',
        mode='min',
        save_top_k=2,
        save_last=True,
        auto_insert_metric_name=False,
    )
    lr_cb = LearningRateMonitor(logging_interval='step')
    logger = CSVLogger(save_dir=cfg.paths.logs, name=run_name)

    return L.Trainer(
        max_epochs=int(cfg.prm_training.epochs),
        precision=cfg.training.precision,
        gradient_clip_val=float(cfg.training.grad_clip),
        log_every_n_steps=int(cfg.wandb.log_every_n_steps),
        callbacks=[ckpt_cb, lr_cb],
        logger=logger,
        enable_progress_bar=True,
        deterministic=False,
    )


def main(dataset: str, pipeline_ckpt: str, run_name_suffix: str = '',
         seed_override: int = None, run_name_override: str = None):
    cfg = build_cfg(dataset)
    seed = int(seed_override) if seed_override is not None else int(cfg.seed)
    L.seed_everything(seed, workers=True)
    print(f'PRM training seed: {seed}')
    # A100 / Ampere+ tensor-core acceleration; harmless on older GPUs
    torch.set_float32_matmul_precision('high')

    if not os.path.isfile(pipeline_ckpt):
        raise FileNotFoundError(f'Pipeline checkpoint not found: {pipeline_ckpt}')

    print(f'Loading pipeline checkpoint: {pipeline_ckpt}')
    pipeline = load_pipeline(cfg, pipeline_ckpt)

    dm = PhaseVerifyDataModule(
        dataset_name=cfg.dataset.name,
        batch_size=int(cfg.prm_training.batch_size),
        num_workers=int(cfg.training.num_workers),
        max_cycles=int(cfg.cycle.max_cycles),
        n_phase_bins=int(cfg.cycle.n_phase_bins),
    )
    module = PRMTrainerModule(cfg, pipeline)

    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    total = sum(p.numel() for p in module.parameters())
    print(f'PRM trainable params: {trainable/1e6:.2f} M (frozen pipeline: {total/1e6:.2f} M total)')

    if run_name_override is not None:
        run_name = run_name_override
    else:
        run_name = f'{cfg.dataset.name}_prm{run_name_suffix}'
    trainer = build_prm_trainer(cfg, run_name)
    trainer.fit(module, datamodule=dm)


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('dataset', choices=['lung', 'heart'])
    p.add_argument('--pipeline-ckpt', required=True)
    p.add_argument('--seed', type=int, default=None,
                   help='Override training seed (for multi-seed PRM runs)')
    p.add_argument('--run-name', default=None,
                   help='Override default run_name (e.g. icbhi_prm_seed123)')
    args = p.parse_args()
    main(args.dataset, args.pipeline_ckpt,
         seed_override=args.seed, run_name_override=args.run_name)
