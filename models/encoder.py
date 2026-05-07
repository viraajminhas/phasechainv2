"""AST encoder wrapper for PhaseVerify.

Wraps HuggingFace `ASTModel` (Audio Spectrogram Transformer) with:
  - Long-audio support: splits audio >10.24 s into multiple AST-native windows
    and concatenates the features back along the time axis.
  - Frozen mode for feature extraction (no_grad inside forward).
  - Time-only frame features: AST emits a 2D patch grid (freq x time);
    we mean-pool across the freq dimension to get pure time-axis frames.
  - Custom in-house LoRA on attention query/value (no peft dependency).
  - SpecAugment hook on input mel features.
  - pool_frames_to_cycles helper used by CycleAggregator to aggregate
    frame features into per-cycle features given cycle boundaries.

AST native config (microsoft/ast-finetuned-audioset-10-10-0.4593):
  Sample rate    : 16 kHz
  Window         : 10.24 s = 1024 mel time-steps at 100 Hz
  Mel bins       : 128
  Patch          : 16 x 16 with stride 10 (freq, time)
  Patches/window : 12 freq x 101 time = 1212  (+2 special tokens at the front)
  After freq-pool: 101 time-frames / 10.24 s ~= 9.86 Hz frame rate
"""

from __future__ import annotations
import math
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import ASTModel, AutoFeatureExtractor


class LoRALinear(nn.Module):
    """In-house LoRA adapter for an `nn.Linear`. Frozen base + trainable rank-r delta.

    delta_W = B @ A   where A is [r, in_features] and B is [out_features, r]
    output = base(x) + scaling * (dropout(x) @ A.T) @ B.T
    """

    def __init__(self, base_linear: nn.Linear, r: int = 8, alpha: int = 16, dropout: float = 0.0):
        super().__init__()
        self.base = base_linear
        for p in self.base.parameters():
            p.requires_grad = False
        in_features = base_linear.in_features
        out_features = base_linear.out_features
        # Kaiming-style init for A; B starts at zero so initial delta = 0
        self.lora_A = nn.Parameter(torch.randn(r, in_features) / math.sqrt(in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, r))
        self.scaling = alpha / r
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        lora_out = self.dropout(x) @ self.lora_A.T
        lora_out = lora_out @ self.lora_B.T
        return base_out + self.scaling * lora_out


def apply_lora_to_ast(ast_model: nn.Module, r: int, alpha: int, dropout: float) -> int:
    """Replace query and value projections in each AST attention layer with LoRA wraps.

    Returns the number of LoRA parameter tensors added (sanity check).
    """
    n_replaced = 0
    # ASTModel.encoder.layer is a ModuleList of ASTLayer
    # Each ASTLayer has .attention which has .attention containing query/key/value/output Linear projections.
    for layer in ast_model.encoder.layer:
        attn = layer.attention.attention
        # Wrap query and value (standard LoRA target)
        attn.query = LoRALinear(attn.query, r=r, alpha=alpha, dropout=dropout)
        attn.value = LoRALinear(attn.value, r=r, alpha=alpha, dropout=dropout)
        n_replaced += 2
    return n_replaced


class ASTEncoder(nn.Module):
    NATIVE_SR = 16000
    NATIVE_WINDOW_SEC = 10.24

    def __init__(
        self,
        hf_id: str,
        cache_dir: Optional[str] = None,
        freeze: bool = True,
        lora_r: int = 0,                         # 0 = no LoRA
        lora_alpha: int = 16,
        lora_dropout: float = 0.05,
        use_spec_augment: bool = False,
        use_lung_adapter: bool = False,           # Wave 2
        lung_adapter_dim: int = 16,
        lung_res_ratio: float = 0.15,
        backbone_pth: Optional[str] = None,       # NEW: path to a pretrained .pth to overlay
    ):
        super().__init__()
        self.feature_extractor = AutoFeatureExtractor.from_pretrained(hf_id, cache_dir=cache_dir)
        self.model = ASTModel.from_pretrained(hf_id, cache_dir=cache_dir)
        cfg = self.model.config

        self.d_model = int(cfg.hidden_size)
        self.window_samples = int(self.NATIVE_WINDOW_SEC * self.NATIVE_SR)
        self.n_freq_patches = (cfg.num_mel_bins - cfg.patch_size) // cfg.frequency_stride + 1
        self.n_time_patches = (cfg.max_length - cfg.patch_size) // cfg.time_stride + 1
        # Time frame rate after our freq-pooling.
        self.frames_per_sec = self.n_time_patches / self.NATIVE_WINDOW_SEC

        self.use_spec_augment = bool(use_spec_augment)

        # Optionally overlay a pretrained backbone (e.g. Atakanisik/ICBHI-AST-SAM).
        # Done BEFORE LoRA / freezing so the new weights aren't overridden.
        if backbone_pth:
            self._load_backbone_overlay(backbone_pth)

        if use_lung_adapter:
            # LungAdapter mode: AttentionAdapter + ResAdapter per layer
            from models.lung_adapter import apply_lung_adapter_to_ast
            n_patched, n_trainable = apply_lung_adapter_to_ast(
                self.model,
                attn_adapter_dim=int(lung_adapter_dim),
                res_adapter_ratio=float(lung_res_ratio),
            )
            print(f'[LungAdapter] patched {n_patched} layers; '
                  f'{n_trainable/1e6:.2f}M trainable encoder params '
                  f'(attn_dim={lung_adapter_dim}, res_ratio={lung_res_ratio})')
            self.model.eval()
        elif lora_r > 0:
            # In-house LoRA: freeze base, then wrap query/value projections.
            # Avoids peft + torchao dependency hell on Colab.
            for p in self.model.parameters():
                p.requires_grad = False
            n_replaced = apply_lora_to_ast(
                self.model, r=int(lora_r), alpha=int(lora_alpha), dropout=float(lora_dropout),
            )
            n_lora_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            print(f'[LoRA] wrapped {n_replaced} attention projections; '
                  f'{n_lora_params/1e3:.1f}K trainable encoder params')
            self.model.eval()
        elif freeze:
            self.freeze()

    def freeze(self):
        for p in self.parameters():
            p.requires_grad = False
        self.model.eval()

    @property
    def is_frozen(self) -> bool:
        return not any(p.requires_grad for p in self.parameters())

    def _load_backbone_overlay(self, ckpt_path: str):
        """Load AST encoder weights from a pretrained .pth (e.g. ICBHI-AST-SAM).

        The checkpoint may have a classifier head we don't need; we strip those
        keys and load the rest with strict=False so HF AST's expected keys
        get filled and any extras are ignored.

        Tries multiple key prefixes since different repos save with slightly
        different naming.
        """
        if not os.path.isfile(ckpt_path):
            raise FileNotFoundError(f'Backbone checkpoint not found: {ckpt_path}')
        state = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        if isinstance(state, dict):
            for key in ('state_dict', 'model', 'model_state_dict'):
                if key in state and isinstance(state[key], dict):
                    state = state[key]
                    break

        # Try a few key remappings -- different repos prefix differently
        candidates = [state]
        if any(k.startswith('module.') for k in state.keys()):
            candidates.append({k[len('module.'):]: v for k, v in state.items()
                               if k.startswith('module.')})
        if any(k.startswith('encoder.') for k in state.keys()):
            candidates.append({k[len('encoder.'):]: v for k, v in state.items()
                               if k.startswith('encoder.')})

        best_loaded = -1
        best_state = None
        for c in candidates:
            # Drop classifier head keys
            filtered = {k: v for k, v in c.items()
                        if not k.startswith('classifier.') and not k.startswith('head.')}
            try:
                missing, unexpected = self.model.load_state_dict(filtered, strict=False)
                n_loaded = len(filtered) - len(unexpected)
                if n_loaded > best_loaded:
                    best_loaded = n_loaded
                    best_state = filtered
            except Exception as e:
                continue

        if best_state is None:
            raise RuntimeError(f'Could not load any state_dict variant from {ckpt_path}')

        # Apply the best variant
        missing, unexpected = self.model.load_state_dict(best_state, strict=False)
        print(f'[backbone] Overlaid {len(best_state) - len(unexpected)} keys from {ckpt_path}')
        if missing:
            print(f'  {len(missing)} missing keys (expected for classifier-only ckpts), '
                  f'first 3: {list(missing)[:3]}')
        if unexpected:
            print(f'  {len(unexpected)} unexpected keys, first 3: {list(unexpected)[:3]}')

    def _extract(self, windows: torch.Tensor) -> torch.Tensor:
        """[N, window_samples] -> [N, n_time_patches, D] (freq-pooled)."""
        audio_list = [w.detach().cpu().numpy().astype(np.float32) for w in windows]
        inputs = self.feature_extractor(
            audio_list,
            sampling_rate=self.NATIVE_SR,
            return_tensors='pt',
        )
        input_values = inputs['input_values'].to(windows.device)

        # Optional SpecAugment on input mel features (only during training)
        if self.use_spec_augment and self.training:
            from models.augmentations import apply_spec_augment
            input_values = apply_spec_augment(input_values, training=True)

        outputs = self.model(input_values=input_values)
        feats = outputs.last_hidden_state[:, 2:, :]   # strip CLS + distillation tokens
        # [N, n_freq*n_time, D] -> [N, n_freq, n_time, D] -> mean over freq -> [N, n_time, D]
        feats = feats.view(-1, self.n_freq_patches, self.n_time_patches, self.d_model)
        feats = feats.mean(dim=1)
        return feats

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        """audio: [B, T_samples] float32 @ 16 kHz -> features [B, T_frames, D].

        T_frames = n_windows * n_time_patches  where n_windows = ceil(T / 163840).
        For 20 s audio: 2 windows -> 202 frames at ~9.86 Hz.
        For 30 s audio: 3 windows -> 303 frames.
        """
        B, T = audio.shape
        n_windows = max(1, (T + self.window_samples - 1) // self.window_samples)
        pad_to = n_windows * self.window_samples
        if pad_to > T:
            audio = F.pad(audio, (0, pad_to - T), value=0.0)

        windows = audio.view(B, n_windows, self.window_samples).reshape(
            B * n_windows, self.window_samples
        )

        if self.is_frozen:
            with torch.no_grad():
                feats = self._extract(windows)
        else:
            feats = self._extract(windows)

        feats = feats.view(B, n_windows, self.n_time_patches, self.d_model)
        feats = feats.view(B, n_windows * self.n_time_patches, self.d_model)
        return feats

    def forward_with_cls(
        self,
        audio: torch.Tensor,
        return_input_values: bool = False,
    ):
        """Variant that also returns the AST CLS-token embedding (per audio sample).

        Used by Patch-Mix CL: we need both freq-pooled time features (for the
        cycle aggregator) AND the per-window CLS embedding (for the contrastive
        head). Returns (frame_features [B, T_frames, D], cls [B, D],
        optionally input_values [B*n_windows, time_steps, n_mels]).

        For multi-window audio, we average CLS across windows.
        """
        B, T = audio.shape
        n_windows = max(1, (T + self.window_samples - 1) // self.window_samples)
        pad_to = n_windows * self.window_samples
        if pad_to > T:
            audio = F.pad(audio, (0, pad_to - T), value=0.0)

        windows = audio.view(B, n_windows, self.window_samples).reshape(
            B * n_windows, self.window_samples
        )

        # Replicate the inner _extract logic but also keep CLS token
        audio_list = [w.detach().cpu().numpy().astype(np.float32) for w in windows]
        inputs = self.feature_extractor(
            audio_list, sampling_rate=self.NATIVE_SR, return_tensors='pt',
        )
        input_values = inputs['input_values'].to(windows.device)

        if self.use_spec_augment and self.training:
            from models.augmentations import apply_spec_augment
            input_values = apply_spec_augment(input_values, training=True)

        if self.is_frozen:
            with torch.no_grad():
                outputs = self.model(input_values=input_values)
        else:
            outputs = self.model(input_values=input_values)

        cls = outputs.last_hidden_state[:, 0, :]                 # [B*n_windows, D]
        feats = outputs.last_hidden_state[:, 2:, :]               # strip CLS+dist
        feats = feats.view(-1, self.n_freq_patches, self.n_time_patches, self.d_model)
        feats = feats.mean(dim=1)                                 # [B*n_windows, n_time, D]

        # Average CLS across windows of the same sample
        cls = cls.view(B, n_windows, self.d_model).mean(dim=1)    # [B, D]
        feats = feats.view(B, n_windows, self.n_time_patches, self.d_model)
        feats = feats.view(B, n_windows * self.n_time_patches, self.d_model)

        if return_input_values:
            # Reshape input_values back to [B, n_windows, time, mel]
            input_values_b = input_values.view(B, n_windows, *input_values.shape[1:])
            return feats, cls, input_values_b
        return feats, cls

    def encode_input_values(self, input_values: torch.Tensor):
        """Run AST given pre-computed (possibly Patch-Mixed) input_values.

        Args
        ----
        input_values : [B, n_windows, time_steps, n_mels]  or [B*n_windows, time_steps, n_mels]

        Returns (frame_features [B, T_frames, D], cls [B, D]).
        """
        if input_values.dim() == 4:
            B, n_windows, T_step, F_mel = input_values.shape
            iv = input_values.reshape(B * n_windows, T_step, F_mel)
        else:
            B_n, T_step, F_mel = input_values.shape
            n_windows = 1
            B = B_n
            iv = input_values

        if self.is_frozen:
            with torch.no_grad():
                outputs = self.model(input_values=iv)
        else:
            outputs = self.model(input_values=iv)

        cls = outputs.last_hidden_state[:, 0, :]
        feats = outputs.last_hidden_state[:, 2:, :]
        feats = feats.view(-1, self.n_freq_patches, self.n_time_patches, self.d_model)
        feats = feats.mean(dim=1)

        cls = cls.view(B, n_windows, self.d_model).mean(dim=1)
        feats = feats.view(B, n_windows, self.n_time_patches, self.d_model)
        feats = feats.view(B, n_windows * self.n_time_patches, self.d_model)
        return feats, cls


def pool_frames_to_cycles(
    frame_features: torch.Tensor,
    cycle_starts_sec: torch.Tensor,
    cycle_ends_sec: torch.Tensor,
    cycle_mask: torch.Tensor,
    frames_per_sec: float,
) -> torch.Tensor:
    """Mean-pool frame features within each cycle's [start_sec, end_sec] window.

    Args
    ----
    frame_features    : [B, T, D]
    cycle_starts_sec  : [B, max_cycles]    (-1.0 padding ignored via mask)
    cycle_ends_sec    : [B, max_cycles]
    cycle_mask        : [B, max_cycles] bool (True = valid cycle)
    frames_per_sec    : float, frame rate of frame_features

    Returns
    -------
    cycle_features : [B, max_cycles, D]
    """
    B, T, D = frame_features.shape
    max_cycles = cycle_starts_sec.shape[1]
    cycle_features = torch.zeros(
        B, max_cycles, D,
        device=frame_features.device, dtype=frame_features.dtype,
    )

    starts_frames = (cycle_starts_sec * frames_per_sec).clamp(min=0, max=T - 1).long()
    ends_frames = (cycle_ends_sec * frames_per_sec).clamp(min=1, max=T).long()

    for b in range(B):
        for c in range(max_cycles):
            if not bool(cycle_mask[b, c]):
                continue
            sf = int(starts_frames[b, c])
            ef = int(ends_frames[b, c])
            if ef <= sf:
                continue
            cycle_features[b, c] = frame_features[b, sf:ef].mean(dim=0)

    return cycle_features


if __name__ == '__main__':
    """Smoke test: encode a dummy 20-second clip + verify cycle pooling shape."""
    import os
    cache_dir = os.path.abspath('checkpoints/encoder_cache')
    os.environ['HF_HOME'] = cache_dir

    encoder = ASTEncoder('MIT/ast-finetuned-audioset-10-10-0.4593', cache_dir=cache_dir, freeze=True)
    print(f'AST loaded: d_model={encoder.d_model}, frames_per_sec={encoder.frames_per_sec:.2f}')
    print(f'  n_freq_patches={encoder.n_freq_patches}, n_time_patches={encoder.n_time_patches}')

    if torch.cuda.is_available():
        encoder.cuda()
        device = 'cuda'
    else:
        device = 'cpu'

    # 20s audio at 16 kHz, batch of 2
    audio = torch.randn(2, 20 * 16000, device=device) * 0.1
    feats = encoder(audio)
    print(f'\nAudio shape:    {tuple(audio.shape)}')
    print(f'Features shape: {tuple(feats.shape)}  (expect [2, 202, 768])')

    # Cycle pooling test: 3 cycles in each batch element
    starts = torch.tensor([[2.0, 5.0, 8.0, -1.0],
                           [1.0, 4.0, 7.0, -1.0]], device=device)
    ends = torch.tensor([[5.0, 8.0, 11.0, -1.0],
                         [4.0, 7.0, 10.0, -1.0]], device=device)
    mask = torch.tensor([[True, True, True, False],
                         [True, True, True, False]], device=device)

    cycle_feats = pool_frames_to_cycles(
        feats, starts, ends, mask, frames_per_sec=encoder.frames_per_sec
    )
    print(f'Cycle features: {tuple(cycle_feats.shape)}  (expect [2, 4, 768])')
    print(f'  Padded cycle norm: {cycle_feats[0, 3].norm().item():.4f}  (should be 0)')
    print(f'  Valid cycle norm:  {cycle_feats[0, 0].norm().item():.4f}  (should be > 0)')
