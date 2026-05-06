"""SpecAugment-style masking on AST input features.

Applied to the [B, max_time, n_mels] tensor produced by AST's feature_extractor
before the AST forward pass. Masks random time bands and frequency bands by
zeroing them out -- standard ICBHI / Audio-Spec trick.

Usage: from models.encoder, after getting input_values from feature_extractor,
call apply_spec_augment(input_values, training=self.training).
"""

from __future__ import annotations
import torch


def apply_spec_augment(
    spec: torch.Tensor,
    training: bool = True,
    n_time_masks: int = 2,
    max_time_mask: int = 30,        # in time-frames; AST uses ~100 time-frames per second so 30 = 0.3 s
    n_freq_masks: int = 2,
    max_freq_mask: int = 24,        # in mel bins out of 128
    p: float = 0.5,
) -> torch.Tensor:
    """Apply SpecAugment time + frequency masking in-place safe.

    Args
    ----
    spec      : [B, max_time, n_mels]  AST input_values
    training  : if False, return spec unchanged
    n_time_masks, max_time_mask : up to n_time_masks bands of width <= max_time_mask zeroed
    n_freq_masks, max_freq_mask : same for frequency
    p         : probability of applying *any* augmentation per example

    Returns the augmented spec (new tensor; doesn't modify input).
    """
    if not training:
        return spec
    B, T, F = spec.shape
    out = spec.clone()
    for b in range(B):
        if torch.rand(1, device=spec.device).item() > p:
            continue
        # Time masks
        for _ in range(n_time_masks):
            t_size = int(torch.randint(1, max_time_mask + 1, (1,)).item())
            if t_size >= T:
                continue
            t_start = int(torch.randint(0, T - t_size, (1,)).item())
            out[b, t_start:t_start + t_size, :] = 0.0
        # Frequency masks
        for _ in range(n_freq_masks):
            f_size = int(torch.randint(1, max_freq_mask + 1, (1,)).item())
            if f_size >= F:
                continue
            f_start = int(torch.randint(0, F - f_size, (1,)).item())
            out[b, :, f_start:f_start + f_size] = 0.0
    return out


def apply_audio_gain_noise(
    audio: torch.Tensor,
    training: bool = True,
    gain_db_range: float = 3.0,
    noise_snr_db: float = 30.0,
    p: float = 0.5,
) -> torch.Tensor:
    """Random gain (+- gain_db_range) and additive Gaussian noise (~noise_snr_db SNR).

    audio: [B, T] float
    Returns augmented audio.
    """
    if not training:
        return audio
    B = audio.shape[0]
    out = audio.clone()
    for b in range(B):
        if torch.rand(1, device=audio.device).item() > p:
            continue
        # Random gain
        gain_db = (torch.rand(1, device=audio.device).item() * 2 - 1) * gain_db_range
        out[b] = out[b] * (10.0 ** (gain_db / 20.0))
        # Additive noise
        sig_rms = (out[b] ** 2).mean().sqrt().clamp(min=1e-8)
        noise_rms = sig_rms / (10.0 ** (noise_snr_db / 20.0))
        out[b] = out[b] + torch.randn_like(out[b]) * noise_rms
    return out
