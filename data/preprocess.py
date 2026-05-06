"""Audio preprocessing for PhaseVerify.

Standardizes input across ICBHI, CirCor, SPRSound, etc:
    1. Load (any native sample rate)
    2. Resample to target_sr (16 kHz for AST encoder)
    3. Bandpass filter (modality-specific corners)
    4. RMS normalize
    5. Pad / trim to a fixed length
    6. Estimate SNR for the quality gate (Step 1 of the PhaseChain)

CLI demo (run from project root):
    python -m data.preprocess data_raw/icbhi/ICBHI_final_database/101_1b1_Al_sc_Meditron.wav lung
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import librosa
import soundfile as sf
from scipy.signal import butter, sosfiltfilt


MODALITY_BANDPASS = {
    'lung':  (100.0, 2000.0),   # respiratory sounds; crackles up to ~2 kHz
    'heart': (25.0,   800.0),   # S1/S2 fundamentals 25-150 Hz; murmur energy up to ~800
}


@dataclass
class PreprocessedAudio:
    """Output of preprocess()."""
    audio: np.ndarray              # float32 mono, length = int(target_sr * target_length_sec)
    sr: int                        # target sample rate
    snr_db: float                  # estimated SNR (for quality gate)
    original_sr: int
    original_duration_sec: float
    n_clipped_samples: int         # samples discarded by trim (0 if padded or exact)


def load_audio(path: str, target_sr: int = 16000) -> Tuple[np.ndarray, int]:
    """Load + resample to target_sr. Returns (audio_float32_mono, original_sr)."""
    info = sf.info(path)
    original_sr = info.samplerate
    audio, _ = librosa.load(path, sr=target_sr, mono=True)
    return audio.astype(np.float32), int(original_sr)


def bandpass(audio: np.ndarray, sr: int, fmin: float, fmax: float, order: int = 4) -> np.ndarray:
    """Zero-phase Butterworth bandpass (preserves cycle timing)."""
    nyq = sr / 2.0
    fmin_n = max(fmin / nyq, 1e-3)
    fmax_n = min(fmax / nyq, 1 - 1e-3)
    sos = butter(order, [fmin_n, fmax_n], btype='bandpass', output='sos')
    return sosfiltfilt(sos, audio).astype(np.float32)


def normalize_rms(audio: np.ndarray, target_db: float = -20.0, eps: float = 1e-8) -> np.ndarray:
    """Scale so audio RMS equals target dBFS. -20 dBFS leaves headroom against clipping."""
    rms = float(np.sqrt(np.mean(audio ** 2) + eps))
    target_rms = 10.0 ** (target_db / 20.0)
    gain = target_rms / max(rms, eps)
    return (audio * gain).astype(np.float32)


def pad_or_trim(audio: np.ndarray, target_length: int) -> Tuple[np.ndarray, int]:
    """Right-pad with zeros, or right-trim. Returns (audio, n_clipped)."""
    n = len(audio)
    if n == target_length:
        return audio, 0
    if n < target_length:
        pad = np.zeros(target_length - n, dtype=audio.dtype)
        return np.concatenate([audio, pad]), 0
    return audio[:target_length], n - target_length


def estimate_snr_db(audio: np.ndarray, sr: int, frame_ms: int = 20) -> float:
    """Coarse SNR via signal-vs-noise-floor energy ratio.

    Splits the audio into 20 ms frames, computes per-frame energy, drops zero-energy
    frames (zero-padding), then treats:
      - noise floor = median energy of the bottom 10% of remaining frames
      - signal     = median energy of the top 50%
    Returns 10 * log10(signal / noise) in dB.

    Used by the Step-1 quality gate of PhaseChain.
    """
    frame_len = max(int(frame_ms * sr / 1000), 1)
    n_frames = len(audio) // frame_len
    if n_frames < 4:
        return 0.0
    frames = audio[: n_frames * frame_len].reshape(n_frames, frame_len)
    energies = (frames ** 2).mean(axis=1)

    # Drop zero-energy frames (pure-silence padding) so they don't anchor the noise floor.
    energies = energies[energies > 1e-12]
    if len(energies) < 4:
        return 0.0

    sorted_e = np.sort(energies)
    noise_floor = float(np.median(sorted_e[: max(int(0.1 * len(sorted_e)), 1)]))
    signal_power = float(np.median(sorted_e[int(0.5 * len(sorted_e)):]))
    if noise_floor <= 0 or signal_power <= 0:
        return 0.0
    return float(10.0 * np.log10(signal_power / noise_floor))


def preprocess(
    path: str,
    target_sr: int = 16000,
    bandpass_fmin: Optional[float] = None,
    bandpass_fmax: Optional[float] = None,
    target_length_sec: float = 30.0,
    rms_target_db: float = -20.0,
) -> PreprocessedAudio:
    """End-to-end preprocessing: load -> resample -> bandpass -> normalize -> SNR -> pad/trim."""
    audio, original_sr = load_audio(path, target_sr=target_sr)
    original_duration_sec = float(len(audio) / target_sr)

    if bandpass_fmin is not None and bandpass_fmax is not None:
        audio = bandpass(audio, target_sr, bandpass_fmin, bandpass_fmax)

    audio = normalize_rms(audio, target_db=rms_target_db)

    # SNR computed BEFORE padding so silent zero-padding doesn't tank the noise-floor estimate.
    snr_db = estimate_snr_db(audio, sr=target_sr)

    target_length = int(target_length_sec * target_sr)
    audio, n_clipped = pad_or_trim(audio, target_length)

    return PreprocessedAudio(
        audio=audio,
        sr=target_sr,
        snr_db=snr_db,
        original_sr=original_sr,
        original_duration_sec=original_duration_sec,
        n_clipped_samples=n_clipped,
    )


def preprocess_modality(
    path: str,
    modality: str,
    target_sr: int = 16000,
    target_length_sec: float = 30.0,
    rms_target_db: float = -20.0,
) -> PreprocessedAudio:
    """preprocess() with bandpass corners chosen by modality ('lung' or 'heart')."""
    if modality not in MODALITY_BANDPASS:
        raise ValueError(f"Unknown modality {modality!r}; expected one of {list(MODALITY_BANDPASS)}")
    fmin, fmax = MODALITY_BANDPASS[modality]
    return preprocess(
        path,
        target_sr=target_sr,
        bandpass_fmin=fmin,
        bandpass_fmax=fmax,
        target_length_sec=target_length_sec,
        rms_target_db=rms_target_db,
    )


if __name__ == '__main__':
    import sys
    if len(sys.argv) < 3:
        print('Usage: python -m data.preprocess <wav_path> <modality:lung|heart>')
        sys.exit(1)
    p = preprocess_modality(sys.argv[1], modality=sys.argv[2])
    rms = float(np.sqrt(np.mean(p.audio ** 2)))
    print(f'File:        {sys.argv[1]}')
    print(f'Modality:    {sys.argv[2]}')
    print(f'Original:    {p.original_sr} Hz, {p.original_duration_sec:.2f}s')
    print(f'Output:      {p.sr} Hz, {len(p.audio)/p.sr:.2f}s, dtype={p.audio.dtype}')
    print(f'SNR:         {p.snr_db:.1f} dB')
    print(f'RMS:         {rms:.4f}  (target -20 dBFS = 0.1)')
    print(f'Range:       [{p.audio.min():.4f}, {p.audio.max():.4f}]')
    print(f'Clipped:     {p.n_clipped_samples} samples')
