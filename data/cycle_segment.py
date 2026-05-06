"""Cycle segmentation for PhaseVerify.

Detects respiratory and cardiac cycles in audio, returning (start_sec, end_sec)
intervals. Used for:
  - Step-1 quality gate (count of detected cycles)
  - Inference on audio without ground-truth annotations
  - PRM perturbation generation (perturb these boundaries to create negatives)

Implementation: envelope + peak picking. This is intentionally simple --
during training we use *ground-truth* cycle boundaries from ICBHI/CirCor
annotations, so the segmenter only needs to be reasonable, not SOTA.

If we want to upgrade later:
  - Heart: port Springer 2016 HSMM (logistic-regression + duration HSMM Viterbi)
  - Lung:  train a CRNN on ICBHI cycle annotations
"""

from __future__ import annotations
from typing import List, Tuple

import numpy as np
import scipy.signal as ss

Cycle = Tuple[float, float]


# -----------------------------------------------------------------------------
# Envelope helpers
# -----------------------------------------------------------------------------

def _hilbert_envelope(audio: np.ndarray) -> np.ndarray:
    """Magnitude of the Hilbert analytic signal."""
    analytic = ss.hilbert(audio)
    return np.abs(analytic).astype(np.float32)


def _smooth(x: np.ndarray, win_samples: int) -> np.ndarray:
    """Centered moving-average smoothing."""
    win_samples = max(int(win_samples), 1)
    if win_samples == 1:
        return x
    kernel = np.ones(win_samples, dtype=np.float32) / win_samples
    return np.convolve(x, kernel, mode='same').astype(np.float32)


# -----------------------------------------------------------------------------
# Breath cycle detection
# -----------------------------------------------------------------------------

def detect_breath_cycles(
    audio: np.ndarray,
    sr: int,
    min_cycle_sec: float = 1.5,
    max_cycle_sec: float = 8.0,
    smooth_ms: int = 200,
    prominence_frac: float = 0.10,
) -> List[Cycle]:
    """Detect respiratory cycles via envelope onset peaks.

    Strategy
    --------
    1. Trim trailing zero-padding so we don't detect onsets in silence.
    2. Smoothed Hilbert envelope (200 ms window).
    3. Smoothed positive derivative -- peaks correspond to inhalation onsets.
    4. Filter peaks by minimum spacing (`min_cycle_sec`) and prominence
       (`prominence_frac` of derivative max).
    5. Each consecutive (peak_i, peak_{i+1}) pair is one breath cycle.

    Returns list of (start_sec, end_sec). Empty list if too few peaks.
    """
    audio = _trim_to_nonzero(audio)
    if len(audio) < 2 * sr:
        return []

    env = _smooth(_hilbert_envelope(audio), int(smooth_ms * sr / 1000))
    deriv = np.diff(env, prepend=env[:1])
    deriv_pos = np.maximum(deriv, 0.0)
    deriv_smooth = _smooth(deriv_pos, int(100 * sr / 1000))

    min_distance = int(min_cycle_sec * sr)
    prominence = max(deriv_smooth.max() * prominence_frac, 1e-9)
    peaks, _ = ss.find_peaks(deriv_smooth, distance=min_distance, prominence=prominence)

    if len(peaks) < 2:
        return []

    cycles: List[Cycle] = []
    for i in range(len(peaks) - 1):
        start = peaks[i] / sr
        end = peaks[i + 1] / sr
        if min_cycle_sec <= end - start <= max_cycle_sec:
            cycles.append((float(start), float(end)))
    return cycles


# -----------------------------------------------------------------------------
# Cardiac cycle detection
# -----------------------------------------------------------------------------

def _bandpass(audio: np.ndarray, sr: int, fmin: float, fmax: float, order: int = 4) -> np.ndarray:
    nyq = sr / 2.0
    sos = ss.butter(order, [fmin / nyq, fmax / nyq], btype='bandpass', output='sos')
    return ss.sosfiltfilt(sos, audio).astype(np.float32)


def _autocorr_period(env: np.ndarray, sr: int, min_hr_bpm: float, max_hr_bpm: float) -> int:
    """Estimate the dominant period in `env` (samples) within an HR range.

    Two efficiency tricks:
      1. Downsample envelope to 200 Hz before autocorrelation (heart-rate band
         is well below 100 Hz, so 200 Hz suffices) -> ~80x speedup at 16 kHz input.
      2. FFT-based autocorrelation via scipy.signal.correlate(method='fft')
         -> O(n log n) instead of O(n^2).
    """
    # Downsample envelope to 200 Hz
    target_env_sr = 200
    if sr > target_env_sr:
        decim = max(int(sr / target_env_sr), 1)
        env_ds = env[::decim]
        sr_ds = sr // decim
    else:
        env_ds = env
        sr_ds = sr

    min_lag = max(int(60.0 / max_hr_bpm * sr_ds), 1)
    max_lag = int(60.0 / min_hr_bpm * sr_ds)
    if len(env_ds) < 2 * max_lag:
        return 0

    e = env_ds - env_ds.mean()
    autocorr = ss.correlate(e, e, mode='full', method='fft')
    autocorr = autocorr[len(autocorr) // 2:]
    period_lag_ds = min_lag + int(np.argmax(autocorr[min_lag:max_lag]))
    # Convert back to original sr units
    return int(period_lag_ds * (sr / sr_ds))


def _trim_to_nonzero(audio: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Trim trailing zero-padding so cycle detection ignores silence."""
    nonzero = np.where(np.abs(audio) > eps)[0]
    if len(nonzero) == 0:
        return audio
    return audio[: nonzero[-1] + 1]


def detect_cardiac_cycles(
    audio: np.ndarray,
    sr: int,
    min_hr_bpm: float = 30.0,
    max_hr_bpm: float = 200.0,
    smooth_ms: int = 20,
    min_distance_frac: float = 0.85,
    prominence_frac: float = 0.15,
) -> List[Cycle]:
    """Detect cardiac cycles via S1-onset peak picking.

    Strategy
    --------
    1. Trim trailing zero-padding so we don't detect peaks in silence.
    2. Bandpass 25-150 Hz to emphasize S1/S2 energy.
    3. Smoothed Hilbert envelope.
    4. Estimate cardiac period via autocorrelation (within HR range).
    5. Pick peaks of the envelope spaced ~0.85 * period apart, with prominence
       at least `prominence_frac` of envelope max (filters out S2 + noise peaks).
    6. Each consecutive (peak_i, peak_{i+1}) pair is one cardiac cycle (S1-to-S1).
    """
    audio = _trim_to_nonzero(audio)
    if len(audio) < 2 * sr:
        return []

    filtered = _bandpass(audio, sr, 25.0, 150.0)
    env = _smooth(_hilbert_envelope(filtered), int(smooth_ms * sr / 1000))

    period_lag = _autocorr_period(env, sr, min_hr_bpm, max_hr_bpm)
    if period_lag == 0:
        return []

    min_distance = max(int(min_distance_frac * period_lag), 1)
    prominence = max(env.max() * prominence_frac, 1e-6)
    peaks, _ = ss.find_peaks(env, distance=min_distance, prominence=prominence)

    if len(peaks) < 2:
        return []

    return [(float(peaks[i] / sr), float(peaks[i + 1] / sr)) for i in range(len(peaks) - 1)]


# -----------------------------------------------------------------------------
# Modality-aware dispatch
# -----------------------------------------------------------------------------

def detect_cycles(audio: np.ndarray, sr: int, modality: str) -> List[Cycle]:
    """Dispatch to the right detector for the modality."""
    if modality == 'lung':
        return detect_breath_cycles(audio, sr)
    if modality == 'heart':
        return detect_cardiac_cycles(audio, sr)
    raise ValueError(f'Unknown modality {modality!r}')


# -----------------------------------------------------------------------------
# PRM Step-2 supervision: boundary IoU
# -----------------------------------------------------------------------------

def boundary_iou(pred: List[Cycle], gt: List[Cycle]) -> float:
    """Mean IoU of predicted cycles vs their best-matching ground-truth cycles.

    For each predicted (ps, pe), find the GT (gs, ge) maximizing
        IoU = max(0, min(pe, ge) - max(ps, gs)) / (max(pe, ge) - min(ps, gs))
    and return the mean. Returns 0.0 if either side is empty.

    Used as the programmatic step-2 quality signal for PRM training.
    """
    if not pred or not gt:
        return 0.0
    ious: List[float] = []
    for ps, pe in pred:
        best = 0.0
        for gs, ge in gt:
            inter = max(0.0, min(pe, ge) - max(ps, gs))
            union = max(pe, ge) - min(ps, gs)
            if union > 0:
                iou = inter / union
                if iou > best:
                    best = iou
        ious.append(best)
    return float(np.mean(ious))


def cycles_match_count(pred: List[Cycle], gt: List[Cycle], iou_threshold: float = 0.5) -> int:
    """Number of predicted cycles whose best-IoU vs GT exceeds threshold."""
    if not pred or not gt:
        return 0
    n_match = 0
    for ps, pe in pred:
        for gs, ge in gt:
            inter = max(0.0, min(pe, ge) - max(ps, gs))
            union = max(pe, ge) - min(ps, gs)
            if union > 0 and (inter / union) > iou_threshold:
                n_match += 1
                break
    return n_match


if __name__ == '__main__':
    """Smoke test on one ICBHI and one CirCor recording."""
    import sys
    if len(sys.argv) < 3:
        print('Usage: python -m data.cycle_segment <wav_path> <modality:lung|heart>')
        sys.exit(1)

    from data.preprocess import preprocess_modality
    p = preprocess_modality(sys.argv[1], modality=sys.argv[2])
    cycles = detect_cycles(p.audio, p.sr, modality=sys.argv[2])
    print(f'File:       {sys.argv[1]}')
    print(f'Modality:   {sys.argv[2]}')
    print(f'SNR:        {p.snr_db:.1f} dB')
    print(f'Detected:   {len(cycles)} cycles')
    if cycles:
        durs = [e - s for s, e in cycles]
        print(f'Duration:   min={min(durs):.2f}s  max={max(durs):.2f}s  mean={np.mean(durs):.2f}s')
        print(f'First 5:    {[(round(s,2), round(e,2)) for s, e in cycles[:5]]}')
