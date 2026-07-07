"""
csi_filter.py
Signal preprocessing for raw CSI matrices.

Stages (applied in order):
  1. Phase sanitization   — remove hardware clock phase offset across subcarriers
  2. Hampel filter        — remove impulse noise (spike frames) per subcarrier
  3. Lowpass filter       — remove high-frequency noise above motion bandwidth
  4. Amplitude normalization — unit-norm per window for model stability

Reference pipeline follows DensePose-from-WiFi and CSIKit conventions.
"""

import numpy as np
from scipy import signal
from scipy.signal import butter, sosfiltfilt
from dataclasses import dataclass
from typing import List
import logging

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Phase sanitization
# ---------------------------------------------------------------------------

def sanitize_phase(csi: np.ndarray) -> np.ndarray:
    """
    Remove linear phase drift caused by hardware clock offset between
    transmitter and receiver.

    Each received CSI vector has an unknown phase offset φ_0 and slope
    due to timing synchronization error:
        H_raw[k] = H_true[k] * exp(j * (2π * k * Δt/N + φ_0))

    We fit and subtract the linear component across subcarriers.

    Args:
        csi: Complex array of shape [n_subcarriers] or [n_streams, n_subcarriers]

    Returns:
        Phase-sanitized complex array (same shape)
    """
    squeeze = csi.ndim == 1
    if squeeze:
        csi = csi[np.newaxis, :]   # [1, n_sub]

    n_streams, n_sub = csi.shape
    out = np.empty_like(csi)
    subcarrier_idx = np.arange(n_sub)

    for s in range(n_streams):
        phase = np.unwrap(np.angle(csi[s]))
        # Fit a line: phase = a * k + b
        coeffs = np.polyfit(subcarrier_idx, phase, 1)
        linear_trend = np.polyval(coeffs, subcarrier_idx)
        corrected_phase = phase - linear_trend
        out[s] = np.abs(csi[s]) * np.exp(1j * corrected_phase)

    return out[0] if squeeze else out


# ---------------------------------------------------------------------------
# Hampel filter (impulse noise removal)
# ---------------------------------------------------------------------------

def hampel_filter_frame(series: np.ndarray, window: int = 5, sigma: float = 3.0) -> np.ndarray:
    """
    Apply Hampel identifier to a 1D real series.
    Replaces outliers (spikes > sigma * MAD from local median) with the median.

    Args:
        series: 1D float array (amplitude or phase time series per subcarrier)
        window: half-width of sliding window (total width = 2*window+1)
        sigma:  outlier threshold in units of median absolute deviation

    Returns:
        Cleaned 1D array (same shape)
    """
    n = len(series)
    out = series.copy()
    k = 1.4826  # scale factor: MAD -> std for Gaussian

    for i in range(n):
        lo = max(0, i - window)
        hi = min(n, i + window + 1)
        neighborhood = series[lo:hi]
        med = np.median(neighborhood)
        mad = k * np.median(np.abs(neighborhood - med))
        # Note: when MAD == 0 (constant neighborhood) any deviation from the
        # median is an impulse — matches MATLAB hampel() behavior.
        if np.abs(series[i] - med) > sigma * mad:
            out[i] = med

    return out


def hampel_filter_csi(csi_window: np.ndarray, window: int = 5, sigma: float = 3.0) -> np.ndarray:
    """
    Apply Hampel filter across the time axis for each subcarrier independently.

    Args:
        csi_window: Complex array of shape [n_streams, n_subcarriers, n_frames]
        window: Hampel window half-width in frames
        sigma: outlier threshold

    Returns:
        Filtered array (same shape)
    """
    n_streams, n_sub, n_frames = csi_window.shape
    out = np.empty_like(csi_window)

    for s in range(n_streams):
        for k in range(n_sub):
            amp = np.abs(csi_window[s, k, :])
            clean_amp = hampel_filter_frame(amp, window, sigma)
            phase = np.angle(csi_window[s, k, :])
            out[s, k, :] = clean_amp * np.exp(1j * phase)

    return out


# ---------------------------------------------------------------------------
# Lowpass filter
# ---------------------------------------------------------------------------

def butter_lowpass(cutoff_hz: float, sample_rate_hz: float, order: int = 4) -> np.ndarray:
    """Design a Butterworth lowpass filter, return SOS coefficients."""
    nyq = sample_rate_hz / 2.0
    normal_cutoff = cutoff_hz / nyq
    sos = butter(order, normal_cutoff, btype="low", analog=False, output="sos")
    return sos


def lowpass_filter_csi(csi_window: np.ndarray, cutoff_hz: float, sample_rate_hz: float) -> np.ndarray:
    """
    Apply lowpass filter along the time axis for each subcarrier.
    Filters amplitude only (phase is already sanitized).

    Args:
        csi_window: Complex array [n_streams, n_subcarriers, n_frames]
        cutoff_hz: lowpass cutoff frequency
        sample_rate_hz: CSI packet rate (e.g. 1000.0)

    Returns:
        Filtered array (same shape)
    """
    sos = butter_lowpass(cutoff_hz, sample_rate_hz)
    n_streams, n_sub, n_frames = csi_window.shape
    out = np.empty_like(csi_window)

    for s in range(n_streams):
        for k in range(n_sub):
            amp = np.abs(csi_window[s, k, :])
            filtered_amp = sosfiltfilt(sos, amp)
            phase = np.angle(csi_window[s, k, :])
            out[s, k, :] = np.clip(filtered_amp, 0, None) * np.exp(1j * phase)

    return out


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------

def normalize_amplitude(csi_window: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """
    Normalize CSI amplitude to zero-mean, unit-variance per stream.
    Makes inference robust to varying transmit power levels.

    Args:
        csi_window: Complex array [n_streams, n_subcarriers, n_frames]

    Returns:
        Normalized array (same shape)
    """
    out = np.empty_like(csi_window)
    n_streams = csi_window.shape[0]

    for s in range(n_streams):
        amp = np.abs(csi_window[s])
        mean = amp.mean()
        std = amp.std()
        scale = std if std > eps else eps
        # Standardize amplitude (zero-mean, unit-variance), keep phase.
        norm_amp = (amp - mean) / scale
        out[s] = norm_amp * np.exp(1j * np.angle(csi_window[s]))

    return out


# ---------------------------------------------------------------------------
# Full preprocessing pipeline
# ---------------------------------------------------------------------------

@dataclass
class PreprocessConfig:
    phase_sanitize: bool = True
    hampel_window: int = 5
    hampel_threshold: float = 3.0
    lowpass_cutoff: float = 50.0
    sample_rate: float = 1000.0
    normalize: bool = True


def preprocess_window(csi_window: np.ndarray, cfg: PreprocessConfig) -> np.ndarray:
    """
    Full preprocessing pipeline for one CSI window.

    Args:
        csi_window: Complex array [n_streams, n_subcarriers, n_frames]
        cfg: PreprocessConfig

    Returns:
        Preprocessed array (same shape), ready for CNN encoder input.
    """
    n_streams, n_sub, n_frames = csi_window.shape
    logger.debug("Preprocessing window: streams=%d sub=%d frames=%d", n_streams, n_sub, n_frames)

    if cfg.phase_sanitize:
        # Sanitize per-frame, per-stream
        for t in range(n_frames):
            csi_window[:, :, t] = sanitize_phase(csi_window[:, :, t])

    if cfg.hampel_window > 0:
        csi_window = hampel_filter_csi(csi_window, cfg.hampel_window, cfg.hampel_threshold)

    if cfg.lowpass_cutoff > 0:
        csi_window = lowpass_filter_csi(csi_window, cfg.lowpass_cutoff, cfg.sample_rate)

    if cfg.normalize:
        csi_window = normalize_amplitude(csi_window)

    return csi_window


def csi_to_amplitude_matrix(csi_window: np.ndarray) -> np.ndarray:
    """
    Convert complex CSI window to real amplitude heatmap.
    Output shape: [n_streams, n_subcarriers, n_frames] float32.
    Useful for visualization and simple ML models.
    """
    return np.abs(csi_window).astype(np.float32)
