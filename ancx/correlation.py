"""Cross-correlation utilities for the ANCX pipeline.

The core workflow is:

1. Whiten each sensor recording in the frequency domain (optional but
   recommended for broadband ambient noise).
2. Compute the normalised cross-correlation of each sensor pair per
   time window.
3. Stack multiple windows (linear or phase-weighted) to boost the
   coherent signal-to-noise ratio.
4. Pick the peak lag from the stacked trace to obtain a travel-time /
   clock-offset estimate.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.signal import correlate, correlation_lags


# ---------------------------------------------------------------------------
# Spectral whitening
# ---------------------------------------------------------------------------

def spectral_whiten(
    data: np.ndarray,
    *,
    water_level: float = 1e-10,
) -> np.ndarray:
    """Apply spectral whitening (one-bit normalisation in frequency domain).

    Parameters
    ----------
    data:
        1-D real-valued time series.
    water_level:
        Small positive value added to the spectral amplitude before
        dividing, to avoid division by zero.

    Returns
    -------
    numpy.ndarray
        Whitened time series (same length as *data*).
    """
    spectrum = np.fft.rfft(data)
    amplitude = np.abs(spectrum)
    spectrum /= amplitude + water_level
    return np.fft.irfft(spectrum, n=len(data))


# ---------------------------------------------------------------------------
# Single-window cross-correlation
# ---------------------------------------------------------------------------

def cross_correlate(
    signal_a: np.ndarray,
    signal_b: np.ndarray,
    sampling_rate: float,
    *,
    max_lag: float | None = None,
    whiten: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the normalised cross-correlation of two same-length signals.

    Parameters
    ----------
    signal_a, signal_b:
        1-D arrays of the same length sampled at *sampling_rate*.
    sampling_rate:
        Samples per second.
    max_lag:
        If given, only lags within ``[-max_lag, max_lag]`` seconds are
        returned.
    whiten:
        Whether to spectrally whiten both signals before correlating.

    Returns
    -------
    lags : numpy.ndarray
        Lag axis in seconds.
    correlation : numpy.ndarray
        Normalised cross-correlation values.
    """
    signal_a = np.asarray(signal_a, dtype=float)
    signal_b = np.asarray(signal_b, dtype=float)
    if signal_a.shape != signal_b.shape:
        raise ValueError("signal_a and signal_b must have the same shape")

    if whiten:
        signal_a = spectral_whiten(signal_a)
        signal_b = spectral_whiten(signal_b)

    # Normalise to unit RMS so that the correlation peak is in [-1, 1]
    def _rms(x: np.ndarray) -> float:
        return float(np.sqrt(np.mean(x ** 2))) or 1.0

    signal_a = signal_a / _rms(signal_a)
    signal_b = signal_b / _rms(signal_b)

    cc = correlate(signal_a, signal_b, mode="full")
    lags_samples = correlation_lags(len(signal_a), len(signal_b), mode="full")
    lags = lags_samples / sampling_rate

    if max_lag is not None:
        mask = np.abs(lags) <= max_lag
        lags = lags[mask]
        cc = cc[mask]

    # Normalise so that the zero-lag autocorrelation equals 1
    norm = float(len(signal_a))
    cc = cc / norm

    return lags, cc


# ---------------------------------------------------------------------------
# Stacking
# ---------------------------------------------------------------------------

def linear_stack(correlations: Sequence[np.ndarray]) -> np.ndarray:
    """Return the mean of a collection of correlation traces.

    Parameters
    ----------
    correlations:
        Sequence of 1-D arrays, all of the same length.

    Returns
    -------
    numpy.ndarray
    """
    stack = np.mean(np.stack(list(correlations), axis=0), axis=0)
    return stack


def phase_weighted_stack(
    correlations: Sequence[np.ndarray],
    *,
    power: float = 2.0,
) -> np.ndarray:
    """Phase-weighted stack (Schimmel & Paulssen, 1997).

    The phase coherence across windows is used to suppress incoherent
    contributions while preserving coherent arrivals.

    Parameters
    ----------
    correlations:
        Sequence of 1-D arrays, all of the same length.
    power:
        Exponent applied to the phase coherence weight (≥ 0).
        ``power=0`` reduces to a linear stack.

    Returns
    -------
    numpy.ndarray
        Phase-weighted stacked correlation trace.
    """
    if power < 0:
        raise ValueError("power must be non-negative")

    traces = np.stack(list(correlations), axis=0)
    n = traces.shape[0]

    # Analytic signal for each trace
    from scipy.signal import hilbert  # local import keeps top-level lean

    analytic = np.apply_along_axis(hilbert, 1, traces)
    instantaneous_phase = analytic / (np.abs(analytic) + 1e-30)

    # Phase coherence: absolute value of the mean of the unit-phasors
    coherence = np.abs(np.sum(instantaneous_phase, axis=0) / n)

    linear = np.mean(traces, axis=0)
    return linear * (coherence ** power)


# ---------------------------------------------------------------------------
# Delay picking
# ---------------------------------------------------------------------------

def pick_delay(
    lags: np.ndarray,
    correlation: np.ndarray,
    *,
    max_lag: float | None = None,
    parabolic_refinement: bool = True,
) -> float:
    """Return the lag (in seconds) at the correlation peak.

    Parameters
    ----------
    lags:
        Lag axis in seconds (from :func:`cross_correlate`).
    correlation:
        Correlation values corresponding to *lags*.
    max_lag:
        If given, restrict the search to ``|lag| ≤ max_lag``.
    parabolic_refinement:
        Fit a parabola around the discrete peak for sub-sample accuracy.

    Returns
    -------
    float
        Estimated peak lag in seconds.
    """
    lags = np.asarray(lags)
    correlation = np.asarray(correlation)

    if max_lag is not None:
        mask = np.abs(lags) <= max_lag
        lags = lags[mask]
        correlation = correlation[mask]

    idx = int(np.argmax(correlation))

    if not parabolic_refinement or idx == 0 or idx == len(correlation) - 1:
        return float(lags[idx])

    # Three-point parabolic interpolation
    # Vertex of parabola through (−1, y0), (0, y1), (+1, y2):
    #   x* = (y0 − y2) / (2 * (y0 − 2*y1 + y2))
    y0, y1, y2 = correlation[idx - 1], correlation[idx], correlation[idx + 1]
    denom = y0 - 2.0 * y1 + y2  # ≤ 0 at a maximum
    if denom == 0.0:
        return float(lags[idx])
    delta_sample = 0.5 * (y0 - y2) / denom
    lag_step = float(lags[1] - lags[0])
    return float(lags[idx]) + delta_sample * lag_step
