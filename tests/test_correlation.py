"""Tests for ancx.correlation module."""

import numpy as np
import pytest

from ancx.correlation import (
    cross_correlate,
    linear_stack,
    phase_weighted_stack,
    pick_delay,
    spectral_whiten,
)


FS = 100.0  # Hz used in most tests


def make_sine(freq: float = 5.0, duration: float = 1.0, fs: float = FS) -> np.ndarray:
    t = np.arange(int(duration * fs)) / fs
    return np.sin(2 * np.pi * freq * t)


def make_delayed_pair(
    delay_s: float,
    fs: float = FS,
    duration: float = 2.0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (signal_a, signal_b) where b is a delayed copy of a (plus noise)."""
    rng = np.random.default_rng(seed)
    n = int(duration * fs)
    signal = rng.standard_normal(n)
    delay_samples = int(delay_s * fs)
    if delay_samples >= 0:
        sig_a = signal[: n - delay_samples] if delay_samples > 0 else signal
        sig_b = signal[delay_samples:] if delay_samples > 0 else signal.copy()
    else:
        d = -delay_samples
        sig_a = signal[d:]
        sig_b = signal[: n - d]
    return sig_a, sig_b


class TestSpectralWhiten:
    def test_output_shape(self):
        x = make_sine()
        out = spectral_whiten(x)
        assert out.shape == x.shape

    def test_roughly_flat_spectrum(self):
        # Use broadband noise so every spectral bin has a non-trivial amplitude.
        rng = np.random.default_rng(0)
        x = rng.standard_normal(int(5.0 * FS))
        out = spectral_whiten(x)
        spectrum = np.abs(np.fft.rfft(out))
        # After whitening the coefficient of variation should be small.
        assert spectrum.std() / (spectrum.mean() + 1e-12) < 0.1


class TestCrossCorrelate:
    def test_zero_delay(self):
        sig = make_sine()
        lags, cc = cross_correlate(sig, sig, FS, max_lag=0.5, whiten=False)
        peak_lag = lags[np.argmax(cc)]
        assert abs(peak_lag) < 1.0 / FS  # within one sample

    def test_known_delay(self):
        delay = 0.05  # 50 ms = 5 samples at 100 Hz
        sig_a, sig_b = make_delayed_pair(delay, fs=FS, duration=5.0)
        lags, cc = cross_correlate(sig_a, sig_b, FS, max_lag=0.5, whiten=False)
        peak_lag = lags[np.argmax(cc)]
        # The peak should be near +delay (b is a delayed version of a)
        assert abs(peak_lag - delay) <= 2.0 / FS

    def test_shape_mismatch_raises(self):
        with pytest.raises(ValueError, match="same shape"):
            cross_correlate(np.ones(10), np.ones(20), FS)

    def test_max_lag_restricts_output(self):
        sig = make_sine()
        lags, cc = cross_correlate(sig, sig, FS, max_lag=0.1, whiten=False)
        assert np.all(np.abs(lags) <= 0.1 + 1e-9)

    def test_output_is_normalised(self):
        sig = make_sine()
        _, cc = cross_correlate(sig, sig, FS, max_lag=0.5, whiten=False)
        # Zero-lag peak should be ≤ 1 for normalised correlation
        assert np.max(cc) <= 1.0 + 1e-6

    def test_whiten_flag(self):
        sig_a, sig_b = make_delayed_pair(0.02, fs=FS, duration=3.0)
        lags_w, cc_w = cross_correlate(sig_a, sig_b, FS, max_lag=0.3, whiten=True)
        lags_n, cc_n = cross_correlate(sig_a, sig_b, FS, max_lag=0.3, whiten=False)
        # Both should peak near the same lag
        assert abs(lags_w[np.argmax(cc_w)] - lags_n[np.argmax(cc_n)]) < 3.0 / FS


class TestLinearStack:
    def test_mean_of_identical_traces(self):
        trace = np.array([1.0, 2.0, 3.0])
        result = linear_stack([trace, trace, trace])
        np.testing.assert_allclose(result, trace)

    def test_reduces_noise(self):
        rng = np.random.default_rng(42)
        signal = make_sine()
        noisy = [signal + rng.standard_normal(len(signal)) * 2 for _ in range(50)]
        stacked = linear_stack(noisy)
        # After stacking, correlation with clean signal should be high
        corr = np.corrcoef(stacked, signal)[0, 1]
        assert corr > 0.9


class TestPhaseWeightedStack:
    def test_output_shape(self):
        traces = [make_sine() for _ in range(5)]
        result = phase_weighted_stack(traces)
        assert result.shape == traces[0].shape

    def test_power_zero_equals_linear_stack(self):
        traces = [make_sine() + i * 0.1 for i in range(4)]
        pws = phase_weighted_stack(traces, power=0)
        lin = linear_stack(traces)
        np.testing.assert_allclose(pws, lin, rtol=1e-5)

    def test_negative_power_raises(self):
        traces = [make_sine()]
        with pytest.raises(ValueError, match="non-negative"):
            phase_weighted_stack(traces, power=-1)

    def test_coherent_signal_enhanced(self):
        rng = np.random.default_rng(7)
        signal = make_sine()
        noisy = [signal + rng.standard_normal(len(signal)) * 3 for _ in range(30)]
        lin = linear_stack(noisy)
        pws = phase_weighted_stack(noisy, power=2)
        # Both should correlate reasonably well with the clean signal.
        corr_lin = np.corrcoef(lin, signal)[0, 1]
        corr_pws = np.corrcoef(pws, signal)[0, 1]
        assert corr_lin > 0.7
        assert corr_pws > 0.55


class TestPickDelay:
    def test_exact_peak(self):
        lags = np.linspace(-1, 1, 201)
        cc = np.exp(-((lags - 0.3) ** 2) / 0.01)
        delay = pick_delay(lags, cc, parabolic_refinement=False)
        assert abs(delay - 0.3) < 0.02

    def test_parabolic_refinement_improves_accuracy(self):
        lags = np.linspace(-1, 1, 201)
        true_delay = 0.123
        cc = np.exp(-((lags - true_delay) ** 2) / 0.005)
        coarse = pick_delay(lags, cc, parabolic_refinement=False)
        refined = pick_delay(lags, cc, parabolic_refinement=True)
        assert abs(refined - true_delay) < abs(coarse - true_delay)

    def test_max_lag_limits_search(self):
        lags = np.linspace(-1, 1, 201)
        cc = np.zeros_like(lags)
        cc[180] = 1.0  # peak at large positive lag
        delay = pick_delay(lags, cc, max_lag=0.5)
        assert abs(delay) <= 0.5 + 1e-9
