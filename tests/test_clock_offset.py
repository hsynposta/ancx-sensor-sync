"""Tests for ancx.clock_offset module."""

import numpy as np
import pytest

from ancx.clock_offset import (
    ClockDriftResult,
    clock_offset_from_peaks,
    estimate_clock_drift,
    invert_network_offsets,
)


class TestClockOffsetFromPeaks:
    def test_symmetric_case(self):
        # If t_peak_AB = T + δ and t_peak_BA = T - δ
        T, delta = 0.5, 0.1
        offset, travel = clock_offset_from_peaks(T + delta, T - delta)
        assert offset == pytest.approx(delta)
        assert travel == pytest.approx(T)

    def test_zero_offset(self):
        offset, travel = clock_offset_from_peaks(0.3, 0.3)
        assert offset == pytest.approx(0.0)
        assert travel == pytest.approx(0.3)

    def test_negative_offset(self):
        offset, travel = clock_offset_from_peaks(0.2, 0.6)
        assert offset == pytest.approx(-0.2)
        assert travel == pytest.approx(0.4)


class TestEstimateClockDrift:
    def test_no_drift(self):
        times = np.linspace(0, 100, 20)
        offsets = np.full(20, 0.05)
        result = estimate_clock_drift(times, offsets)
        assert result.offset_at_t0 == pytest.approx(0.05, abs=1e-6)
        assert result.drift_rate == pytest.approx(0.0, abs=1e-8)
        assert result.r_squared == pytest.approx(1.0, abs=1e-6)

    def test_linear_drift(self):
        times = np.linspace(0, 1000, 50)
        true_offset = 0.01
        true_drift = 1e-6
        offsets = true_offset + true_drift * times
        result = estimate_clock_drift(times, offsets)
        assert result.offset_at_t0 == pytest.approx(true_offset, rel=1e-4)
        assert result.drift_rate == pytest.approx(true_drift, rel=1e-4)
        assert result.r_squared > 0.9999

    def test_offset_at_prediction(self):
        times = np.linspace(0, 100, 10)
        offsets = 0.02 + 2e-5 * times
        result = estimate_clock_drift(times, offsets)
        predicted = result.offset_at(t=50.0)
        expected = 0.02 + 2e-5 * 50.0
        assert predicted == pytest.approx(expected, rel=1e-4)

    def test_returns_clock_drift_result(self):
        times = [0.0, 1.0, 2.0]
        offsets = [0.0, 0.001, 0.002]
        result = estimate_clock_drift(times, offsets)
        assert isinstance(result, ClockDriftResult)
        assert len(result.residuals) == 3

    def test_too_few_windows_raises(self):
        with pytest.raises(ValueError, match="At least 2"):
            estimate_clock_drift([0.0], [0.0])

    def test_shape_mismatch_raises(self):
        with pytest.raises(ValueError):
            estimate_clock_drift([0.0, 1.0], [0.0])


class TestInvertNetworkOffsets:
    def test_three_sensor_chain(self):
        # S1 offset=0 (reference), S2 offset=0.1, S3 offset=0.25
        true = {"S1": 0.0, "S2": 0.1, "S3": 0.25}
        pairs = [("S1", "S2"), ("S2", "S3"), ("S1", "S3")]
        measured = [true["S2"] - true["S1"],
                    true["S3"] - true["S2"],
                    true["S3"] - true["S1"]]
        result = invert_network_offsets(
            ["S1", "S2", "S3"], pairs, measured, reference_sensor="S1"
        )
        for i, sid in enumerate(result.sensor_ids):
            assert result.offsets[i] == pytest.approx(true[sid], abs=1e-9)

    def test_reference_is_zero(self):
        pairs = [("A", "B"), ("B", "C")]
        measured = [0.05, 0.03]
        result = invert_network_offsets(["A", "B", "C"], pairs, measured)
        ref_idx = result.sensor_ids.index(result.reference_sensor)
        assert result.offsets[ref_idx] == pytest.approx(0.0)

    def test_residuals_zero_for_overdetermined_consistent(self):
        # Over-determined system with consistent measurements
        true = {"S1": 0.0, "S2": 0.1, "S3": -0.05}
        pairs = [
            ("S1", "S2"), ("S1", "S3"), ("S2", "S3"),
            ("S3", "S2"),  # redundant
        ]
        measured = [
            true["S2"] - true["S1"],
            true["S3"] - true["S1"],
            true["S3"] - true["S2"],
            true["S2"] - true["S3"],
        ]
        result = invert_network_offsets(["S1", "S2", "S3"], pairs, measured)
        np.testing.assert_allclose(result.residuals, 0.0, atol=1e-9)

    def test_unknown_reference_sensor_raises(self):
        with pytest.raises(ValueError, match="reference_sensor"):
            invert_network_offsets(["A", "B"], [("A", "B")], [0.1], reference_sensor="X")

    def test_too_few_sensors_raises(self):
        with pytest.raises(ValueError, match="At least 2"):
            invert_network_offsets(["A"], [], [])

    def test_no_pairs_raises(self):
        with pytest.raises(ValueError, match="At least one"):
            invert_network_offsets(["A", "B"], [], [])
