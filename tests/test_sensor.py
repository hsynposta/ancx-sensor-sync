"""Tests for ancx.sensor module."""

import numpy as np
import pytest

from ancx.sensor import SensorRecording


class TestSensorRecording:
    def test_basic_construction(self):
        data = np.ones(100)
        rec = SensorRecording(sensor_id="S1", data=data, sampling_rate=100.0)
        assert rec.sensor_id == "S1"
        assert rec.n_samples == 100
        assert rec.sampling_rate == 100.0
        assert rec.start_time is None

    def test_duration(self):
        rec = SensorRecording("S1", np.zeros(1000), sampling_rate=200.0)
        assert rec.duration == pytest.approx(5.0)

    def test_data_coerced_to_float(self):
        rec = SensorRecording("S1", [1, 2, 3], sampling_rate=1.0)
        assert rec.data.dtype == float

    def test_invalid_shape_raises(self):
        with pytest.raises(ValueError, match="1-D"):
            SensorRecording("S1", np.ones((10, 2)), sampling_rate=1.0)

    def test_negative_sampling_rate_raises(self):
        with pytest.raises(ValueError, match="sampling_rate"):
            SensorRecording("S1", np.ones(10), sampling_rate=-1.0)

    def test_time_axis_without_start_time(self):
        rec = SensorRecording("S1", np.zeros(5), sampling_rate=1.0)
        expected = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
        np.testing.assert_allclose(rec.time_axis(), expected)

    def test_time_axis_with_start_time(self):
        rec = SensorRecording("S1", np.zeros(3), sampling_rate=2.0, start_time=10.0)
        expected = np.array([10.0, 10.5, 11.0])
        np.testing.assert_allclose(rec.time_axis(), expected)

    def test_windows_count(self):
        rec = SensorRecording("S1", np.zeros(1000), sampling_rate=100.0)
        wins = list(rec.windows(window_length=1.0, overlap=0.5))
        # With 1000 samples, window=100, step=50: floor((1000-100)/50)+1 = 19
        assert len(wins) == 19

    def test_windows_no_overlap(self):
        rec = SensorRecording("S1", np.zeros(400), sampling_rate=100.0)
        wins = list(rec.windows(window_length=1.0, overlap=0.0))
        assert len(wins) == 4
        for w in wins:
            assert w.n_samples == 100

    def test_windows_start_time_propagates(self):
        rec = SensorRecording("S1", np.zeros(200), sampling_rate=100.0, start_time=0.0)
        wins = list(rec.windows(window_length=1.0, overlap=0.0))
        assert wins[0].start_time == pytest.approx(0.0)
        assert wins[1].start_time == pytest.approx(1.0)

    def test_windows_start_time_none_propagates(self):
        rec = SensorRecording("S1", np.zeros(200), sampling_rate=100.0)
        for w in rec.windows(window_length=1.0):
            assert w.start_time is None

    def test_windows_bad_overlap_raises(self):
        rec = SensorRecording("S1", np.zeros(100), sampling_rate=1.0)
        with pytest.raises(ValueError, match="overlap"):
            list(rec.windows(window_length=10.0, overlap=1.0))
