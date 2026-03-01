"""Sensor recording data structures for the ANCX pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class SensorRecording:
    """A single continuous recording from one sensor node.

    Parameters
    ----------
    sensor_id:
        Unique identifier for the sensor (e.g. "S1").
    data:
        1-D array of amplitude samples.
    sampling_rate:
        Samples per second (Hz).
    start_time:
        Recording start time as a POSIX timestamp (seconds). ``None``
        when the sensor has no reliable clock reference (the GPS-free
        case that ANCX is designed to handle).
    """

    sensor_id: str
    data: np.ndarray
    sampling_rate: float
    start_time: Optional[float] = field(default=None)

    def __post_init__(self) -> None:
        self.data = np.asarray(self.data, dtype=float)
        if self.data.ndim != 1:
            raise ValueError("data must be a 1-D array")
        if self.sampling_rate <= 0:
            raise ValueError("sampling_rate must be positive")

    @property
    def duration(self) -> float:
        """Recording duration in seconds."""
        return len(self.data) / self.sampling_rate

    @property
    def n_samples(self) -> int:
        """Number of samples in the recording."""
        return len(self.data)

    def time_axis(self) -> np.ndarray:
        """Sample times relative to *start_time* (or 0 when unavailable)."""
        origin = self.start_time if self.start_time is not None else 0.0
        return origin + np.arange(self.n_samples) / self.sampling_rate

    def windows(
        self,
        window_length: float,
        overlap: float = 0.5,
    ):
        """Yield consecutive, possibly overlapping sub-windows.

        Parameters
        ----------
        window_length:
            Length of each window in seconds.
        overlap:
            Fractional overlap in ``[0, 1)``.

        Yields
        ------
        SensorRecording
            Each yielded recording shares the parent ``sensor_id`` and
            ``sampling_rate``; ``start_time`` is updated to reflect the
            window's position when a ``start_time`` is available.
        """
        if not 0.0 <= overlap < 1.0:
            raise ValueError("overlap must be in [0, 1)")
        win_samples = int(window_length * self.sampling_rate)
        if win_samples <= 0:
            raise ValueError("window_length is too short for the given sampling_rate")
        step = max(1, int(win_samples * (1.0 - overlap)))
        for start in range(0, self.n_samples - win_samples + 1, step):
            stop = start + win_samples
            t0 = (
                (self.start_time + start / self.sampling_rate)
                if self.start_time is not None
                else None
            )
            yield SensorRecording(
                sensor_id=self.sensor_id,
                data=self.data[start:stop].copy(),
                sampling_rate=self.sampling_rate,
                start_time=t0,
            )
