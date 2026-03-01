"""ancx – Ambient Noise Cross-Correlation for GPS-Free Clock Offset Recovery.

This package implements the ANCX method for synchronising offline
distributed sensor networks without GPS.  The main public API is::

    from ancx import SensorRecording
    from ancx import cross_correlate, linear_stack, phase_weighted_stack, pick_delay
    from ancx import clock_offset_from_peaks, estimate_clock_drift, invert_network_offsets
"""

from ancx.sensor import SensorRecording
from ancx.correlation import (
    spectral_whiten,
    cross_correlate,
    linear_stack,
    phase_weighted_stack,
    pick_delay,
)
from ancx.clock_offset import (
    clock_offset_from_peaks,
    ClockDriftResult,
    estimate_clock_drift,
    NetworkOffsetResult,
    invert_network_offsets,
)

__all__ = [
    "SensorRecording",
    "spectral_whiten",
    "cross_correlate",
    "linear_stack",
    "phase_weighted_stack",
    "pick_delay",
    "clock_offset_from_peaks",
    "ClockDriftResult",
    "estimate_clock_drift",
    "NetworkOffsetResult",
    "invert_network_offsets",
]
