"""Clock offset and drift estimation from ANCX correlation peaks.

Theoretical background
----------------------
If sensor A has clock error ε_A and sensor B has clock error ε_B
(both measured as *sensor clock – true UTC*), and the true
inter-sensor travel time from A to B is T_AB, then the causal peak of
the cross-correlation C_AB(t) = ∫ u_A(τ) u_B(t+τ) dτ is located at::

    t_peak_AB =  T_AB + (ε_B − ε_A)

Similarly, the causal peak of C_BA is located at::

    t_peak_BA =  T_AB − (ε_B − ε_A)

Combining these gives the key ANCX formulas::

    clock_offset(B − A) = (t_peak_AB − t_peak_BA) / 2
    travel_time(A → B)  = (t_peak_AB + t_peak_BA) / 2

For long deployments the clocks drift, so we model the offset as::

    ε_B(t) − ε_A(t) = Δε_0 + Δε̇ · t

which can be estimated by linear regression over a time series of
per-window delay measurements.

References
----------
Sens-Schönfelder, C. (2008). Synchronizing seismic networks with
ambient noise. *Geophysical Journal International*, 174(3), 966–970.
https://doi.org/10.1111/j.1365-246X.2008.03842.x
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Single-pair, single-window estimate
# ---------------------------------------------------------------------------

def clock_offset_from_peaks(
    peak_ab: float,
    peak_ba: float,
) -> tuple[float, float]:
    """Estimate clock offset and travel time from a symmetric peak pair.

    Parameters
    ----------
    peak_ab:
        Lag of the correlation peak in C_AB (seconds).
    peak_ba:
        Lag of the correlation peak in C_BA (seconds).

    Returns
    -------
    clock_offset : float
        Estimated clock offset ε_B − ε_A in seconds.
    travel_time : float
        Estimated one-way travel time T_AB in seconds.
    """
    clock_offset = (peak_ab - peak_ba) / 2.0
    travel_time = (peak_ab + peak_ba) / 2.0
    return clock_offset, travel_time


# ---------------------------------------------------------------------------
# Multi-window drift estimation
# ---------------------------------------------------------------------------

@dataclass
class ClockDriftResult:
    """Result of a linear clock-drift regression.

    Attributes
    ----------
    offset_at_t0 : float
        Clock offset ε_B − ε_A at ``reference_time`` (seconds).
    drift_rate : float
        Clock drift rate dε/dt in seconds per second (dimensionless ratio).
    reference_time : float
        The epoch used as *t = 0* in the regression.
    residuals : numpy.ndarray
        Regression residuals for each window.
    r_squared : float
        Coefficient of determination (goodness of fit).
    """

    offset_at_t0: float
    drift_rate: float
    reference_time: float
    residuals: np.ndarray
    r_squared: float

    def offset_at(self, t: float) -> float:
        """Predict the clock offset at absolute time *t*."""
        return self.offset_at_t0 + self.drift_rate * (t - self.reference_time)


def estimate_clock_drift(
    times: Sequence[float],
    clock_offsets: Sequence[float],
) -> ClockDriftResult:
    """Fit a linear clock-drift model to per-window offset estimates.

    Parameters
    ----------
    times:
        Centre time of each correlation window (seconds, any epoch).
    clock_offsets:
        Per-window clock offset ε_B − ε_A estimates (seconds).

    Returns
    -------
    ClockDriftResult
    """
    t = np.asarray(times, dtype=float)
    d = np.asarray(clock_offsets, dtype=float)
    if t.shape != d.shape or t.ndim != 1:
        raise ValueError("times and clock_offsets must be 1-D arrays of equal length")
    if len(t) < 2:
        raise ValueError("At least 2 windows are required to estimate drift")

    t0 = float(t[0])
    t_centered = t - t0

    # Ordinary least squares: d = a + b*t
    A = np.column_stack([np.ones_like(t_centered), t_centered])
    coeffs, *_ = np.linalg.lstsq(A, d, rcond=None)
    a, b = float(coeffs[0]), float(coeffs[1])

    predicted = a + b * t_centered
    residuals = d - predicted

    ss_res = float(np.sum(residuals ** 2))
    ss_tot = float(np.sum((d - np.mean(d)) ** 2))

    # When input variance is negligible (constant-offset case), r_squared is
    # numerically ill-defined; treat a near-perfect fit as r_squared = 1.
    tol = max(1e-30, float(np.mean(np.abs(d)) ** 2) * len(d) * 1e-10)
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > tol else 1.0

    return ClockDriftResult(
        offset_at_t0=a,
        drift_rate=b,
        reference_time=t0,
        residuals=residuals,
        r_squared=r_squared,
    )


# ---------------------------------------------------------------------------
# Network-wide least-squares offset inversion
# ---------------------------------------------------------------------------

@dataclass
class NetworkOffsetResult:
    """Clock offsets for all sensors relative to a reference sensor.

    Attributes
    ----------
    sensor_ids : list[str]
        Ordered list of sensor identifiers.
    offsets : numpy.ndarray
        Estimated clock offset for each sensor (seconds). The reference
        sensor has offset 0 by convention.
    reference_sensor : str
        The sensor used as the time reference.
    residuals : numpy.ndarray
        Per-pair residuals after the inversion.
    """

    sensor_ids: list[str]
    offsets: np.ndarray
    reference_sensor: str
    residuals: np.ndarray


def invert_network_offsets(
    sensor_ids: Sequence[str],
    pairs: Sequence[tuple[str, str]],
    measured_offsets: Sequence[float],
    reference_sensor: str | None = None,
) -> NetworkOffsetResult:
    """Least-squares inversion for absolute clock offsets in a sensor network.

    Given measured pairwise offsets Δε_ij = ε_j − ε_i for a set of sensor
    pairs, solve for the individual clock offsets {ε_k} (up to a common
    constant fixed by the reference sensor).

    Parameters
    ----------
    sensor_ids:
        All sensor identifiers in the network.
    pairs:
        Each entry is ``(id_i, id_j)``, matching the ordering of
        *measured_offsets*.
    measured_offsets:
        Measured ε_j − ε_i for each pair (seconds).
    reference_sensor:
        Sensor whose clock offset is fixed to 0. Defaults to the first
        sensor in *sensor_ids*.

    Returns
    -------
    NetworkOffsetResult
    """
    ids = list(sensor_ids)
    n = len(ids)
    if n < 2:
        raise ValueError("At least 2 sensors are required")
    idx = {s: i for i, s in enumerate(ids)}

    if reference_sensor is None:
        reference_sensor = ids[0]
    if reference_sensor not in idx:
        raise ValueError(f"reference_sensor '{reference_sensor}' not in sensor_ids")

    ref_idx = idx[reference_sensor]
    m = len(pairs)
    if m == 0:
        raise ValueError("At least one sensor pair is required")

    # Build the design matrix: row for pair (i,j): A[row, j] = +1, A[row, i] = -1
    A = np.zeros((m, n), dtype=float)
    for row, (si, sj) in enumerate(pairs):
        A[row, idx[si]] = -1.0
        A[row, idx[sj]] = +1.0

    d = np.asarray(measured_offsets, dtype=float)

    # Fix reference sensor by removing its column and adding it as a constraint
    cols = [i for i in range(n) if i != ref_idx]
    A_reduced = A[:, cols]

    coeffs, *_ = np.linalg.lstsq(A_reduced, d, rcond=None)

    offsets = np.zeros(n, dtype=float)
    for k, c in enumerate(cols):
        offsets[c] = float(coeffs[k])

    predicted = A @ offsets
    residuals = d - predicted

    return NetworkOffsetResult(
        sensor_ids=ids,
        offsets=offsets,
        reference_sensor=reference_sensor,
        residuals=residuals,
    )
