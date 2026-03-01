# Ambient Noise Cross-Correlation for GPS-Free Clock Synchronization

**Clock synchronization for distributed sensor networks — no GPS, no internet, no message exchange. Only a shared ambient signal.**

## Overview

In offline or GPS-denied sensor networks (underground mines, GPS-jammed military deployments, submarine arrays), local clocks drift independently. This drift corrupts TDOA-based event localization.

We recover pairwise clock offsets by cross-correlating the common ambient background signal recorded at each node — entirely in post-processing, after data collection.

## Results

| Scenario | Position Error |
|---|---|
| GPS Jammed (no correction) | **111.7 m** |
| ANCX corrected | **0.2 m** |

Simulation: 5 nodes, ±2 s offsets → POA **0.960** (naive timestamps: 0.798)

Real data: IU.ANMO × XR.SC04 (75 km apart, IRIS FDSN), 7 injected offsets (0–10 s) → all recovered with **0 ms error**

## Files

| File | Description |
|---|---|
| `crosscorr_paper.tex` | Full paper (LaTeX source) |
| `crosscorr_paper.pdf` | Compiled PDF |
| `crosscorr_simulation.py` | Simulation benchmark (5 nodes, noise sweep) |
| `download_and_test.py` | Real IRIS FDSN data download and validation |
| `military_demo.py` | GPS-denied localization demo (500x error reduction) |
| `sensor_simulation.py` | Entropy-based ordering (comparison baseline) |

## Installation

```bash
pip install numpy matplotlib
```

No scipy or special libraries required — pure NumPy FFT throughout.

## Quick Start

```python
# Run simulation benchmark
python crosscorr_simulation.py

# Test with real IRIS seismic data (requires internet)
python download_and_test.py

# GPS-denied localization demo
python military_demo.py
```

## Method

```
x_i(t) = s(t - tau_i - delta_i) + n_i(t)

C_ij(tau) = IFFT{ conj(X_i) * X_j }
d_ij      = argmax C_ij(tau)    # recovers: clock_j - clock_i
```

Preprocessing pipeline: mean removal → bandpass filter (1–8 Hz) → spectral whitening → normalization

## How It Works

Sensors record silently during the observation period — no radio, no GPS, no communication. After the recording period ends, data are physically collected (SD cards, short-burst radio, UAV uplink). A central processor runs cross-correlation on all node pairs, recovers clock offsets, and applies TDOA localization.

This two-phase architecture makes nodes invisible to RF detection and extends battery life compared to always-on synchronization protocols.

## Applications

- Underground microseismic monitoring (mines, tunnels)
- GPS-denied military sensor networks (jamming environments)
- Submarine hydrophone arrays
- Structural health monitoring (bridges, dams)
- Polar or remote offline sensor deployments

## Citation

Huseyin, A. (2026). Ambient Noise Cross-Correlation for GPS-Free Clock Offset Recovery in Offline Distributed Sensor Networks. Zenodo. https://doi.org/10.5281/zenodo.18828083

```bibtex
@misc{aydin2026ancx,
  title     = {Ambient Noise Cross-Correlation for GPS-Free Clock Offset
               Recovery in Offline Distributed Sensor Networks},
  author    = {Huseyin, Aydin},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.18828083},
  url       = {https://doi.org/10.5281/zenodo.18828083}
}
```

## License

MIT License — free to use, modify, and distribute.
