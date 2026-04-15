# PAMBench

**PAMBench** is a Python/JAX library for passive acoustic mapping (PAM) beamforming. It provides reference implementations of three algorithms — ATP, RCB, and TEA — and supports both real ultrasound data (via `.mat` import) and synthetic datasets generated from a 2D homogeneous wave propagation model.

This library accompanies the paper introducing Axial Temporal Position (ATP) beamforming and enables reproducible comparison against Time Exposure Acoustics (TEA) and Robust Capon Beamforming (RCB).

---

## Algorithms

| Algorithm | Class | Description |
|-----------|-------|-------------|
| Time Exposure Acoustics | `TEA` | Coherent delay-and-sum energy integration; supports Coherence Factor (CF) and Sign Coherence Factor (SCF) weighting |
| Robust Capon Beamforming | `RCB` | Minimum variance with steering-vector uncertainty; supports Sign Coherence Factor (SCF) weighting |
| Axial Temporal Position | `ATP` | Absolute arrival-time gating with integration window |

### Coherence Weighting

Both TEA and RCB support optional coherence-based weighting to suppress incoherent noise:

- **Coherence Factor (CF)**: Applied per time sample in TEA. Weights each sample by the ratio of coherent to total power.
- **Sign Coherence Factor (SCF)**: Applied per time sample in both TEA and RCB. Weights by the consistency of signal signs across array elements.

Enable with `coherence="cf"` or `coherence="scf"` in TEA, or `use_scf=True` in RCB.

---

## Installation

```bash
git clone https://github.com/imperial-nsb/pambench.git
cd pambench
pip install -e ".[dev]"
```

Requires Python ≥ 3.10 and JAX ≥ 0.4.

---

## Quick start

```python
import pambench

# Load a .mat file (k-Wave geometry auto-detected)
data = pambench.load("path/to/your/data.mat")

# Define reconstruction grid (x = lateral, y = depth)
grid = pambench.Grid(x_min=-0.02, x_max=0.02, nx=140,
                     y_min=0.0,   y_max=0.05,  ny=140)

# Run algorithms
tea_image = pambench.TEA()(data, grid)
rcb_image = pambench.RCB(epsilon=3, n_newton=10, delta=0.0)(data, grid)
atp_image = pambench.ATP(fc=500e3, cycle_no=1)(data, grid)

# Visualize
fig, axes = pambench.plot_comparison(
    {"TEA": tea_image, "RCB": rcb_image, "ATP": atp_image},
    grid, scale="dB", dB_range=20,
)
```

Three example notebooks cover different use cases:

- [`examples/demo_simulated.ipynb`](examples/demo_simulated.ipynb) — generate synthetic data with the 2D homogeneous simulator and run all three algorithms
- [`examples/loading_mat.ipynb`](examples/loading_mat.ipynb) — load a partial `.mat` file with manual parameter overrides
- [`examples/run_mat.py`](examples/run_mat.py) — minimal script for a complete k-Wave `.mat` file

---

## Metrics

```python
metrics = pambench.evaluate(image, grid, ground_truth=data.ground_truth)
# returns resolution, contrast, and localization error
```