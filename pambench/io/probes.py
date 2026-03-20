"""Clinical ultrasound probe presets.

Usage
-----
>>> from pambench.io.probes import probe_element_positions, PROBES
>>> elem_pos = probe_element_positions("L7-4")
"""

from __future__ import annotations
import numpy as np

PROBES: dict[str, dict] = {
    "L7-4": dict(
        n_elements = 128,
        pitch_m    = 298e-6,   # 0.298 mm
        fc_hz      = 5.208e6,
        label      = "Philips L7-4 (128 elem, 0.298 mm pitch, 5.2MHz central freq)",
    ),
}


def probe_element_positions(probe: str) -> np.ndarray:
    """Return [n_elements, 2] element positions (x, y) in metres.

    The array is centered at x=0 and placed at the surface (y=0).

    Parameters
    ----------
    probe : str   Probe name, e.g. "L7-4".

    Returns
    -------
    np.ndarray, shape [n_elements, 2], dtype float32
    """
    if probe not in PROBES:
        raise ValueError(f"Unknown probe '{probe}'. Available: {', '.join(PROBES)}")

    spec = PROBES[probe]
    n = spec["n_elements"]
    pitch = spec["pitch_m"]

    half_width = (n - 1) * pitch / 2.0
    x_positions = np.linspace(-half_width, half_width, n)
    y_positions = np.zeros(n)

    return np.stack([x_positions, y_positions], axis=1).astype(np.float32)


def list_probes() -> None:
    """Print all available probe presets."""
    for name, spec in PROBES.items():
        aperture_mm = (spec["n_elements"] - 1) * spec["pitch_m"] * 1e3
        print(f"  {name:<10}  {spec['label']}  (aperture {aperture_mm:.1f} mm)")
