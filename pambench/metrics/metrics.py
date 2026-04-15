"""PAM image quality metrics."""

from __future__ import annotations

import jax
import numpy as np

from ..data.grid import Grid


def evaluate(pam_image: jax.Array, grid: Grid) -> dict:
    """Compute quality metrics for a [ny, nx] PAM image.

    Returns peak_value, peak_position, fwhm_axial, fwhm_lateral, and psf_image.

    FWHM is measured at half-maximum in linear scale around the global peak
    """
    img = np.array(pam_image, dtype=np.float64)
    x_arr = np.array(grid.x_array)
    y_arr = np.array(grid.y_array)

    iy, ix = np.unravel_index(int(np.argmax(img)), img.shape)
    peak_value = float(img[iy, ix])
    peak_x = float(x_arr[ix])
    peak_y = float(y_arr[iy])

    dx = float(x_arr[1] - x_arr[0]) if len(x_arr) > 1 else 0.0
    dy = float(y_arr[1] - y_arr[0]) if len(y_arr) > 1 else 0.0

    psf = (img / peak_value).astype(np.float32) if peak_value > 0 else img.astype(np.float32)

    return {
        "peak_value":    peak_value,
        "peak_position": (peak_x, peak_y),
        "fwhm_axial":    _fwhm_1d(img[:, ix], dy),
        "fwhm_lateral":  _fwhm_1d(img[iy, :], dx),
        "psf_image":     psf,
    }


def _fwhm_1d(profile: np.ndarray, spacing: float) -> float:
    """FWHM of the main peak in a 1-D profile (contiguous region around global peak)."""
    peak_idx = int(np.argmax(profile))
    peak = float(profile[peak_idx])
    if peak <= 0:
        return 0.0
    half = peak / 2.0

    lo = peak_idx
    while lo > 0 and profile[lo - 1] >= half:
        lo -= 1

    hi = peak_idx
    while hi < len(profile) - 1 and profile[hi + 1] >= half:
        hi += 1

    # 2. Sub-pixel interpolation for the lower bound
    if lo == 0:
        exact_lo = 0.0
    else:
        y0 = float(profile[lo - 1])  # The pixel just below the threshold
        y1 = float(profile[lo])      # The pixel just above the threshold
        # Calculate exactly how far along the line between y0 and y1 the 'half' value sits
        fraction = (half - y0) / (y1 - y0) if y1 != y0 else 0.0
        exact_lo = (lo - 1) + fraction

    # 3. Sub-pixel interpolation for the upper bound
    if hi == len(profile) - 1:
        exact_hi = float(hi)
    else:
        y0 = float(profile[hi])      # The pixel just above the threshold
        y1 = float(profile[hi + 1])  # The pixel just below the threshold
        # Calculate exactly how far along the line between y0 and y1 the 'half' value sits
        fraction = (half - y0) / (y1 - y0) if y1 != y0 else 0.0
        exact_hi = hi + fraction

    # 4. Return the exact fractional distance converted to millimeters
    return float((exact_hi - exact_lo) * spacing)
