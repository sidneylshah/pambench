"""k-Wave geometry helpers — parse k-Wave .mat files into PAMBench coordinates.

PAMBench convention: x = lateral [m] (centered at 0), y = depth [m] (starts at 0).
k-Wave uses the opposite labeling: k-Wave x → depth, k-Wave y → lateral.
Variables in k-Wave index space are prefixed ``kw_``.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional

import warnings
import numpy as np

from ._mat_io import load_mat_file, inspect_mat, find_sensor_data_key
from ..data.grid import Grid


@dataclass
class KWaveGeometry:
    """Physical geometry extracted from a k-Wave .mat file.

    element_positions : [Nr, 2] ndarray  columns = (x lateral, y depth) in metres.
    grid_bounds       : dict             keys x_min, x_max, y_min, y_max [m].
    ground_truth_pos  : list or None     [x, y] pairs in PAMBench coords.
    c                 : float            speed of sound [m/s].
    fs                : float            sampling frequency [Hz].
    """
    element_positions: np.ndarray
    grid_bounds:       dict[str, float]
    ground_truth_pos:  Optional[list]
    c:                 float
    fs:                float

    def make_grid(self, nx: int, ny: int) -> Grid:
        """Construct a Grid from the k-Wave domain boundaries."""
        b = self.grid_bounds
        return Grid(x_min=b["x_min"], x_max=b["x_max"],
                    y_min=b["y_min"], y_max=b["y_max"], nx=nx, ny=ny)


def load_kwave_geometry(mat: dict) -> KWaveGeometry:
    """Parse k-Wave grid parameters and return physical geometry.

    Required mat fields: dx, dy, Nx, Ny, c, dt, rx_x_idx, rx_y_idx
    Optional: source_x_idx, source_y_idx (ground truth point sources)
    """
    def scalar(key):
        return float(np.squeeze(mat[key]))

    fs    = 1.0 / scalar("dt")
    kw_dx = scalar("dx")
    kw_dy = scalar("dy")
    kw_Nx = int(scalar("Nx"))
    kw_Ny = int(scalar("Ny"))
    c     = scalar("c")

    # 1-based k-Wave indices → physical coordinates centered at the grid midpoint
    def kw_x_to_depth(ix):
        return (np.asarray(ix, float) - 1.0 - (kw_Nx - 1) / 2.0) * kw_dx

    def kw_y_to_lateral(iy):
        return (np.asarray(iy, float) - 1.0 - (kw_Ny - 1) / 2.0) * kw_dy

    rx_depth_m = kw_x_to_depth(scalar("rx_x_idx"))

    kw_rx_y_raw    = np.squeeze(mat["rx_y_idx"]).astype(float)
    kw_rx_y_unique = np.unique(kw_rx_y_raw)
    Nr_unique      = len(kw_rx_y_unique)

    if Nr_unique < len(kw_rx_y_raw):
        warnings.warn(
            f"Only {Nr_unique}/{len(kw_rx_y_raw)} unique receiver positions found "
            f"(Ny={kw_Ny}). k-Wave likely clamped out-of-grid indices. "
            f"Re-run with Ny >= {len(kw_rx_y_raw) + 20} to recover all elements.",
            UserWarning, stacklevel=2,
        )

    lateral_half_span = kw_y_to_lateral(kw_Ny)
    rx_lateral_m      = kw_y_to_lateral(kw_rx_y_unique)
    y_max             = rx_depth_m + (kw_Nx - 1) / 2.0 * kw_dx

    element_positions = np.column_stack([rx_lateral_m, np.zeros(Nr_unique)])
    grid_bounds = dict(x_min=float(-lateral_half_span), x_max=float(lateral_half_span),
                       y_min=0.0, y_max=float(y_max))

    ground_truth_pos = None
    if "source_x_idx" in mat and "source_y_idx" in mat:
        kw_sx = np.atleast_1d(np.squeeze(mat["source_x_idx"]).astype(float))
        kw_sy = np.atleast_1d(np.squeeze(mat["source_y_idx"]).astype(float))
        if kw_sx.min() < 1 or kw_sx.max() > kw_Nx or kw_sy.min() < 1 or kw_sy.max() > kw_Ny:
            raise ValueError(
                f"source_x_idx / source_y_idx must be 1-based k-Wave grid indices — "
                f"source_x_idx in [1, {kw_Nx}], got [{kw_sx.min():.4g}, {kw_sx.max():.4g}]; "
                f"source_y_idx in [1, {kw_Ny}], got [{kw_sy.min():.4g}, {kw_sy.max():.4g}]."
            )
        ground_truth_pos = [
            [float(kw_y_to_lateral(sy)), float(rx_depth_m - kw_x_to_depth(sx))]
            for sx, sy in zip(kw_sx, kw_sy)
        ]

    _check_grid_covers_transducer(element_positions, grid_bounds)

    print(f"  k-Wave geometry:")
    print(f"    grid      {kw_Nx} x {kw_Ny}  (dx={kw_dx*1e3:.4f} mm, dy={kw_dy*1e3:.4f} mm)")
    print(f"    domain    x=[{-lateral_half_span*1e3:.1f}, {lateral_half_span*1e3:.1f}] mm  y=[0.0, {y_max*1e3:.1f}] mm")
    print(f"    receivers {Nr_unique} elements  c={c:.0f} m/s  fs={fs/1e6:.2f} MHz")
    if ground_truth_pos:
        print(f"    sources   {len(ground_truth_pos)} point source(s)")
    print()

    return KWaveGeometry(element_positions=element_positions, grid_bounds=grid_bounds,
                         ground_truth_pos=ground_truth_pos, c=c, fs=fs)


def _check_grid_covers_transducer(element_positions: np.ndarray, grid_bounds: dict) -> None:
    x = element_positions[:, 0]
    if x.min() < grid_bounds["x_min"] or x.max() > grid_bounds["x_max"]:
        raise ValueError(
            f"Transducer aperture [{x.min():.4f}, {x.max():.4f}] m "
            f"exceeds grid x bounds [{grid_bounds['x_min']:.4f}, {grid_bounds['x_max']:.4f}] m."
        )


def build_fallback_geometry(mat: dict, fallback: dict, center_x: float = 0.0) -> KWaveGeometry:
    """Build geometry from explicit parameters when k-Wave grid fields are absent.

    Reads dt and c from mat if present; everything else must be in fallback.
    Required fallback keys: fs [Hz], c [m/s], Nr, pitch [m], y_min [m], y_max [m].

    Parameters
    ----------
    center_x : float
        Lateral center of the array [m]. Default 0.0.
    """
    def fb(key):
        return fallback.get(key)

    fs    = 1.0 / float(np.squeeze(mat["dt"])) if "dt" in mat else fb("fs")
    c     = float(np.squeeze(mat["c"]))         if "c"  in mat else fb("c")
    Nr    = fb("Nr")
    pitch = fb("pitch")
    y_min = fb("y_min")
    y_max = fb("y_max")

    missing = [k for k, v in [("fs", fs), ("c", c), ("Nr", Nr),
                               ("pitch", pitch), ("y_min", y_min), ("y_max", y_max)]
               if v is None]
    if missing:
        raise ValueError(f"Required parameters missing from fallback: {missing}")

    assert fs is not None and c is not None and Nr is not None
    assert pitch is not None and y_min is not None and y_max is not None

    Nr = int(Nr)
    xs = (np.arange(Nr) - (Nr - 1) / 2.0) * pitch + center_x
    element_positions = np.column_stack([xs, np.zeros(Nr)])
    grid_bounds = dict(x_min=float(xs.min()) - pitch / 2,
                       x_max=float(xs.max()) + pitch / 2,
                       y_min=float(y_min), y_max=float(y_max))

    print(f"  Geometry (from provided parameters):")
    print(f"    Nr={Nr}  pitch={pitch*1e3:.4f} mm  c={c:.0f} m/s  fs={fs/1e6:.2f} MHz")
    print(f"    domain x=[{grid_bounds['x_min']*1e3:.1f}, {grid_bounds['x_max']*1e3:.1f}] mm  "
          f"y=[{grid_bounds['y_min']*1e3:.1f}, {grid_bounds['y_max']*1e3:.1f}] mm")
    print()

    _check_grid_covers_transducer(element_positions, grid_bounds)

    return KWaveGeometry(element_positions=element_positions, grid_bounds=grid_bounds,
                         ground_truth_pos=None, c=float(c), fs=float(fs))
