"""Axial Temporal Position (ATP) beamforming.

# Davies et al 2021, Imaging With Therapeutic Acoustic Wavelets–Short Pulses Enable Acoustic Localization When Time of Arrival Is Combined With Delay and Sum
"""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp

from ..data.recording import PamData
from ..data.grid import Grid
from .base import Algorithm


class ATP(Algorithm):
    """ATP passive acoustic mapping [1].
    Arrival time model:
        T_arr(r, r_i) = |r − r_i| / c   (source-to-receiver propagation delay)
    Energy:
        E(r) = Σ_y (mean_i p(r_i, T_arr_i + y) · √|r − r_i|)²

    Parameters
    ----------
    cycle_no : float    Integration window in cycles.
    fc : float          Center frequency [Hz].
    """

    def __init__(
        self,
        cycle_no: float = 1.0,
        fc: float = 1e6,
    ) -> None:
        if fc <= 0:
            raise ValueError(f"fc must be positive, got {fc}")
        if cycle_no <= 0:
            raise ValueError(f"cycle_no must be positive, got {cycle_no}")
        self.fc = float(fc)
        self.cycle_no = float(cycle_no)

    @functools.cached_property
    def _batch_fn(self):
        """JIT-compiled batch function, built once per ATP instance on first access."""

        @jax.jit
        def _batch(channel_data, elem_pos, y_vals, x_arr, y_indices, dt, c):
            n_elem, n_time = channel_data.shape

            def _pixel(x_px, y_px):
                dist_rx = jnp.sqrt((elem_pos[:, 0] - x_px) ** 2 + (elem_pos[:, 1] - y_px) ** 2)
                t_arr = jnp.round(dist_rx / (c * dt)).astype(jnp.int32)
                sqrt_r = jnp.sqrt(dist_rx)

                src = t_arr[None, :] + y_indices[:, None]         # [samp_window, n_elem]
                in_bounds = (src >= 0) & (src < n_time)
                safe = jnp.clip(src, 0, n_time - 1)
                vals = channel_data[jnp.arange(n_elem), safe] * sqrt_r  # [samp_window, n_elem]
                dataline = jnp.where(in_bounds, vals, 0.0)

                mean_over_elem = jnp.mean(dataline, axis=1)        # [samp_window]
                return jnp.sum(mean_over_elem ** 2)

            def _row(y_val):
                return jax.vmap(lambda x_val: _pixel(x_val, y_val))(x_arr)

            return jax.vmap(_row)(y_vals)

        return _batch

    def __call__(self, data: PamData, grid: Grid, batch_ny: int = 5) -> jax.Array:
        """Return a [ny, nx] ATP reconstruction image."""
        n_elem, n_time = data.channel_data.shape

        samp_window = math.ceil(data.fs * self.cycle_no / self.fc)
        if samp_window >= n_time:
            raise ValueError(
                f"samp_window={samp_window} >= n_time={n_time}. "
                f"Reduce cycle_no/Tsignal or increase the recording length."
            )

        y_indices = jnp.arange(samp_window, dtype=jnp.int32)
        x_arr = grid.x_array
        dt_arr = jnp.asarray(data.dt)
        c_arr = jnp.asarray(data.c)

        batch_fn = self._batch_fn
        rows = []
        for i in range(0, grid.ny, batch_ny):
            rows.append(batch_fn(
                data.channel_data, data.element_positions,
                grid.y_array[i : i + batch_ny], x_arr, y_indices,
                dt_arr, c_arr,
            ))

        return jnp.concatenate(rows, axis=0)  # [ny, nx]

