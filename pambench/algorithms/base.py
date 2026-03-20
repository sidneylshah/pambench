"""Shared beamforming utilities and abstract base classes for PAM beamformers.

Two base classes are provided:

Algorithm
    Pure interface — any beamformer that produces a [ny, nx] image from PamData + Grid.
    Override ``__call__`` to implement a custom reconstruction loop.

DelayAndSumAlgorithm
    Template-method specialisation of Algorithm for delay-and-sum style beamformers.
    Provides the vmap/jit reconstruction loop; subclasses only need to implement
    ``_process_pixel`` which maps [n_elem, n_time] delay-aligned signals → scalar energy.
"""

from __future__ import annotations
from abc import ABC, abstractmethod
import functools

import jax
import jax.numpy as jnp

from ..data.recording import PamData
from ..data.grid import Grid


def compute_delay_indices(distances: jax.Array, c: float, dt: float) -> jax.Array:
    """[ny, nx, n_elem] distances → [ny, nx, n_elem] integer delay samples, relative to nearest element."""
    relative = distances - jnp.min(distances, axis=-1, keepdims=True)  # nearest element gets 0
    return jnp.round(relative / (c * dt)).astype(jnp.int32)


def apply_delays(
    channel_data: jax.Array,
    delay_indices_pixel: jax.Array,
    distances_pixel: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Apply per-element delays and 1/√r amplitude compensation.

    Returns:
        delayed_signals : [n_elem, n_time] delay-aligned signals; out-of-bounds samples are zero.
        in_bounds       : [n_elem, n_time] bool mask — True where the shifted index is valid.
    """
    n_elem, n_time = channel_data.shape
    t = jnp.arange(n_time, dtype=jnp.int32)
    shifted = t[None, :] + delay_indices_pixel[:, None]         # [n_elem, n_time] shifted indices

    in_bounds = (shifted >= 0) & (shifted < n_time)
    safe = jnp.clip(shifted, 0, n_time - 1)
    gathered = jnp.take_along_axis(channel_data, safe, axis=1)
    compensated = gathered * jnp.sqrt(distances_pixel)[:, None]
    return jnp.where(in_bounds, compensated, 0.0), in_bounds


class Algorithm(ABC):
    """Interface for all PAM beamformers.

    Implementations must produce a [ny, nx] energy image from PamData and a Grid.
    Subclasses that follow the delay-and-sum pattern should inherit from
    DelayAndSumAlgorithm instead and only implement ``_process_pixel``.
    """

    @abstractmethod
    def __call__(self, data: PamData, grid: Grid, batch_ny: int = 5) -> jax.Array:
        """Return a [ny, nx] PAM energy image."""


class DelayAndSumAlgorithm(Algorithm):
    """Template-method base for delay-and-sum beamformers.

    Provides the shared vmap/jit reconstruction loop.  Subclasses implement
    ``_process_pixel`` to define how delay-aligned signals are combined into
    a scalar energy for each pixel.
    """

    @functools.cached_property
    def _row_fn(self):
        """JIT-compiled batch function, built once per instance on first access."""
        process_pixel = self._process_pixel

        @jax.jit
        def _batch(channel_data, delay_indices_batch, distances_batch):
            def _pixel(di_px, dist_px):
                delayed_signals, in_bounds = apply_delays(channel_data, di_px, dist_px)
                return process_pixel(delayed_signals, in_bounds)
            return jax.vmap(jax.vmap(_pixel))(delay_indices_batch, distances_batch)

        return _batch

    # batch_ny: Increase for speed, decrease if you hit CPU/GPU memory limits
    def __call__(self, data: PamData, grid: Grid, batch_ny: int = 5) -> jax.Array:
        """Return a [ny, nx] PAM energy image."""
        distances = grid.compute_distances(data.element_positions)  # [ny, nx, n_elem]
        delay_indices = compute_delay_indices(distances, data.c, data.dt)

        row_fn = self._row_fn
        rows = []
        for i in range(0, grid.ny, batch_ny):
            rows.append(row_fn(data.channel_data, delay_indices[i:i + batch_ny], distances[i:i + batch_ny]))

        return jnp.concatenate(rows, axis=0)

    @abstractmethod
    def _process_pixel(self, delayed_signals: jax.Array, in_bounds: jax.Array) -> jax.Array:
        """Reduce [n_elem, n_time] delay-aligned signals to a scalar energy.

        in_bounds : [n_elem, n_time] bool mask — True where the delay index was within the recording.
        """
